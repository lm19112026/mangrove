//! `TARPON_RT_RESIDENCY_SET=1`: the kept bottom-level structures live in one persistent `MTLResidencySet` of the
//! ray-tracing path, instead of a `useResources:count:` over all of them (4,309 structures, 550 MiB in the game) in
//! every top-level build's encoder.
//!
//! What the set holds, at every moment after a [`RtResidency::flush`]:
//!
//! ```text
//! members == the structures the ledger keeps  +  the structures the ledger replaced or dropped whose
//!                                                 command buffer has not completed yet (`pending release`)
//! ```
//!
//! A structure leaves the set only through [`RtResidency::forget`], which the caller runs right before it
//! releases the structure (the replaced structure's command buffer completed, or an aborted pre-encode dropped
//! it). Until then command buffers that were committed while it was kept may still read it, and a residency set
//! change is never made under work in flight. Additions are kept in a pending list and made at the next
//! [`RtResidency::flush`], which every top-level build with the switch runs before it encodes.
//!
//! The set is attached to the queue of the command buffer the top-level build is encoded into (once per queue), or
//! to the command buffer itself (`TARPON_RT_RESIDENCY_ATTACH=cb`, for measurement).
//!
//! This is residency only: what is built and traced does not change. Without a Metal that has residency sets
//! (macOS 15 and later) [`RtResidency::new`] fails and the caller keeps the `useResources` path.

use std::collections::HashSet;

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_getClass};

/// Where the set is attached.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Attach {
    /// The queue of each command buffer (once per queue).
    Queue,
    /// Each command buffer (`useResidencySet:`).
    CommandBuffer,
}

/// `TARPON_RT_RESIDENCY_ATTACH=cb` attaches the set to every command buffer instead of its queue.
pub(crate) fn attach_mode() -> Attach {
    static MODE: std::sync::OnceLock<Attach> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("TARPON_RT_RESIDENCY_ATTACH") {
        Ok(v) if v.trim() == "cb" => Attach::CommandBuffer,
        _ => Attach::Queue,
    })
}

/// What the set did, for the log line and the tests.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResidencyStats {
    pub added: u64,
    pub removed: u64,
    pub commits: u64,
    pub attached_queues: u64,
    pub attached_cbs: u64,
}

pub(crate) struct RtResidency {
    set: Id,
    /// Structures in the set, or added to the pending list (they are in the set after the next flush).
    members: HashSet<usize>,
    pending_add: Vec<Id>,
    /// Queues the set is attached to (retained, so a pointer is never taken for another queue).
    queues: Vec<Id>,
    attach: Attach,
    pub stats: ResidencyStats,
}

// SAFETY: Metal objects used under `rt_call`'s lock.
unsafe impl Send for RtResidency {}

unsafe fn responds(obj: Id, selector: &std::ffi::CStr) -> bool {
    // SAFETY: `respondsToSelector:` on a live object.
    unsafe {
        send!(obj, c"respondsToSelector:", crate::objc::sel(selector) => crate::objc::Sel; -> u8) != 0
    }
}

impl RtResidency {
    /// Makes the set on `device`; an error says why this Metal cannot (the caller keeps the old path).
    ///
    /// # Safety
    /// `device` is a live device.
    pub unsafe fn new(device: Id, attach: Attach) -> Result<Self, String> {
        // SAFETY: Objective-C messages with their methods' signatures (macOS 15's residency sets).
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let result = (|| {
                let class = objc_getClass(c"MTLResidencySetDescriptor".as_ptr());
                if class.is_null() || !responds(device, c"newResidencySetWithDescriptor:error:") {
                    return Err("this Metal has no residency sets".to_string());
                }
                let desc = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
                send!(desc, c"setInitialCapacity:", 8192u64 => u64; -> ());
                let mut error: Id = std::ptr::null_mut();
                let set = send!(device, c"newResidencySetWithDescriptor:error:", desc => Id, &raw mut error => *mut Id; -> Id);
                send!(desc, c"release"; -> ());
                if set.is_null() {
                    return Err("Metal refused the residency set".to_string());
                }
                Ok(set)
            })();
            objc_autoreleasePoolPop(pool);
            Ok(Self {
                set: result?,
                members: HashSet::new(),
                pending_add: Vec::new(),
                queues: Vec::new(),
                attach,
                stats: ResidencyStats::default(),
            })
        }
    }

    /// `structure` is kept: it joins the set at the next flush.
    pub fn add(&mut self, structure: Id) {
        if !structure.is_null() && self.members.insert(structure as usize) {
            self.pending_add.push(structure);
        }
    }

    /// Structures added and not yet committed to the set (made at the next flush).
    pub fn pending_len(&self) -> usize {
        self.pending_add.len()
    }

    /// What Metal says the set holds (committed allocations).
    pub fn allocation_count(&self) -> u64 {
        // SAFETY: a property of our live set.
        unsafe { send!(self.set, c"allocationCount"; -> u64) }
    }

    pub fn contains(&self, structure: Id) -> bool {
        self.members.contains(&(structure as usize))
    }

    pub fn len(&self) -> usize {
        self.members.len()
    }

    /// The members, sorted (tests).
    #[cfg(test)]
    pub fn members(&self) -> Vec<usize> {
        let mut v: Vec<usize> = self.members.iter().copied().collect();
        v.sort_unstable();
        v
    }

    /// Takes `ids` (whichever of them are members) out of the set and commits at once: call it right before the
    /// structures are released, so the set never holds an object that is gone.
    ///
    /// # Safety
    /// The set is live; the structures are still live.
    pub unsafe fn forget(&mut self, ids: &[Id]) {
        let mut gone: Vec<Id> = Vec::new();
        for &id in ids {
            if self.members.remove(&(id as usize)) {
                gone.push(id);
            }
        }
        if gone.is_empty() {
            return;
        }
        // Added since the last flush: never in the set.
        let in_set: Vec<Id> = gone
            .iter()
            .copied()
            .filter(|g| match self.pending_add.iter().position(|p| p == g) {
                Some(at) => {
                    self.pending_add.swap_remove(at);
                    false
                }
                None => true,
            })
            .collect();
        if in_set.is_empty() {
            return;
        }
        // SAFETY: `removeAllocations:count:` and `commit` on our set, with live allocations.
        unsafe {
            send!(self.set, c"removeAllocations:count:", in_set.as_ptr() => *const Id, in_set.len() as u64 => u64; -> ());
            send!(self.set, c"commit"; -> ());
        }
        self.stats.removed += in_set.len() as u64;
        self.stats.commits += 1;
    }

    /// Makes the pending additions part of the set (one commit).
    ///
    /// # Safety
    /// The set is live; the added structures are live.
    pub unsafe fn flush(&mut self) {
        if self.pending_add.is_empty() {
            return;
        }
        // SAFETY: `addAllocations:count:` and `commit` on our set, with live allocations.
        unsafe {
            send!(self.set, c"addAllocations:count:", self.pending_add.as_ptr() => *const Id, self.pending_add.len() as u64 => u64; -> ());
            send!(self.set, c"commit"; -> ());
        }
        self.stats.added += self.pending_add.len() as u64;
        self.stats.commits += 1;
        self.pending_add.clear();
    }

    /// Makes the set apply to `cmdbuf` (still open, no encoder needed).
    ///
    /// # Safety
    /// `cmdbuf` is a live, uncommitted command buffer.
    pub unsafe fn attach(&mut self, cmdbuf: Id) -> Result<(), String> {
        // SAFETY: Objective-C messages with their methods' signatures on live objects.
        unsafe {
            match self.attach {
                Attach::CommandBuffer => {
                    if !responds(cmdbuf, c"useResidencySet:") {
                        return Err("this command buffer takes no residency set".into());
                    }
                    send!(cmdbuf, c"useResidencySet:", self.set => Id; -> ());
                    self.stats.attached_cbs += 1;
                }
                Attach::Queue => {
                    let q = send!(cmdbuf, c"commandQueue"; -> Id);
                    if q.is_null() || !responds(q, c"addResidencySet:") {
                        return Err("this queue takes no residency set".into());
                    }
                    if !self.queues.contains(&q) {
                        send!(q, c"retain"; -> Id);
                        send!(q, c"addResidencySet:", self.set => Id; -> ());
                        self.queues.push(q);
                        self.stats.attached_queues += 1;
                    }
                }
            }
        }
        Ok(())
    }
}

impl Drop for RtResidency {
    fn drop(&mut self) {
        // SAFETY: the set and the retained queues are ours; a queue stops using the set when it is removed.
        unsafe {
            for &q in &self.queues {
                send!(q, c"removeResidencySet:", self.set => Id; -> ());
                send!(q, c"release"; -> ());
            }
            send!(self.set, c"release"; -> ());
        }
    }
}
