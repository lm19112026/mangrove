//! Which encoders the GPU keeps apart (`VICTORY_D3D12_ENCODER_ORDER`).
//!
//! Resources reached through argument buffers are not tracked by Metal, so
//! our fences order the encoders:
//!
//! - `chain` (the default): one `MTLFence`, waited for at the start of every
//!   encoder and updated at its end, keeps each encoder behind everything
//!   before it. Nothing overlaps on the GPU: every encoder starts once the
//!   one before it is done.
//! - `d3d12`: as D3D12 orders work. Work after a resource barrier waits for
//!   all work before it; work between two barriers does not wait for each
//!   other, so its encoders overlap. Each encoder updates a fence of its own
//!   (from a pool: a fence wait waits for the fence's latest update, so one
//!   fence cannot stand for encoders that run side by side), and an encoder
//!   opened after a barrier waits for the fences of the encoders between the
//!   barrier before it and that one (which waited for theirs, and so on).
//!   Kept apart besides, where D3D12 orders work without a barrier or our
//!   own work needs it: a render pass waits for everything before it (draws
//!   and clears of the same targets are ordered in D3D12; a pass also never
//!   has to end at a barrier then); a command list and an
//!   `ExecuteCommandLists` start behind everything before them (state decay
//!   and promotion happen there; a heap rewrite at a submission's start is
//!   behind all earlier work); copies that read or write what another copy
//!   since the last barrier wrote (or write what it read); a UAV clear; and
//!   our kernels' groups and records before the work that reads them. Each
//!   submission ends with a join (an encoder behind everything, which
//!   updates the one fence of `chain`), so what waits for that fence outside
//!   a submission (a present, MetalFX) is behind all of it, as before.
//! - `none`: no fences at all. Only for tests, to see that they catch work
//!   that runs out of order.
//!
//! An open encoder that a barrier falls into stays open where it waited for
//! everything before it (the barrier is a memory barrier inside it, as
//! between dispatches); where other encoders since the last barrier run
//! beside it, it is ended, so that the work after the barrier waits for them.

use super::*;

/// How encoders are ordered on the GPU.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Chain,
    D3d12,
    None,
}

/// `VICTORY_D3D12_ENCODER_ORDER`: `chain` (the default), `d3d12` or `none`
/// (tests only). Waiting for every piece of work (`VICTORY_D3D12_SYNC=1`)
/// and the profile (`VICTORY_D3D12_PROFILE=1`) keep `chain`.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        if submit::sync() || submit::profile() {
            return Mode::Chain;
        }
        match std::env::var("VICTORY_D3D12_ENCODER_ORDER").as_deref() {
            Ok("d3d12") => Mode::D3d12,
            Ok("none") => Mode::None,
            _ => Mode::Chain,
        }
    })
}

/// Whether a copy's hazards with the copies before it are told by the
/// bytes and texels they touch (`VICTORY_D3D12_COPY_ENCODERS=regions`, or
/// `merge`), rather than by the Metal buffer or texture alone: copies into
/// a texture's mips and slices, or into a buffer's separate ranges, then
/// share a blit encoder.
pub(crate) fn copy_regions() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("VICTORY_D3D12_COPY_ENCODERS")
            .is_ok_and(|v| v.split(',').any(|w| w == "regions" || w == "merge"))
    })
}

/// What a copy reads or writes: a buffer's bytes or a texture's texels of
/// one level and slice (a box of them), or all of a Metal object.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span {
    pub handle: Handle,
    /// A texture's level and slice (`level << 32 | slice`), 0 for a buffer,
    /// `u64::MAX` for every one.
    sub: u64,
    lo: [u64; 3],
    hi: [u64; 3],
}

impl Span {
    /// Nothing (a copy that reads nothing of ours).
    pub(crate) const NONE: Span = Span::whole(0);

    /// All of `handle`.
    pub(crate) const fn whole(handle: Handle) -> Span {
        Span {
            handle,
            sub: u64::MAX,
            lo: [0; 3],
            hi: [u64::MAX; 3],
        }
    }

    /// `len` bytes of buffer `handle` from `start`.
    pub(crate) fn bytes(handle: Handle, start: u64, len: u64) -> Span {
        Span {
            handle,
            sub: 0,
            lo: [start, 0, 0],
            hi: [start.saturating_add(len.max(1)), 1, 1],
        }
    }

    /// Texels of texture `handle` at `level` and `slice`: `size` from
    /// `origin`.
    pub(crate) fn texels(
        handle: Handle,
        level: u32,
        slice: u32,
        origin: [u32; 3],
        size: [u32; 3],
    ) -> Span {
        let o = origin.map(u64::from);
        let s = size.map(|v| u64::from(v.max(1)));
        Span {
            handle,
            sub: u64::from(level) << 32 | u64::from(slice),
            lo: o,
            hi: [o[0] + s[0], o[1] + s[1], o[2] + s[2]],
        }
    }

    /// Whether the two touch the same memory (where regions are not told
    /// apart, the same Metal object).
    pub(crate) fn overlaps(&self, o: &Span) -> bool {
        if self.handle == 0 || self.handle != o.handle {
            return false;
        }
        if !copy_regions() {
            return true;
        }
        if self.sub != o.sub && self.sub != u64::MAX && o.sub != u64::MAX {
            return false;
        }
        (0..3).all(|i| self.lo[i] < o.hi[i] && o.lo[i] < self.hi[i])
    }
}

/// Whether a copy that reads `reads` and writes `writes` depends on copies
/// that read `r` and wrote `w`: it reads what one wrote, or writes what one
/// read or wrote.
pub(crate) fn depends(reads: &Span, writes: &Span, r: &[Span], w: &[Span]) -> bool {
    w.iter().any(|x| x.overlaps(reads) || x.overlaps(writes))
        || r.iter().any(|x| x.overlaps(writes))
}

/// Encoders since the last barrier one opened now may run beside; past
/// this many, the next waits for them all and stands for them after.
const SIBLINGS: usize = 8;
/// Fences of the pool, more than an encoder can wait for at once.
const POOL: usize = 64;

/// What the next encoders wait for, kept under the encoder lock
/// (`submit::lock`): fences are updated in the order they were encoded.
pub(crate) struct Order {
    pool: Vec<Handle>,
    /// The pool was made (or could not be).
    made: bool,
    next: usize,
    /// The fences of the encoders before the last barrier that an encoder
    /// opened now waits for (each of them waited for the ones before).
    before: Vec<Handle>,
    /// The fences of the encoders ended since the last barrier.
    since: Vec<Handle>,
    /// The open encoder's fence, updated at its end.
    open: Option<Handle>,
    /// What copies since the last barrier read and wrote.
    copy_reads: Vec<Span>,
    copy_writes: Vec<Span>,
}

const fn empty() -> Mutex<Order> {
    Mutex::new(Order {
        pool: Vec::new(),
        made: false,
        next: 0,
        before: Vec::new(),
        since: Vec::new(),
        open: None,
        copy_reads: Vec::new(),
        copy_writes: Vec::new(),
    })
}

/// Each lane's order (`lanes`): an `MTLFence` orders the encoders of one
/// Metal queue only, so each lane has fences of its own.
static ORDER: [Mutex<Order>; crate::lanes::LANES] = [const { empty() }; crate::lanes::LANES];

/// The order of the encoders of lane `lane` (`lanes`; 0 without
/// `VICTORY_ASYNC_QUEUE=1`).
pub(crate) fn order_of(lane: usize) -> std::sync::MutexGuard<'static, Order> {
    ORDER[lane.min(crate::lanes::LANES - 1)]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

impl Order {
    /// Fills `waits` with the fences an encoder opened now waits for, and
    /// returns the fence it updates at its end (0: none); with `all`, it waits
    /// for every encoder before it. `chain` is the one fence of [`Mode::Chain`].
    pub(crate) fn open_into(
        &mut self,
        gpu: &Gpu,
        chain: Handle,
        all: bool,
        waits: &mut Vec<Handle>,
    ) -> Handle {
        waits.clear();
        match mode() {
            Mode::None => 0,
            Mode::Chain => {
                if chain != 0 {
                    waits.push(chain);
                }
                chain
            }
            Mode::D3d12 => {
                waits.extend(self.before.iter().copied().filter(|&f| f != 0));
                if all || self.since.len() >= SIBLINGS {
                    waits.extend(self.since.drain(..).filter(|&f| f != 0));
                }
                let f = self.fresh(gpu, chain);
                if f == 0 {
                    // No pool: behind everything, and a chain from now on.
                    waits.extend(self.since.drain(..).filter(|&f| f != 0));
                    if chain != 0 {
                        waits.push(chain);
                    }
                    waits.dedup();
                    self.before.clear();
                    self.before.push(chain);
                    self.open = None;
                    return chain;
                }
                self.open = Some(f);
                f
            }
        }
    }

    /// The open encoder ended.
    pub(crate) fn close(&mut self) {
        if let Some(f) = self.open.take() {
            self.since.push(f);
        }
    }

    /// Whether a barrier now must end the open encoder first: it did not
    /// wait for encoders since the last barrier, which run beside it.
    pub(crate) fn barrier_ends_open(&self) -> bool {
        mode() == Mode::D3d12 && self.open.is_some() && !self.since.is_empty()
    }

    /// Combines [`barrier_ends_open`] and [`barrier`] in one lock when the
    /// caller can keep the open encoder (`can_keep_open`). Returns `true` if
    /// the caller must end the open encoder and then call [`barrier`];
    /// returns `false` when the barrier has already been applied.
    pub(crate) fn barrier_if_kept(&mut self, can_keep_open: bool) -> bool {
        if !can_keep_open || self.barrier_ends_open() {
            return true;
        }
        self.barrier();
        false
    }

    /// A barrier: what is opened after it waits for all before it.
    pub(crate) fn barrier(&mut self) {
        if mode() != Mode::D3d12 {
            return;
        }
        if let Some(f) = self.open {
            // It waited for everything before it (see `barrier_ends_open`).
            debug_assert!(self.since.is_empty());
            self.before.clear();
            self.before.push(f);
        } else if !self.since.is_empty() {
            std::mem::swap(&mut self.before, &mut self.since);
            self.since.clear();
        }
        self.copy_reads.clear();
        self.copy_writes.clear();
    }

    /// Whether a copy that reads `reads` and writes `writes` must wait for
    /// the copies since the last barrier (it reads or writes what one wrote,
    /// or writes what one read).
    pub(crate) fn copy_conflicts(&mut self, reads: &Span, writes: &Span) -> bool {
        mode() == Mode::D3d12 && depends(reads, writes, &self.copy_reads, &self.copy_writes)
    }

    /// When joining an open blit encoder, checks [`copy_conflicts`] and, if
    /// clear, records the copy via [`note_copy`] under the same lock. Returns
    /// `true` if the copy conflicts and cannot join.
    pub(crate) fn try_join_copy(&mut self, reads: Span, writes: Span) -> bool {
        if self.copy_conflicts(&reads, &writes) {
            return true;
        }
        self.note_copy(reads, writes);
        false
    }

    /// Notes a copy since the last barrier.
    pub(crate) fn note_copy(&mut self, reads: Span, writes: Span) {
        if mode() != Mode::D3d12 {
            return;
        }
        if reads.handle != 0 && !self.copy_reads.contains(&reads) {
            self.copy_reads.push(reads);
        }
        if writes.handle != 0 && !self.copy_writes.contains(&writes) {
            self.copy_writes.push(writes);
        }
    }

    /// The fences a join waits for (everything not yet behind `chain`'s
    /// latest update), none where nothing is; after the join (which
    /// updates `chain`), everything is behind `chain`.
    pub(crate) fn join(&mut self, chain: Handle) -> Option<Vec<Handle>> {
        if mode() != Mode::D3d12 || chain == 0 {
            return None;
        }
        debug_assert!(self.open.is_none());
        let mut waits = std::mem::take(&mut self.before);
        waits.append(&mut self.since);
        waits.dedup();
        self.before.push(chain);
        self.copy_reads.clear();
        self.copy_writes.clear();
        if waits.is_empty() || waits == [chain] {
            return None;
        }
        Some(waits)
    }

    /// A fence of the pool that nothing waits for now or later.
    fn fresh(&mut self, gpu: &Gpu, chain: Handle) -> Handle {
        if !self.made {
            self.made = true;
            for _ in 0..POOL {
                // SAFETY: a winemetal call on our device.
                let f = unsafe { (gpu.wm.MTLDevice_newFence)(gpu.device) };
                if f == 0 {
                    break;
                }
                self.pool.push(f);
            }
            if self.pool.len() < 2 * SIBLINGS + 2 {
                eprintln!(
                    "victory-d3d12: too few MTLFences for encoders that overlap: they run one after another"
                );
                for f in self.pool.drain(..) {
                    // SAFETY: our fence, released once.
                    unsafe { (gpu.wm.NSObject_release)(f) };
                }
            }
        }
        if self.pool.is_empty() {
            return 0;
        }
        loop {
            let f = self.pool[self.next % self.pool.len()];
            self.next = self.next.wrapping_add(1);
            if f != chain && !self.before.contains(&f) && !self.since.contains(&f) {
                return f;
            }
        }
    }
}
