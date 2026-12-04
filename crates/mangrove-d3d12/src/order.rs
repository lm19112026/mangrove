//! Which encoders the GPU keeps apart (`MANGROVE_D3D12_ENCODER_ORDER`).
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

//!
//! `exact` is `d3d12` with transitions taken by the states they are between
//! ([`exact`]): where one side's accessors are known to us (render passes
//! with the resource attached, copies of it), the barrier orders only those
//! against the other side, not everything against everything.

use super::*;

/// How encoders are ordered on the GPU.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Chain,
    D3d12,
    None,
}

/// `MANGROVE_D3D12_ENCODER_ORDER`: `chain` (the default), `d3d12`, `exact`
/// (`d3d12`, and [`exact`]) or `none` (tests only). Waiting for every piece of work (`MANGROVE_D3D12_SYNC=1`)
/// and the profile (`MANGROVE_D3D12_PROFILE=1`) keep `chain`.
pub(crate) fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        if submit::sync() || submit::profile() {
            return Mode::Chain;
        }
        match std::env::var("MANGROVE_D3D12_ENCODER_ORDER").as_deref() {
            Ok("d3d12" | "exact") => Mode::D3d12,
            Ok("none") => Mode::None,
            _ => Mode::Chain,
        }
    })
}

/// `MANGROVE_D3D12_ENCODER_ORDER=exact`: [`Mode::D3d12`], and a transition
/// whose before or after state only work we know of reaches is not a
/// barrier of everything. A texture in such a state ([`known_state`]:
/// render target, depth, copy or resolve states) is touched only by render
/// passes that have it attached and by copies; in any other state any
/// shader may read or write it. So a transition
///
/// - out of a known state into another (`RENDER_TARGET` to
///   `PIXEL_SHADER_RESOURCE`, say) orders the passes and copies that touched
///   the texture before it against everything after it: what comes after
///   waits for those, not for all before;
/// - out of another state into a known one (`PIXEL_SHADER_RESOURCE` to
///   `RENDER_TARGET`) orders everything before it against the passes and
///   copies that touch the texture after it, and nothing else;
/// - between known states orders the passes and copies on either side;
/// - between two other states (and every unordered-access, aliasing or
///   split barrier, every barrier of a buffer, and every one of a resource
///   without a Metal texture) orders everything against everything, as
///   `d3d12` does.
///
/// Render passes still wait for everything before them (else a barrier
/// inside an open pass would have to end it). A fence taken again from the
/// pool is waited for first by the encoder that takes it, so a fence a
/// texture's known accessors were noted by never stands for less than the
/// encoder it was noted for. Views of a texture count as the texture
/// (`textures::base_of`).
pub(crate) fn exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        mode() == Mode::D3d12
            && std::env::var("MANGROVE_D3D12_ENCODER_ORDER").is_ok_and(|v| v == "exact")
    })
}

/// Whether only render passes with the resource attached and copies reach
/// a resource in `state` (`D3D12_RESOURCE_STATES` bits): render target,
/// depth write, depth read (alone or with copy states), copy and resolve
/// states. `COMMON` (0) and every state a shader reads or writes through
/// are not.
pub(crate) fn known_state(state: i32) -> bool {
    // RENDER_TARGET, DEPTH_WRITE, DEPTH_READ, COPY_DEST, COPY_SOURCE,
    // RESOLVE_DEST, RESOLVE_SOURCE.
    const KNOWN: i32 = 0x4 | 0x10 | 0x20 | 0x400 | 0x800 | 0x1000 | 0x2000;
    state != 0 && state & !KNOWN == 0
}

/// A transition [`exact`] takes by its states: the texture's own Metal
/// object (never a view), and whether its before and after states are
/// known ones ([`known_state`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Transition {
    pub handle: Handle,
    pub before_known: bool,
    pub after_known: bool,
}

/// Whether a copy's hazards with the copies before it are told by the
/// bytes and texels they touch (`MANGROVE_D3D12_COPY_ENCODERS=regions`, or
/// `merge`), rather than by the Metal buffer or texture alone: copies into
/// a texture's mips and slices, or into a buffer's separate ranges, then
/// share a blit encoder.
pub(crate) fn copy_regions() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("MANGROVE_D3D12_COPY_ENCODERS")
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
    /// [`exact`]: by texture (its Metal object), the fences of the passes
    /// and copies that touched it in a known state since the last barrier of
    /// everything (and what a transition between known states carried).
    known: Vec<(Handle, Vec<Handle>)>,
    /// By texture, what a pass or copy that touches it next waits for (a
    /// transition into a known state put it there).
    pending: Vec<(Handle, Vec<Handle>)>,
    /// What the open encoder waited for (all before it, or these), and the
    /// textures it touches in a known state.
    open_all: bool,
    open_waits: Vec<Handle>,
    open_touch: Vec<Handle>,
    /// Pool fences an encoder has updated (a fence taken again waits for
    /// its last update first).
    used: Vec<Handle>,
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
        known: Vec::new(),
        pending: Vec::new(),
        open_all: false,
        open_waits: Vec::new(),
        open_touch: Vec::new(),
        used: Vec::new(),
    })
}

/// Each lane's order (`lanes`): an `MTLFence` orders the encoders of one
/// Metal queue only, so each lane has fences of its own.
static ORDER: [Mutex<Order>; crate::lanes::LANES] = [const { empty() }; crate::lanes::LANES];

/// The order of the encoders of lane `lane` (`lanes`; 0 without
/// `MANGROVE_ASYNC_QUEUE=1`).
pub(crate) fn order_of(lane: usize) -> std::sync::MutexGuard<'static, Order> {
    ORDER[lane.min(crate::lanes::LANES - 1)]
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

impl Order {
    /// Fills `waits` with the fences an encoder opened now waits for, and
    /// returns the fence it updates at its end (0: none); with `all`, it waits
    /// for every encoder before it. `chain` is the one fence of [`Mode::Chain`].
    /// [`exact`]: `touches` are the textures (Metal objects) the encoder
    /// reaches in a known state, whose pending waits it takes.
    pub(crate) fn open_into(
        &mut self,
        gpu: &Gpu,
        chain: Handle,
        all: bool,
        touches: &[Handle],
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
                let everything = all || self.since.len() >= SIBLINGS;
                if everything {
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
                    self.forget_known();
                    return chain;
                }
                if exact() {
                    for t in touches {
                        if let Some((_, p)) = self.pending.iter().find(|(h, _)| h == t) {
                            waits.extend_from_slice(p);
                        }
                    }
                    // The fence's last update first (see [`exact`]).
                    if self.used.contains(&f) {
                        waits.push(f);
                    } else {
                        self.used.push(f);
                    }
                    waits.retain(|&w| w != 0);
                    waits.sort_unstable();
                    waits.dedup();
                    self.open_all = everything;
                    self.open_waits.clone_from(waits);
                    self.open_touch.clear();
                    self.open_touch.extend_from_slice(touches);
                }
                self.open = Some(f);
                f
            }
        }
    }

    /// [`exact`]: whether work touching `touches` in a known state may go in
    /// the open encoder: it waited for what is pending for them. Notes them
    /// as the open encoder's where it may.
    pub(crate) fn open_takes(&mut self, touches: &[Handle]) -> bool {
        if !exact() || self.open.is_none() {
            return true;
        }
        let covered = touches.iter().all(|t| {
            self.pending
                .iter()
                .find(|(h, _)| h == t)
                .is_none_or(|(_, p)| self.open_all || p.iter().all(|f| self.open_waits.contains(f)))
        });
        if covered {
            for t in touches {
                if !self.open_touch.contains(t) {
                    self.open_touch.push(*t);
                }
            }
        }
        covered
    }

    /// [`exact`]: a transition of each of `transitions` (none of them
    /// between two states other work reaches): what comes after waits as
    /// [`exact`] says. Whether the open encoder must end first (it did not
    /// wait for what work after the barrier must).
    pub(crate) fn transitions(&mut self, transitions: &[Transition]) -> bool {
        let mut end_open = false;
        for t in transitions {
            // The known accessors so far, the open encoder among them where
            // it touches the texture.
            let mut touched: Vec<Handle> = self
                .known
                .iter()
                .find(|(h, _)| *h == t.handle)
                .map(|(_, k)| k.clone())
                .unwrap_or_default();
            if let Some(f) = self.open.filter(|_| self.open_touch.contains(&t.handle)) {
                touched.push(f);
            }
            match (t.before_known, t.after_known) {
                (true, false) => {
                    // Everything after waits for those.
                    if self.open.is_some()
                        && !self.open_all
                        && !touched
                            .iter()
                            .all(|f| self.open_waits.contains(f) || Some(*f) == self.open)
                    {
                        end_open = true;
                    }
                    for f in touched {
                        if !self.before.contains(&f) {
                            self.before.push(f);
                        }
                    }
                }
                (false, true) => {
                    // What touches it next waits for everything before.
                    let mut all = self.before.clone();
                    all.extend_from_slice(&self.since);
                    all.extend(self.open);
                    all.extend(touched);
                    self.put_pending(t.handle, all);
                }
                (true, true) => self.put_pending(t.handle, touched),
                // Not given: taken as a barrier of everything.
                (false, false) => {}
            }
        }
        end_open
    }

    /// Adds `fences` to what the next pass or copy touching `handle` waits
    /// for, and to its known accessors (which a transition out of the
    /// known state then orders the work after against).
    fn put_pending(&mut self, handle: Handle, mut fences: Vec<Handle>) {
        fences.retain(|&f| f != 0);
        fences.sort_unstable();
        fences.dedup();
        for list in [&mut self.pending, &mut self.known] {
            match list.iter_mut().find(|(h, _)| *h == handle) {
                Some((_, p)) => {
                    p.extend_from_slice(&fences);
                    p.sort_unstable();
                    p.dedup();
                }
                None => list.push((handle, fences.clone())),
            }
        }
    }

    /// Everything after waits for everything before (a barrier of
    /// everything, a join): what [`exact`] kept by texture is behind that.
    fn forget_known(&mut self) {
        self.known.clear();
        self.pending.clear();
    }

    /// The open encoder ended.
    pub(crate) fn close(&mut self) {
        if let Some(f) = self.open.take() {
            self.since.push(f);
            // Its known accessors' fence, by texture.
            for t in std::mem::take(&mut self.open_touch) {
                match self.known.iter_mut().find(|(h, _)| *h == t) {
                    Some((_, k)) => {
                        if !k.contains(&f) {
                            k.push(f);
                        }
                    }
                    None => self.known.push((t, vec![f])),
                }
            }
        }
        self.open_all = false;
        self.open_waits.clear();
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
        self.forget_known();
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
        waits.sort_unstable();
        waits.dedup();
        self.before.push(chain);
        self.copy_reads.clear();
        self.copy_writes.clear();
        self.forget_known();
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
                    "mangrove-d3d12: too few MTLFences for encoders that overlap: they run one after another"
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
