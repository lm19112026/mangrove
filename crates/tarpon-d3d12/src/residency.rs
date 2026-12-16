//! Residency through one `MTLResidencySet` on the queue: every buffer and
//! texture joins it when made and leaves it before it is released, so
//! command buffers declare nothing per draw or dispatch. Additions wait for
//! the next submission and go in one batch; a removal goes at once, before
//! the release. Where the set cannot be made (an older tarponmsc or
//! macOS), `active` stays false and draws and dispatches declare what they
//! use, as before.

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;

/// Lock-free mirror of `STATE.set != 0 && !STATE.failed`, queried on every draw
/// and dispatch without locking `STATE`.
static ACTIVE: AtomicBool = AtomicBool::new(false);

/// Minimum number of ready in-set retired allocations before `flush` triggers a
/// pure-removal `MTLResidencySet` commit between frames when no additions are
/// pending (smaller batches piggyback on the next addition or on `drain` at
/// `Present`).
const DEFER_REMOVALS: usize = 64;

#[derive(Default)]
struct State {
    set: Handle,
    pending: Vec<Handle>,
    failed: bool,
    /// Objects let go while work sent before may still use them: whether
    /// each is in the set, and the work it waits for (`submit::ticket`).
    retired: Vec<(Handle, bool, u64)>,
    /// Writable aliases of title memory (`alias`) let go: address, bytes,
    /// and the work they wait for, freed after the buffers over them.
    aliases: Vec<(usize, usize, u64)>,
    /// `TARPON_D3D12_RELEASE_EXACT=1`: objects let go while a submission
    /// was being recorded or encoded (`epochs`): whether each is in the set,
    /// waiting for the epoch to end before it takes a ticket.
    limbo: epochs::Limbo<(Handle, bool)>,
    limbo_aliases: epochs::Limbo<(usize, usize)>,
    /// The second lane's (`lanes`): tarponmsc adds a set to the queue it
    /// is made for only, so the lane has a set of its own holding what this
    /// one holds. What this set holds (kept with `TARPON_ASYNC_QUEUE=1`,
    /// for the lane's set when it is made), the lane's set, and what it
    /// still lacks (added before the lane's next submission; removals go
    /// into it at once, before their release).
    members: Option<std::collections::HashSet<Handle>>,
    lane_set: Handle,
    lane_pending: Vec<Handle>,
    lane_failed: bool,
    /// The same for the staging lane (`lanes::STAGING`).
    stage_set: Handle,
    stage_pending: Vec<Handle>,
    stage_failed: bool,
}

/// A lane's own set, what it still lacks and whether it failed
/// (`lane` 1: the second lane's; the staging lane's otherwise).
fn lane_fields(s: &mut State, lane: usize) -> (&mut Handle, &mut Vec<Handle>, &mut bool) {
    if lane == crate::lanes::STAGING {
        (&mut s.stage_set, &mut s.stage_pending, &mut s.stage_failed)
    } else {
        (&mut s.lane_set, &mut s.lane_pending, &mut s.lane_failed)
    }
}

static STATE: Mutex<State> = Mutex::new(State {
    set: 0,
    pending: Vec::new(),
    failed: false,
    retired: Vec::new(),
    aliases: Vec::new(),
    limbo: epochs::Limbo::new(),
    limbo_aliases: epochs::Limbo::new(),
    members: None,
    lane_set: 0,
    lane_pending: Vec::new(),
    lane_failed: false,
    stage_set: 0,
    stage_pending: Vec::new(),
    stage_failed: false,
});

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// One line on what the residency sets hold and lack, for the report of a
/// failed command buffer: per set (the one and the tiles'), the additions
/// that wait for the next flush, what the second lane's set lacks yet
/// (`lane_pending`), whether that set is made, and what is let go and not
/// out of the set yet. A set another thread holds (a commit takes 100 ms or
/// more with thousands of additions) is told as busy, never waited for.
pub(crate) fn summary() -> String {
    fn one(name: &str, m: &Mutex<State>) -> String {
        match m.try_lock() {
            Ok(s) => describe(name, &s),
            Err(std::sync::TryLockError::Poisoned(e)) => describe(name, &e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => {
                format!("{name} set busy (a commit or a flush holds it)")
            }
        }
    }
    format!("residency: {}; {}", one("the", &STATE), one("tiles'", &TILES))
}

fn describe(name: &str, s: &State) -> String {
    format!(
        "{name} set {}: {} additions pending, {} let go and kept, {} in limbo; second lane's set {}, lacking {}{}",
        if s.set == 0 { "not made" } else { "made" },
        s.pending.len(),
        s.retired.len(),
        s.limbo.len(),
        if s.lane_set == 0 { "not made" } else { "made" },
        s.lane_pending.len(),
        if s.lane_failed { " (failed)" } else { "" },
    )
}

/// The lane's residency set (`State::set`, or the second lane's own):
/// what a Metal 4 command buffer takes (`mtl4`'s `BEGIN`). 0 where none
/// is made (residency off, or the lane has no set yet).
pub(crate) fn set_of(lane: usize) -> Handle {
    let s = state();
    match lane {
        crate::lanes::STAGING => s.stage_set,
        1 => s.lane_set,
        _ => s.set,
    }
}

/// The tiles' set ([`TILES`]): what the placement heaps and the sparse
/// buffers joined ([`add_tiles`]). A Metal 4 command buffer takes it next
/// to its lane's set ([`set_of`]): a command buffer reaches only the
/// resources of the sets it declares, and a run whose kernels write title
/// memory would drop those writes otherwise. 0 where the heaps have no
/// set of their own (they joined the lane's, which [`set_of`] covers) or
/// none was made.
pub(crate) fn tiles_set() -> Handle {
    tiles().set
}

/// Whether every allocation is resident through the set
/// (`TARPON_D3D12_NO_RESIDENCY` turns the set off, for comparing).
pub(crate) fn active() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var_os("TARPON_D3D12_NO_RESIDENCY").is_some()) {
        return false;
    }
    ACTIVE.load(Ordering::Acquire)
}

/// Keeps the set as it is while the caller holds what comes back: no
/// commit of it is made or under way meanwhile, on any thread (additions
/// wait, a removal and the release behind it too). For a tile mapping in
/// flight (`tiles::reserved`): the kernel made neither a commit of the set
/// nor the mapping of a sparse buffer in the set while the other was
/// pending, for seconds (a sample taken in a game: this thread in
/// `-[IOGPUMetalResidencySet commit]` and the MTL4 queue in
/// `IOGPUCommandQueueSubmitCommandBuffers` for all of it, while a page of a
/// sparse buffer outside the set mapped in 4 ms).
pub(crate) fn hold() -> impl Sized {
    if own_set() {
        let t = tiles();
        if !t.failed {
            return t;
        }
    }
    state()
}

/// A second set on the queue for what tile mappings name: the placement
/// heaps and the sparse buffers ([`add_tiles`]). The kernel made neither a
/// commit of the one set nor the mapping of a sparse buffer in it while
/// the other was pending, for seconds at a time ([`hold`]), and the one set
/// is committed for every resource the title makes or frees. This one
/// changes only when a heap or a sparse buffer comes or goes, and only it
/// is kept still while a mapping is in flight.
static TILES: Mutex<State> = Mutex::new(State {
    set: 0,
    pending: Vec::new(),
    failed: false,
    retired: Vec::new(),
    aliases: Vec::new(),
    limbo: epochs::Limbo::new(),
    limbo_aliases: epochs::Limbo::new(),
    members: None,
    lane_set: 0,
    lane_pending: Vec::new(),
    lane_failed: false,
    stage_set: 0,
    stage_pending: Vec::new(),
    stage_failed: false,
});

fn tiles() -> std::sync::MutexGuard<'static, State> {
    TILES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether heaps and sparse buffers have the set of their own
/// (`TARPON_D3D12_TILES_OWN_SET`, on unless 0; only tiles reach it).
fn own_set() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_D3D12_TILES_OWN_SET").map_or(true, |v| v != "0"))
}

/// A placement heap or a sparse buffer `h` joins its set ([`TILES`]) at the
/// next submission or mapping; the one set where that set could not be
/// made.
pub(crate) fn add_tiles(h: Handle) {
    if h == 0 {
        return;
    }
    if own_set() {
        let mut t = tiles();
        if !t.failed {
            t.pending.push(h);
            return;
        }
    }
    add(h);
}

/// `h` of [`add_tiles`] leaves its set as [`leave`] has it leave the one
/// set: once the work sent before is done, kept alive until then.
pub(crate) fn leave_tiles(gpu: &Gpu, h: Handle) {
    if h == 0 {
        return;
    }
    if own_set() {
        let mut t = tiles();
        if !t.failed {
            let was_pending = match t.pending.iter().position(|&p| p == h) {
                Some(i) => {
                    t.pending.swap_remove(i);
                    true
                }
                None => false,
            };
            let in_set = t.set != 0 && !was_pending;
            let gate = epochs::mark();
            if gate != 0 {
                // A submission is being recorded that may reach it: it takes
                // its ticket once that is committed ([`promote`]).
                // SAFETY: our live object; [`flush_tiles`] drops this
                // reference.
                unsafe { (gpu.wm.NSObject_retain)(h) };
                t.limbo.push((h, in_set), gate);
                epochs::IN_LIMBO.fetch_add(1, Ordering::Relaxed);
                return;
            }
            match submit::ticket() {
                // Still pending: no work reached it (every mapping and
                // submission adds what is pending first), unless
                // `TARPON_D3D12_RELEASE_GATE=1` says it may have, as in
                // [`release`].
                Some(ticket) if !was_pending || crate::pool_gate::on() => {
                    if was_pending {
                        crate::pool_gate::PENDING_DEFERRED.fetch_add(1, Ordering::Relaxed);
                    }
                    // SAFETY: our live object; [`flush`] drops this
                    // reference.
                    unsafe { (gpu.wm.NSObject_retain)(h) };
                    t.retired.push((h, in_set, ticket));
                }
                _ => {
                    if in_set {
                        apply(gpu, &mut t, &[h], false);
                    }
                }
            }
            return;
        }
    }
    leave(gpu, h);
}

/// Adds what is pending to the tiles' set ([`TILES`]), and takes out and
/// lets go of what no work still uses (the work up to `done`).
fn flush_tiles(gpu: &Gpu, done: u64, promoting: Option<Promotion>) {
    if !own_set() {
        return;
    }
    let mut t = tiles();
    if let Some(p) = promoting {
        promote(&mut t, p);
    }
    if t.failed || (t.pending.is_empty() && !t.retired.iter().any(|r| r.2 <= done)) {
        return;
    }
    let mut remove = Vec::new();
    let mut gone = Vec::new();
    t.retired.retain(|&(h, in_set, ticket)| {
        if ticket > done {
            return true;
        }
        if in_set {
            remove.push(h);
        }
        gone.push(h);
        false
    });
    if !t.pending.is_empty() || !remove.is_empty() {
        apply(gpu, &mut t, &remove, false);
    }
    drop(t);
    for h in gone {
        // SAFETY: the reference [`leave_tiles`] took, out of the set and of
        // any work.
        unsafe { (gpu.wm.NSObject_release)(h) };
    }
}

/// Whether a value of a diagnostic switch asks for it (`1`).
fn asks(value: Option<&str>) -> bool {
    value.is_some_and(|v| v.trim() == "1")
}

/// `TARPON_RESIDENCY_EAGER=1` (diagnostic, off by default): every addition
/// is committed to both lanes' sets at once, so nothing is ever "added but
/// not yet committed" when a list that reaches it is committed. If a fault
/// goes away with it, the cause is the timing of residency commits, and the
/// real fix is the order, not this.
fn eager() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = asks(std::env::var("TARPON_RESIDENCY_EAGER").ok().as_deref());
        if on {
            eprintln!("tarpon-d3d12: every addition to the residency sets is committed at once (TARPON_RESIDENCY_EAGER=1)");
        }
        on
    })
}

/// `TARPON_RESIDENCY_COMMIT_WAIT=1` (diagnostic, off by default): before a
/// command buffer is committed, both sets are flushed whether or not
/// anything is pending, both lanes' sets are brought up to date, and a
/// commit in progress on either set is waited for.
fn commit_wait() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = asks(std::env::var("TARPON_RESIDENCY_COMMIT_WAIT").ok().as_deref());
        if on {
            eprintln!("tarpon-d3d12: a command buffer waits for every residency commit and brings both lanes' sets up to date (TARPON_RESIDENCY_COMMIT_WAIT=1)");
        }
        on
    })
}

/// `h` joins the set at the next submission.
pub(crate) fn add(h: Handle) {
    if h != 0 {
        state().pending.push(h);
        if eager()
            && let Some(g) = gpu()
        {
            flush(g);
            flush_lane(g, 1);
            flush_lane(g, crate::lanes::STAGING);
        }
    }
}

/// How many additions wait for the next flush. A Metal 4 run's begin checks
/// this before its command buffer takes the set, so a chain's argument
/// buffer's chunk is resident before that chain's commands encode.
pub(crate) fn pending_len() -> usize {
    state().pending.len()
}

/// `h` is let go: it leaves the set and is released, once the work sent
/// before is done (submissions are not waited for, and Metal keeps no
/// object alive that work reaches through argument buffers and the set).
/// An object that never joined the set, with the set in use, no work used:
/// it goes now.
pub(crate) fn release(gpu: &Gpu, h: Handle) {
    if h == 0 {
        return;
    }
    let gate = epochs::mark();
    let ticket = submit::ticket();
    let mut s = state();
    let active = s.set != 0 && !s.failed;
    let was_pending = match s.pending.iter().position(|&p| p == h) {
        Some(i) => {
            s.pending.swap_remove(i);
            true
        }
        None => false,
    };
    let in_set = active && !was_pending;
    if gate != 0 {
        // A submission recorded before is not committed yet and may reach
        // `h`: it takes its ticket once that is done ([`promote`]).
        s.limbo.push((h, in_set), gate);
        epochs::IN_LIMBO.fetch_add(1, Ordering::Relaxed);
        return;
    }
    match ticket {
        Some(t) if !(was_pending && active) => s.retired.push((h, in_set, t)),
        // `TARPON_D3D12_RELEASE_GATE=1`: pending is no proof that no work
        // reached it. A submission adds what is pending when it is executed,
        // but is encoded after that: a view or other object made while it
        // was encoded is pending in the work it commits, until the next
        // submission's flush. It waits for that work as any other.
        Some(t) if crate::pool_gate::on() => {
            crate::pool_gate::PENDING_DEFERRED.fetch_add(1, Ordering::Relaxed);
            s.retired.push((h, false, t));
        }
        _ => {
            if in_set {
                apply(gpu, &mut s, &[h], true);
            }
            drop(s);
            // SAFETY: our object, released once, out of the set and of any
            // work.
            unsafe { (gpu.wm.NSObject_release)(h) };
        }
    }
}

/// `h`, which its maker releases itself (tarponmsc's `tiles` calls, which
/// release a heap and the buffer over it together), leaves the set as
/// [`release`] has it leave: once the work sent before is done. The set's
/// reference taken here keeps it alive until then.
pub(crate) fn leave(gpu: &Gpu, h: Handle) {
    if h == 0 {
        return;
    }
    // An allocation early command buffers of ray-tracing work may name goes
    // (`preencode`).
    crate::preencode::moved();
    // SAFETY: our live object; `release` drops this reference.
    unsafe { (gpu.wm.NSObject_retain)(h) };
    release(gpu, h);
}

/// The writable alias `[at, at + len)` (`alias`) is freed once the work
/// sent before is done, after the buffer over it (let go before it).
pub(crate) fn release_alias(at: usize, len: usize) {
    let gate = epochs::mark();
    if gate != 0 {
        state().limbo_aliases.push((at, len), gate);
        epochs::IN_LIMBO.fetch_add(1, Ordering::Relaxed);
        return;
    }
    match submit::ticket() {
        Some(t) => state().aliases.push((at, len, t)),
        None => alias::free(at, len),
    }
}

/// Adds what is pending, and lets go of what no work still uses, before
/// a submission. Pure-removal `MTLResidencySet` commits (when no new
/// allocations are pending) are deferred until at least [`DEFER_REMOVALS`]
/// ready allocations accumulate or [`drain`] runs at `Present`, avoiding
/// per-submission residency-set commits on the hot submit path.
pub(crate) fn flush(gpu: &Gpu) {
    flush_inner(gpu, false);
}

/// Whether additions wait for a flush: what a command buffer about to be
/// committed must not leave behind ([`flush_before_commit`]).
pub(crate) fn needs_flush_before_commit() -> bool {
    pending_len() != 0
}

/// The residency sets take in what was made since the last flush, for a
/// command buffer of lane `lane` that is about to be committed: its
/// encoding made allocations (argument chunks) after the flush at the head
/// of its submission. The second lane's set gets them too.
pub(crate) fn flush_before_commit(gpu: &Gpu, lane: usize) {
    if !active() {
        return;
    }
    if commit_wait() {
        // Both sets' commits in progress finish first (their locks), then
        // everything pending joins, on both lanes.
        drop(tiles());
        drop(state());
        flush(gpu);
        flush_lane(gpu, 1);
        flush_lane(gpu, crate::lanes::STAGING);
        return;
    }
    if needs_flush_before_commit() {
        flush(gpu);
    }
    flush_lane(gpu, lane);
}

/// Drains all retired allocations and aliases whose GPU work has completed,
/// called once per frame after `Present`.
pub(crate) fn drain(gpu: &Gpu) {
    flush_inner(gpu, true);
}

/// What [`promote`] needs, read before any lock is taken: the epochs ended
/// by now, then the ticket of everything sent by now (so of all the work of
/// those epochs). `None` where nothing waits in limbo.
#[derive(Clone, Copy)]
struct Promotion {
    closed: u64,
    /// The ticket of the work in flight (`submit::ticket`); 0 where none.
    ticket: u64,
}

fn promotion() -> Option<Promotion> {
    if epochs::IN_LIMBO.load(Ordering::Relaxed) == 0 {
        return None;
    }
    if epochs::lists_enabled() {
        epochs::expire_stale();
    }
    // In this order: whatever ended before `closed` was read has been sent,
    // so `ticket` covers it.
    let closed = epochs::EPOCHS.closed();
    let ticket = submit::ticket().unwrap_or(0);
    Some(Promotion { closed, ticket })
}

/// Objects in limbo whose epochs ended take the ordinary way out: a ticket
/// of the work sent by now (none: nothing is in flight, ready at once).
fn promote(s: &mut State, p: Promotion) {
    let mut n = 0u64;
    for (h, in_set) in s.limbo.take_ready(p.closed) {
        s.retired.push((h, in_set, p.ticket));
        n += 1;
    }
    for (at, len) in s.limbo_aliases.take_ready(p.closed) {
        s.aliases.push((at, len, p.ticket));
        n += 1;
    }
    if n > 0 {
        epochs::IN_LIMBO.fetch_sub(n, Ordering::Relaxed);
    }
}

fn flush_inner(gpu: &Gpu, force_remove: bool) {
    let promoting = promotion();
    let done = submit::done_ticket();
    flush_tiles(gpu, done, promoting);
    let mut s = state();
    if let Some(p) = promoting {
        promote(&mut s, p);
    }
    let needs_add = !s.failed && (s.set == 0 || !s.pending.is_empty());
    let mut ready_in_set = 0usize;
    let mut ready_other = 0usize;
    for &(_, in_set, t) in &s.retired {
        if t <= done {
            if in_set {
                ready_in_set += 1;
            } else {
                ready_other += 1;
            }
        }
    }
    let do_remove = ready_in_set > 0
        && (needs_add || force_remove || s.failed || ready_in_set >= DEFER_REMOVALS);
    let any_ready_aliases =
        !do_remove && ready_in_set == 0 && s.aliases.iter().any(|&(_, _, t)| t <= done);
    if !needs_add && !do_remove && ready_other == 0 && !any_ready_aliases {
        return;
    }

    let mut ready_release = Vec::new();
    let mut remove = Vec::new();
    if do_remove || ready_other > 0 {
        let mut keep = Vec::with_capacity(s.retired.len());
        for item in s.retired.drain(..) {
            if item.2 <= done && (do_remove || !item.1) {
                if item.1 {
                    remove.push(item.0);
                }
                ready_release.push(item.0);
            } else {
                keep.push(item);
            }
        }
        s.retired = keep;
    }

    if !s.failed && (needs_add || !remove.is_empty()) {
        apply(gpu, &mut s, &remove, true);
    }

    // Aliases must only be freed after the buffers over them have been
    // released: skip freeing aliases when ready in-set buffers were deferred.
    let mut ready_aliases = Vec::new();
    if (do_remove || ready_in_set == 0) && !s.aliases.is_empty() {
        let mut keep = Vec::with_capacity(s.aliases.len());
        for item in s.aliases.drain(..) {
            if item.2 <= done {
                ready_aliases.push((item.0, item.1));
            } else {
                keep.push(item);
            }
        }
        s.aliases = keep;
    }
    drop(s);
    for h in ready_release {
        // SAFETY: our object, released once, out of the set and of any work.
        unsafe { (gpu.wm.NSObject_release)(h) };
    }
    // After the buffers over them.
    for (at, len) in ready_aliases {
        alias::free(at, len);
    }
}

/// Commits of a residency set that took this long are told (the first 200).
const SLOW_COMMIT_MS: u128 = 50;

/// Commits `s`'s pending additions and `remove` to its set: the one set
/// (`main`) or the tiles' ([`TILES`]), made first if need be.
fn apply(gpu: &Gpu, s: &mut State, remove: &[Handle], main: bool) {
    let Some(msc) = gpu.msc else {
        s.failed = true;
        if main {
            ACTIVE.store(false, Ordering::Release);
        } else {
            let add = std::mem::take(&mut s.pending);
            state().pending.extend(add);
        }
        return;
    };
    let add = std::mem::take(&mut s.pending);
    let first = s.set == 0;
    let started = std::time::Instant::now();
    // SAFETY: our device, queue and set; the allocations are live (a
    // removal comes before its release).
    let done = unsafe { msc.residency(gpu.device, gpu.queue, &mut s.set, &add, remove) };
    let took = started.elapsed();
    if took.as_millis() >= SLOW_COMMIT_MS {
        static TOLD: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if TOLD.fetch_add(1, Ordering::Relaxed) < 200 {
            eprintln!(
                "tarpon-d3d12: a commit of {} residency set took {:.1} ms ({} added, {} removed)",
                if main { "the" } else { "the tiles'" },
                took.as_secs_f64() * 1e3,
                add.len(),
                remove.len()
            );
        }
    }
    if done.is_ok() {
        mirror(
            gpu,
            msc,
            s,
            &add,
            remove,
            if main { "the" } else { "the tiles'" },
        );
    }
    if !main {
        if let Err(why) = done {
            // Only the making of the set fails: what it was to hold joins
            // the one set instead, as does what comes later.
            eprintln!(
                "tarpon-d3d12: no residency set for heaps and sparse buffers ({why}); they join the one set"
            );
            s.failed = true;
            state().pending.extend(add);
        }
        return;
    }
    if first && done.is_ok() {
        tracing::info!("tarpon-d3d12: allocations resident through a residency set");
        eprintln!("tarpon-d3d12: allocations resident through a residency set");
    }
    if let Err(why) = done {
        eprintln!("tarpon-d3d12: no residency set ({why}); draws declare what they use");
        s.failed = true;
    }
    ACTIVE.store(s.set != 0 && !s.failed, Ordering::Release);
}

/// After `add` joined and `remove` left the set of `s` (`which`), with
/// `TARPON_ASYNC_QUEUE=1`: noted in what it holds, the additions left for
/// the second lane's set ([`flush_lane`]), the removals made there now
/// (before the release behind them).
fn mirror(
    gpu: &Gpu,
    msc: &tarpon_metal::Msc,
    s: &mut State,
    add: &[Handle],
    remove: &[Handle],
    which: &str,
) {
    if !crate::lanes::on() {
        return;
    }
    let members = s.members.get_or_insert_with(Default::default);
    members.extend(add.iter().copied());
    for h in remove {
        members.remove(h);
    }
    for lane in [1, crate::lanes::STAGING] {
        let (set, pending, failed) = lane_fields(s, lane);
        if *set == 0 || *failed {
            continue;
        }
        pending.extend_from_slice(add);
        let mut gone = Vec::new();
        for &h in remove {
            match pending.iter().position(|&p| p == h) {
                Some(i) => {
                    pending.swap_remove(i);
                }
                None => gone.push(h),
            }
        }
        if gone.is_empty() {
            continue;
        }
        let queue = crate::lanes::metal_queue(gpu, lane);
        // SAFETY: our device, the lane's queue and set; the allocations are
        // live (a removal comes before its release).
        if let Err(why) = unsafe { msc.residency(gpu.device, queue, set, &[], &gone) } {
            eprintln!(
                "tarpon-d3d12: {which} residency set of a second Metal queue failed a removal ({why})"
            );
            *failed = true;
        }
    }
}

/// Before a submission on lane `lane` (`lanes`): its residency sets get
/// what the first lane's hold and they lack yet (made with all of it, and
/// added to the lane's queue, the first time).
pub(crate) fn flush_lane(gpu: &Gpu, lane: usize) {
    flush_lane_one(gpu, lane);
    // `TARPON_STAGING_LANE_EAGER=1`: the staging lane's sets are made with
    // the compute lane's, before any staging copy.
    if lane == 1 && crate::lanes::staging_eager() && crate::lanes::staging_active() {
        flush_lane_one(gpu, crate::lanes::STAGING);
    }
}

fn flush_lane_one(gpu: &Gpu, lane: usize) {
    if lane == 0 || !crate::lanes::active() || (lane == crate::lanes::STAGING && !crate::lanes::staging_active()) {
        return;
    }
    let Some(msc) = gpu.msc else { return };
    let queue = crate::lanes::metal_queue(gpu, lane);
    for (state, which) in [(&STATE, "the"), (&TILES, "the tiles'")] {
        let mut s = state.lock().unwrap_or_else(|e| e.into_inner());
        if s.set == 0 || s.failed {
            continue;
        }
        let members: Vec<Handle> = s
            .members
            .as_ref()
            .map(|m| m.iter().copied().collect())
            .unwrap_or_default();
        let (set, pending, failed) = lane_fields(&mut s, lane);
        if *failed {
            continue;
        }
        let add: Vec<Handle> = if *set == 0 {
            pending.clear();
            members
        } else if pending.is_empty() {
            continue;
        } else {
            std::mem::take(pending)
        };
        let first = *set == 0;
        let started = std::time::Instant::now();
        // SAFETY: our device, the lane's queue and set; the allocations are
        // live (removals reach this set before their release).
        let done = unsafe { msc.residency(gpu.device, queue, set, &add, &[]) };
        let took = started.elapsed();
        match done {
            Ok(()) if first => eprintln!(
                "tarpon-d3d12: {which} residency set of the second Metal queue made with {} allocations ({:.1} ms)",
                add.len(),
                took.as_secs_f64() * 1e3
            ),
            Ok(()) if took.as_millis() >= SLOW_COMMIT_MS => eprintln!(
                "tarpon-d3d12: a commit of {which} residency set of the second Metal queue took {:.1} ms ({} added)",
                took.as_secs_f64() * 1e3,
                add.len()
            ),
            Ok(()) => {}
            Err(why) => {
                eprintln!(
                    "tarpon-d3d12: no {which} residency set for the second Metal queue ({why})"
                );
                *failed = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_lane_has_its_own_set_fields() {
        let mut s = State::default();
        *lane_fields(&mut s, 1).0 = 7;
        *lane_fields(&mut s, crate::lanes::STAGING).0 = 9;
        lane_fields(&mut s, 1).1.push(1);
        assert_eq!((s.lane_set, s.stage_set), (7, 9));
        assert_eq!((s.lane_pending.len(), s.stage_pending.len()), (1, 0));
        assert!(!s.lane_failed && !s.stage_failed);
    }

    #[test]
    fn describe_tells_what_a_set_lacks() {
        let mut s = State::default();
        assert_eq!(
            describe("the", &s),
            "the set not made: 0 additions pending, 0 let go and kept, 0 in limbo; second lane's set not made, lacking 0"
        );
        s.set = 7;
        s.lane_set = 9;
        s.pending = vec![1, 2, 3];
        s.lane_pending = vec![4, 5];
        s.lane_failed = true;
        assert_eq!(
            describe("tiles'", &s),
            "tiles' set made: 3 additions pending, 0 let go and kept, 0 in limbo; second lane's set made, lacking 2 (failed)"
        );
    }

    #[test]
    fn an_addition_waits_for_the_flush_a_commit_makes() {
        // Nothing waits where nothing was added; an addition (a chunk made
        // while a command buffer was encoded) asks for the flush.
        let before = pending_len();
        add(0x7f00_0000_1000);
        assert!(needs_flush_before_commit());
        assert_eq!(pending_len(), before + 1);
        let mut s = state();
        let i = s.pending.iter().position(|&h| h == 0x7f00_0000_1000).unwrap();
        s.pending.swap_remove(i);
    }

    #[test]
    fn the_diagnostic_switches_ask_for_exactly_one() {
        assert!(asks(Some("1")));
        assert!(asks(Some(" 1 ")));
        assert!(!asks(Some("0")));
        assert!(!asks(Some("")));
        assert!(!asks(None));
    }

    #[test]
    fn summary_does_not_wait_for_a_set_another_thread_holds() {
        // A commit holds the set for 100 ms and more: a report of a failed
        // command buffer, made on the completion thread, must not queue
        // behind it.
        let held = TILES.lock().unwrap_or_else(|e| e.into_inner());
        let text = summary();
        drop(held);
        assert!(text.contains("tiles' set busy"), "{text}");
        assert!(text.starts_with("residency: the set"), "{text}");
    }
}
