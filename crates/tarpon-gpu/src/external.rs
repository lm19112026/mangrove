//! Host work that a host library records into a title's command list in
//! place of a console one (the host's FidelityFX upscaler, MetalFX upscaler,
//! and MetalFX frame generation): the host device, a title texture's host copy
//! in the state the library is told, the host list itself, private Metal
//! interop exports of `tarpon-d3d12`, and the frame-generation snapshot ring.

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12GraphicsCommandList, ID3D12Resource,
};
use windows::Win32::Graphics::Dxgi::IDXGISwapChain3;
use windows::core::Interface;

use crate::object::Object;

/// The host D3D12 device, created on first use; `None` without a host GPU.
pub fn host_device() -> Option<ID3D12Device> {
    crate::host::host().map(|h| h.device.clone())
}

/// A title texture's host copy, moved to the host resource `state` in the
/// title list `list`, and the state it is in: `state` without the bits the
/// host copy cannot take (see `host::legal_state`). What the list records
/// next finds it there and must leave it there. The list holds the texture
/// until it is reset. `None` for a buffer, or without a host list.
pub fn host_texture(
    list: *const Object,
    resource: *const Object,
    state: u32,
) -> Option<(ID3D12Resource, u32)> {
    let host = crate::list::host_list(list)?;
    let texture = crate::resource::host_resource(resource)?.clone();
    crate::list::ensure_state(host, resource, state);
    let state = crate::host::legal_state(&texture, state);
    Some((texture, state))
}

/// Runs `f` with the host list behind the title list `list` (open for
/// recording); `None` without one. What `f` binds (descriptor heaps, root
/// signatures, pipeline) is replaced before the list's next draw or
/// dispatch.
pub fn record<R>(
    list: *const Object,
    f: impl FnOnce(&ID3D12GraphicsCommandList) -> R,
) -> Option<R> {
    let mut out = None;
    crate::list::with_state(list, |host, state| {
        out = Some(f(&host.list));
        state.host_state_lost();
    });
    out
}

/// A span in `TARPON_TITLE_SPLIT=1`'s accounting for a host-library entry
/// that translates the title's lists on the title's thread (the RT builder):
/// its time is counted under the caller's own line, not under the methods it
/// replays. Keep it until the entry returns.
#[must_use]
pub struct TitleSpan {
    _span: crate::title_split::Span,
}

/// Starts a [`TitleSpan`] (counted at the caller's `file:line`).
#[track_caller]
pub fn title_span() -> TitleSpan {
    TitleSpan {
        _span: crate::title_split::enter(crate::title_split::Kind::List),
    }
}

/// `TARPON_DEFER_RT_WORK=1` (off by default; toggled by `TARPON_AB`): host
/// work recorded into a title list that defers ([`record_metal_work`]) is
/// written down in the list like a title call and replayed in order by the
/// translation pool, instead of translating everything the title recorded
/// so far on the title's thread, once per piece.
static DEFER_WORK: crate::ab::Switch = crate::ab::Switch::new("TARPON_DEFER_RT_WORK");

/// Test override of [`DEFER_WORK`] (0: the switch, 1: off, 2: on).
#[cfg(test)]
pub(crate) static DEFER_WORK_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// `TARPON_TLAS_BATCH=1` (off by default; toggled by `TARPON_AB`): the exact top-level builds of one piece of
/// ray-tracing work are encoded as one batch (`tarponmsc-unix`, `FLUSH_TOPS`) instead of one chain each.
static TLAS_BATCH: crate::ab::Switch = crate::ab::Switch::new("TARPON_TLAS_BATCH");

/// Whether [`TLAS_BATCH`] is on now.
pub fn tlas_batch_on() -> bool {
    TLAS_BATCH.on()
}

/// `TARPON_RT_EXACT_TOP_FLAT=1` (off by default; toggled by `TARPON_AB`): the exact top level is written as the
/// header and the instance nodes in instance order only (`tarponmsc-unix`, `encode_top_flat`).
static TOP_FLAT: crate::ab::Switch = crate::ab::Switch::new("TARPON_RT_EXACT_TOP_FLAT");

/// Whether [`TOP_FLAT`] is on now.
pub fn top_flat_on() -> bool {
    TOP_FLAT.on()
}

/// `TARPON_RT_RESIDENCY_SET=1` (off by default; toggled by `TARPON_AB`): the kept bottom-level structures are
/// resident through one persistent residency set in `tarponmsc-unix`, not a `useResources` list over all of them
/// in every Metal top-level build's encoder (`rt_call::RESIDENCY_SET`).
static RT_RESIDENCY_SET: crate::ab::Switch = crate::ab::Switch::new("TARPON_RT_RESIDENCY_SET");

/// Whether [`RT_RESIDENCY_SET`] is on now.
pub fn rt_residency_set_on() -> bool {
    RT_RESIDENCY_SET.on()
}

/// `TARPON_RT_TLAS_REUSE=1` (off by default; toggled by `TARPON_AB`): a destination's Metal top level is built or
/// refitted into the structure it already has (when big enough) instead of a new allocation per build
/// (`rt_call::TLAS_REUSE`).
static RT_TLAS_REUSE: crate::ab::Switch = crate::ab::Switch::new("TARPON_RT_TLAS_REUSE");

/// Whether [`RT_TLAS_REUSE`] is on now.
pub fn rt_tlas_reuse_on() -> bool {
    RT_TLAS_REUSE.on()
}

/// `TARPON_RT_TOP_KEPT_MAP=1` (off by default; toggled by `TARPON_AB`): the table of the kept bottom levels a Metal
/// top-level build reads is persistent in `tarponmsc-unix`, not rebuilt at every call (`rt_call::KEPT_MAP`).
static RT_TOP_KEPT_MAP: crate::ab::Switch = crate::ab::Switch::new("TARPON_RT_TOP_KEPT_MAP");

/// Whether [`RT_TOP_KEPT_MAP`] is on now.
pub fn rt_top_kept_map_on() -> bool {
    RT_TOP_KEPT_MAP.on()
}

/// `TARPON_RT_SIZE_CACHE=1` (off by default; toggled by `TARPON_AB`): Metal's acceleration structure size queries are
/// cached by the layout of the descriptor in `tarponmsc-unix`, for sizing only (`rt_call::SIZE_CACHE`).
static RT_SIZE_CACHE: crate::ab::Switch = crate::ab::Switch::new("TARPON_RT_SIZE_CACHE");

/// Whether [`RT_SIZE_CACHE`] is on now.
pub fn rt_size_cache_on() -> bool {
    RT_SIZE_CACHE.on()
}

/// `TARPON_RT_SWEEP_ONCE=1` (off by default; toggled by `TARPON_AB`): `tarponmsc-unix` sweeps its flights once per piece
/// (at the pre-encode's begin, or at a command buffer's first request in place), not at every request
/// (`rt_call::SWEEP_ONCE`).
static RT_SWEEP_ONCE: crate::ab::Switch = crate::ab::Switch::new("TARPON_RT_SWEEP_ONCE");

/// Whether [`RT_SWEEP_ONCE`] is on now.
pub fn rt_sweep_once_on() -> bool {
    RT_SWEEP_ONCE.on()
}

/// `TARPON_RT_LEAF_KEPT_MAP=1` (off by default; toggled by `TARPON_AB`): the leaf directory table of the instance-word
/// kernel is persistent in `tarponmsc-unix`, not copied and sorted at every top level (`rt_call::LEAF_KEPT_MAP`).
static RT_LEAF_KEPT_MAP: crate::ab::Switch = crate::ab::Switch::new("TARPON_RT_LEAF_KEPT_MAP");

/// Whether [`RT_LEAF_KEPT_MAP`] is on now.
pub fn rt_leaf_kept_map_on() -> bool {
    RT_LEAF_KEPT_MAP.on()
}

fn defer_work_on() -> bool {
    #[cfg(test)]
    match DEFER_WORK_FORCE.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    DEFER_WORK.on()
}

/// Pieces of host work written down in a list, and those a replay found no
/// host list for (their context released), since the last frame line.
static WORK_DEFERRED: AtomicU64 = AtomicU64::new(0);
static WORK_REFUSED: AtomicU64 = AtomicU64::new(0);

/// (Deferred, refused at replay) since the last call.
pub(crate) fn take_work_counts() -> (u64, u64) {
    (
        WORK_DEFERRED.swap(0, Ordering::Relaxed),
        WORK_REFUSED.swap(0, Ordering::Relaxed),
    )
}

fn work_words(work: &tarpon_metal::external::Work) -> [usize; 4] {
    [
        work.run as usize,
        work.release as usize,
        work.ctx as usize,
        work.label as usize,
    ]
}

fn work_from_words(w: [usize; 4]) -> tarpon_metal::external::Work {
    // SAFETY: the words are those of a `Work` taken by `work_words`: its two
    // function pointers, its context and its label.
    unsafe {
        tarpon_metal::external::Work {
            run: std::mem::transmute::<
                usize,
                unsafe extern "system" fn(*mut c_void, tarpon_metal::Handle, tarpon_metal::Handle),
            >(w[0]),
            release: std::mem::transmute::<usize, unsafe extern "system" fn(*mut c_void)>(w[1]),
            ctx: w[2] as *mut c_void,
            label: w[3] as *const std::ffi::c_char,
        }
    }
}

/// The debug trace of a test: what the translation does to the list, in
/// order (the exactness test compares it with the switch on and off).
#[cfg(test)]
pub(crate) static TRACE: Mutex<Vec<String>> = Mutex::new(Vec::new());

#[cfg(test)]
pub(crate) fn trace(what: impl FnOnce() -> String) {
    TRACE.lock().unwrap_or_else(|e| e.into_inner()).push(what());
}

/// Records host Metal `work` into the title list `list` at its current
/// position. Ownership of `work.ctx` transfers to the list in every case
/// (`work.release` runs if the work is not recorded). True if recorded.
///
/// With `TARPON_DEFER_RT_WORK=1` and a list that defers, the work is written
/// down as a command and recorded into the host list when the list is
/// translated, at the same place in its order: where it stands among the
/// title's calls, and the state it leaves ([`host_state_lost`]), are those
/// of recording it at once. Otherwise (or if the list does not defer) it is
/// recorded at once, which first translates what the title wrote down.
///
/// [`host_state_lost`]: crate::draw::State::host_state_lost
pub fn record_metal_work(list: *const Object, work: tarpon_metal::external::Work) -> bool {
    if defer_work_on()
        && metal_record_supported()
        && crate::list::defer::record_external(list, work_words(&work))
    {
        WORK_DEFERRED.fetch_add(1, Ordering::Relaxed);
        return true;
    }
    record(list, |host_list| {
        #[cfg(test)]
        trace(|| format!("{:#x} work {:#x}", list as usize, work.ctx as usize));
        metal_record(host_list, &work)
    })
    .unwrap_or_else(|| {
        // SAFETY: `record` did not run, so the work is still ours.
        unsafe { (work.release)(work.ctx) };
        false
    })
}

/// The translation of a [`record_metal_work`] command: records the work
/// into the list's current host list and drops its recorded state, as the
/// immediate recording does. Called by the list's replay, where
/// `with_state` does not translate again (the list is being translated).
pub(crate) fn replay_metal_work(list: *const Object, words: [usize; 4]) {
    let work = work_from_words(words);
    let mut ran = false;
    crate::list::with_state(list, |host, state| {
        #[cfg(test)]
        trace(|| format!("{:#x} work {:#x}", list as usize, work.ctx as usize));
        // Takes the context in every case (`metal_record`).
        metal_record(&host.list, &work);
        state.host_state_lost();
        ran = true;
    });
    if !ran {
        WORK_REFUSED.fetch_add(1, Ordering::Relaxed);
        // SAFETY: no host list took the work: the context is still the list's.
        unsafe { (work.release)(work.ctx) };
    }
}

/// `TARPON_RT_PREENCODE=2` (off by default; toggled by `TARPON_AB`): the ray-tracing builds' pieces of recorded
/// Metal work in a flight's lists are encoded into command buffers of their own on a pool thread when the
/// flight's launch job is made, instead of inside an encode part at the launch (`tarpon-d3d12`'s `preencode`).
/// The launch commits them in order at the pieces' places; a piece whose exact inputs changed since its encode
/// (`rt_probe_register`'s record) is aborted, with everything outstanding (the unix side's undo journal), and
/// encoded in place as before.
///
/// `TARPON_RT_PREENCODE=1`, the first version (a global guard, no undo; it left ray tracing off in a game run
/// and could refit from structures that never ran), is refused: any value but `2` leaves the switch off, with
/// a warning once.
static RT_PREENCODE: crate::ab::Switch = crate::ab::Switch::new("TARPON_RT_PREENCODE");

/// Whether the environment asks for `TARPON_RT_PREENCODE=2` (the only version there is).
fn rt_preencode_mode_2() -> bool {
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| match std::env::var("TARPON_RT_PREENCODE") {
        Ok(v) if v.trim() == "2" => true,
        Ok(v) if v.trim() != "0" && !v.trim().is_empty() => {
            tracing::warn!(
                "TARPON_RT_PREENCODE={v}: only 2 is supported (1, the version without an undo journal, is refused); pre-encoding stays off"
            );
            false
        }
        _ => false,
    })
}

/// Whether `TARPON_RT_PREENCODE=2` is on now (read per flight).
pub(crate) fn rt_preencode_on() -> bool {
    #[cfg(test)]
    if TEST_ASK_EARLY.load(Ordering::Relaxed) != 0 {
        return true;
    }
    RT_PREENCODE.on() && rt_preencode_mode_2()
}

/// Whether `TARPON_RT_PREENCODE=2` is asked for in this run (in the environment or named in `TARPON_AB`): the
/// recorder then gives `tarpon-d3d12` its input and transaction functions.
pub fn rt_preencode_requested() -> bool {
    RT_PREENCODE.requested() && rt_preencode_mode_2()
}

/// `TARPON_PREENCODE_ASK_EARLY=1` (off by default; toggled by `TARPON_AB`; needs `TARPON_RT_PREENCODE=2`): the
/// pieces of a title submission are asked for when its lists are settled (in the title's `ExecuteCommandLists`,
/// before the flight's launch job is made), not in `submit_launch`: the pool then works beside the flight in the
/// air. The launch still adopts a piece only from the front of the line and only when its inputs are the ones it
/// read; a piece asked early whose inputs changed meanwhile is aborted and encoded in place.
static RT_PREENCODE_ASK_EARLY: crate::ab::Switch = crate::ab::Switch::new("TARPON_PREENCODE_ASK_EARLY");

/// Pieces asked early and submissions asked for, since the last read ([`take_early_asks`]).
static EARLY_PIECES: AtomicU64 = AtomicU64::new(0);
static EARLY_CALLS: AtomicU64 = AtomicU64::new(0);
/// RT pieces seen in the lists of title submissions when they were settled, by queue kind (0 direct, 1 compute,
/// 2 copy or other); submissions by kind; and pieces asked in `submit_launch` that no early ask had asked.
static SEEN_PIECES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static SEEN_CALLS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static LAUNCH_ASKED: AtomicU64 = AtomicU64::new(0);

/// Per host list (by its raw pointer) with RT pieces: how many, when settled, when released to the preparation.
struct Stamp {
    /// The host list's raw D3D12 pointer (what a launch job names it by).
    raw: usize,
    pieces: u32,
    settled: std::time::Instant,
    released: Option<std::time::Instant>,
}
static STAMPS: std::sync::Mutex<Vec<(usize, Stamp)>> = std::sync::Mutex::new(Vec::new());
/// Lead times in microseconds, weighted by pieces: settle -> release, release -> `submit_launch`'s ask; pieces of each.
static LEAD_US: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Tests: 0 as the environment says, 1 ask-early off, 2 on (and the pre-encode on with either).
#[cfg(test)]
pub(crate) static TEST_ASK_EARLY: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// Whether the ask counters run: with the ask-early switch asked for (in the environment or `TARPON_AB`).
pub(crate) fn early_counters_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if TEST_ASK_EARLY.load(Ordering::Relaxed) != 0 {
        return true;
    }
    *ON.get_or_init(|| RT_PREENCODE_ASK_EARLY.requested() && rt_preencode_mode_2())
}

/// Counts the RT pieces in the settled `segments` of a title submission on a queue of `kind` (a census; asks nothing).
#[cfg(windows)]
pub(crate) fn note_settled_pieces(segments: &[std::sync::Arc<crate::host::HostList>], kind: u32) {
    if !early_counters_on() || segments.is_empty() {
        return;
    }
    static FN: OnceLock<Option<unsafe extern "system" fn(*const Option<windows::Win32::Graphics::Direct3D12::ID3D12CommandList>, u32) -> u32>> =
        OnceLock::new();
    let Some(f) = *FN.get_or_init(|| {
        d3d12_export(c"TarponRtPieceCount").map(|f| {
            // SAFETY: exact `TarponRtPieceCount` ABI exported by `tarpon-d3d12`.
            unsafe { std::mem::transmute(f) }
        })
    }) else {
        return;
    };
    let k = (kind as usize).min(2);
    let now = std::time::Instant::now();
    let mut total = 0u32;
    for s in segments {
        let list: Option<windows::Win32::Graphics::Direct3D12::ID3D12CommandList> = s.list.cast().ok();
        // SAFETY: a live list of our D3D12 for the call.
        let n = unsafe { f(&raw const list, 1) };
        if n > 0 {
            total += n;
            let mut st = STAMPS.lock().unwrap_or_else(|e| e.into_inner());
            if st.len() > 4096 {
                st.clear();
            }
            st.push((std::sync::Arc::as_ptr(s) as usize, Stamp { raw: list.as_ref().map_or(0, |l| windows::core::Interface::as_raw(l) as usize), pieces: n, settled: now, released: None }));
        }
    }
    SEEN_PIECES[k].fetch_add(u64::from(total), Ordering::Relaxed);
    SEEN_CALLS[k].fetch_add(1, Ordering::Relaxed);
}

/// The held queues released `segments` to the preparation: the lead time since they were settled.
#[cfg(windows)]
pub(crate) fn note_released_pieces(segments: &[std::sync::Arc<crate::host::HostList>]) {
    if !early_counters_on() {
        return;
    }
    let now = std::time::Instant::now();
    let mut st = STAMPS.lock().unwrap_or_else(|e| e.into_inner());
    for s in segments {
        let key = std::sync::Arc::as_ptr(s) as usize;
        if let Some((_, stamp)) = st.iter_mut().find(|(k, st)| *k == key && st.released.is_none()) {
            stamp.released = Some(now);
            LEAD_US[0].fetch_add(u64::from(stamp.pieces) * now.duration_since(stamp.settled).as_micros() as u64, Ordering::Relaxed);
            LEAD_US[1].fetch_add(u64::from(stamp.pieces), Ordering::Relaxed);
        }
    }
}

/// `submit_launch` is where the pieces of these lists would have been asked: the lead time since their release.
#[cfg(windows)]
pub(crate) fn note_launch_lists(lists: &[Option<windows::Win32::Graphics::Direct3D12::ID3D12CommandList>]) {
    if !early_counters_on() {
        return;
    }
    let now = std::time::Instant::now();
    let mut st = STAMPS.lock().unwrap_or_else(|e| e.into_inner());
    for l in lists.iter().flatten() {
        use windows::core::Interface;
        let raw = l.as_raw() as usize;
        // The host list's `Arc` points at the HostList, whose `list` is this object: match by the list's raw pointer.
        if let Some(i) = st.iter().position(|(_, stamp)| stamp.released.is_some() && stamp.raw == raw) {
            let (_, stamp) = st.swap_remove(i);
            if let Some(r) = stamp.released {
                LEAD_US[2].fetch_add(u64::from(stamp.pieces) * now.duration_since(r).as_micros() as u64, Ordering::Relaxed);
                LEAD_US[3].fetch_add(u64::from(stamp.pieces), Ordering::Relaxed);
            }
        }
    }
}


/// Lead times: (ms from settle to release, per piece), (ms from release to the launch's ask, per piece).
pub(crate) fn take_lead_ms() -> (f64, f64) {
    let l: Vec<u64> = LEAD_US.iter().map(|a| a.swap(0, Ordering::Relaxed)).collect();
    (l[0] as f64 / 1e3 / l[1].max(1) as f64, l[2] as f64 / 1e3 / l[3].max(1) as f64)
}

/// The census since the last call: `[(pieces, submissions); 3]` by queue kind, and the pieces `submit_launch` asked.
pub(crate) fn take_settled_census() -> ([(u64, u64); 3], u64) {
    (
        std::array::from_fn(|k| (SEEN_PIECES[k].swap(0, Ordering::Relaxed), SEEN_CALLS[k].swap(0, Ordering::Relaxed))),
        LAUNCH_ASKED.swap(0, Ordering::Relaxed),
    )
}

/// Counts what `submit_launch`'s ask found still to ask (pieces no early ask asked).
pub(crate) fn note_launch_asked(n: u32) {
    if early_counters_on() {
        LAUNCH_ASKED.fetch_add(u64::from(n), Ordering::Relaxed);
    }
}

/// Whether `TARPON_PREENCODE_ASK_EARLY` is on now (read per release) and the pre-encode with it.
pub(crate) fn rt_preencode_ask_early_on() -> bool {
    #[cfg(test)]
    match TEST_ASK_EARLY.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    RT_PREENCODE_ASK_EARLY.on() && rt_preencode_on()
}

/// `(pieces, submissions)` asked early since the last call.
pub(crate) fn take_early_asks() -> (u64, u64) {
    (EARLY_PIECES.swap(0, Ordering::Relaxed), EARLY_CALLS.swap(0, Ordering::Relaxed))
}

/// Asks for the RT pieces of the host lists `segments` a held queue just released, in the order they launch in (see
/// [`RT_PREENCODE_ASK_EARLY`]); how many pieces were asked. Not for a second host queue's lists (they are not asked
/// in `submit_launch` either).
#[cfg(windows)]
pub(crate) fn rt_preencode_ask_early(segments: &[std::sync::Arc<crate::host::HostList>]) -> u32 {
    if segments.is_empty() || !rt_preencode_ask_early_on() {
        return 0;
    }
    if crate::host::gpu_copies::async_queue() || crate::host::split::applies() {
        return 0;
    }
    let lists: Vec<Option<windows::Win32::Graphics::Direct3D12::ID3D12CommandList>> =
        segments.iter().map(|s| s.list.cast().ok()).collect();
    let asked = rt_preencode_ask(&lists);
    EARLY_CALLS.fetch_add(1, Ordering::Relaxed);
    EARLY_PIECES.fetch_add(u64::from(asked), Ordering::Relaxed);
    asked
}

/// What the pieces' encoding reads of this side, as one number: the copies of
/// title memory (`rt_memory`'s cache key) and the lookups of direct memory.
/// A different value at the launch than when a piece was encoded drops it.
#[cfg(windows)]
extern "system" fn rt_guard_fn() -> u64 {
    crate::shadow::rt_guard()
}

#[cfg(windows)]
type PreEncodeFn = unsafe extern "system" fn(
    queue: *mut c_void,
    lists: *const Option<windows::Win32::Graphics::Direct3D12::ID3D12CommandList>,
    count: u32,
    guard: usize,
) -> u32;

#[cfg(windows)]
fn d3d12_export(name: &std::ffi::CStr) -> Option<unsafe extern "system" fn() -> isize> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    let _ = host_device()?;
    // SAFETY: `d3d12.dll` is loaded and the name is NUL-terminated.
    let module = unsafe { GetModuleHandleA(c"d3d12.dll".as_ptr().cast()) };
    if module.is_null() {
        return None;
    }
    // SAFETY: valid module handle and NUL-terminated export name.
    unsafe { GetProcAddress(module, name.as_ptr().cast()) }
}

/// Asks `tarpon-d3d12` to encode the ray-tracing pieces in `lists` ahead of
/// their launch on the host's first queue (when `TARPON_RT_PREENCODE` is on);
/// how many pieces were asked.
#[cfg(windows)]
pub(crate) fn rt_preencode_ask(
    lists: &[Option<windows::Win32::Graphics::Direct3D12::ID3D12CommandList>],
) -> u32 {
    static FN: OnceLock<Option<PreEncodeFn>> = OnceLock::new();
    if lists.is_empty() || !rt_preencode_on() {
        return 0;
    }
    let Some(f) = *FN.get_or_init(|| {
        d3d12_export(c"TarponPreEncode").map(|f| {
            // SAFETY: exact `TarponPreEncode` ABI exported by `tarpon-d3d12`.
            unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, PreEncodeFn>(f) }
        })
    }) else {
        return 0;
    };
    let Some(host) = crate::host::host() else {
        return 0;
    };
    let queue = host.queue();
    // SAFETY: live lists of the host device and its queue, for the call.
    unsafe { f(queue.as_raw(), lists.as_ptr(), lists.len() as u32, rt_guard_fn as *const () as usize) }
}

/// Whether the calling thread is encoding a piece of recorded Metal work
/// ahead of its launch (`TARPON_RT_PREENCODE`): `tarpon-hle`'s `run` then
/// refuses what would make the piece differ from encoding in place.
pub fn pre_encoding() -> bool {
    #[cfg(windows)]
    {
        static FN: OnceLock<Option<unsafe extern "system" fn() -> u32>> = OnceLock::new();
        let f = FN.get_or_init(|| {
            d3d12_export(c"TarponInPreEncode").map(|f| {
                // SAFETY: exact `TarponInPreEncode` ABI exported by `tarpon-d3d12`.
                unsafe {
                    std::mem::transmute::<unsafe extern "system" fn() -> isize, unsafe extern "system" fn() -> u32>(f)
                }
            })
        });
        // SAFETY: a thread-local read.
        f.is_some_and(|f| unsafe { f() } != 0)
    }
    #[cfg(not(windows))]
    {
        false
    }
}

/// The piece being encoded ahead did not do all it should (no memory source,
/// a lock busy, a refusal): its command buffer is dropped and the piece is
/// encoded in place. No effect outside a pre-encode.
pub fn pre_encode_taint() {
    #[cfg(windows)]
    {
        static FN: OnceLock<Option<unsafe extern "system" fn()>> = OnceLock::new();
        let f = FN.get_or_init(|| {
            d3d12_export(c"TarponPreEncodeTaint").map(|f| {
                // SAFETY: exact `TarponPreEncodeTaint` ABI exported by `tarpon-d3d12`.
                unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, unsafe extern "system" fn()>(f) }
            })
        });
        if let Some(f) = f {
            // SAFETY: a thread-local write.
            unsafe { f() };
        }
    }
}

/// `TARPON_RT_PREENCODE_PROBE=1` (counting only, off by default; works with `TARPON_RT_PREENCODE` off): for
/// every piece of ray-tracing work, its exact inputs are written down at the two points a pre-encode could be
/// asked at (a flight's submission, and its release after the landing) and compared with the inputs at the
/// encode in place on the launch path. Nothing is encoded early and no state is changed.
pub fn rt_probe_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_RT_PREENCODE_PROBE"))
}

/// The hle's inputs function: writes a piece's inputs (`ctx` is the piece's context) into `out` (`cap` words)
/// and returns their number (more than `cap`: nothing written).
pub type RtProbeInputsFn = unsafe extern "system" fn(ctx: *mut c_void, fence_set: u32, out: *mut u64, cap: usize) -> usize;

/// Gives `tarpon-d3d12` the function that reads a piece's inputs (`TARPON_RT_PREENCODE_PROBE`).
pub fn rt_probe_register(f: RtProbeInputsFn) {
    #[cfg(windows)]
    {
        type RegisterFn = unsafe extern "system" fn(usize);
        if let Some(r) = d3d12_export(c"TarponRtProbeRegister") {
            // SAFETY: exact `TarponRtProbeRegister` ABI exported by `tarpon-d3d12`.
            let r = unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, RegisterFn>(r) };
            // SAFETY: the function pointer stays valid for the run.
            unsafe { r(f as usize) };
        }
    }
    #[cfg(not(windows))]
    let _ = f;
}

/// The recorder's transaction function: `op` 1 begin, 2 end, 3 adopt, 4 abort of a pre-encode of the command
/// buffer `cmdbuf` (see `tarpon-d3d12`'s `preencode`).
pub type RtTxFn = unsafe extern "system" fn(op: u32, cmdbuf: u64) -> u32;

/// Gives `tarpon-d3d12` the function that runs the unix side's pre-encode transactions.
pub fn rt_tx_register(f: RtTxFn) {
    #[cfg(windows)]
    {
        type RegisterFn = unsafe extern "system" fn(usize);
        if let Some(r) = d3d12_export(c"TarponRtTxRegister") {
            // SAFETY: exact `TarponRtTxRegister` ABI exported by `tarpon-d3d12`.
            let r = unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, RegisterFn>(r) };
            // SAFETY: the function pointer stays valid for the run.
            unsafe { r(f as usize) };
        }
    }
    #[cfg(not(windows))]
    let _ = f;
}

/// Writes down the inputs of the ray-tracing pieces in `lists` at ask point `point` (0 submit, 1 release),
/// when the probe is on.
#[cfg(windows)]
pub(crate) fn rt_probe_ask(
    lists: &[Option<windows::Win32::Graphics::Direct3D12::ID3D12CommandList>],
    point: u32,
) {
    type ProbeFn = unsafe extern "system" fn(
        lists: *const Option<windows::Win32::Graphics::Direct3D12::ID3D12CommandList>,
        count: u32,
        point: u32,
        guard: usize,
    );
    static FN: OnceLock<Option<ProbeFn>> = OnceLock::new();
    if lists.is_empty() || !rt_probe_on() {
        return;
    }
    let Some(f) = *FN.get_or_init(|| {
        d3d12_export(c"TarponRtProbe").map(|f| {
            // SAFETY: exact `TarponRtProbe` ABI exported by `tarpon-d3d12`.
            unsafe { std::mem::transmute::<unsafe extern "system" fn() -> isize, ProbeFn>(f) }
        })
    }) else {
        return;
    };
    // SAFETY: live lists of the host device, for the call.
    unsafe { f(lists.as_ptr(), lists.len() as u32, point, rt_guard_fn as *const () as usize) }
}

/// Private exports of Tarpon's native Metal `d3d12.dll`.
struct MetalExports {
    texture: tarpon_metal::external::TextureFn,
    record: tarpon_metal::external::RecordFn,
    buffer: Option<tarpon_metal::external::BufferFn>,
    resident: Option<tarpon_metal::external::ResidentFn>,
    present_pace: Option<tarpon_metal::external::PresentPaceFn>,
}

fn metal_exports() -> Option<&'static MetalExports> {
    static EXPORTS: OnceLock<Option<MetalExports>> = OnceLock::new();
    EXPORTS
        .get_or_init(|| {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            // Ensure host device / d3d12.dll is loaded.
            let _ = host_device()?;
            // SAFETY: `d3d12.dll` is loaded and names are NUL-terminated.
            let module = unsafe { GetModuleHandleA(c"d3d12.dll".as_ptr().cast()) };
            if module.is_null() {
                return None;
            }
            // SAFETY: valid module handle and NUL-terminated export name.
            let texture =
                unsafe { GetProcAddress(module, tarpon_metal::external::TEXTURE.as_ptr().cast()) }
                    .map(|f| {
                        // SAFETY: exact `TarponMetalTexture` ABI exported by `tarpon-d3d12`.
                        unsafe {
                            std::mem::transmute::<
                                unsafe extern "system" fn() -> isize,
                                tarpon_metal::external::TextureFn,
                            >(f)
                        }
                    })?;
            // SAFETY: valid module handle and NUL-terminated export name.
            let record =
                unsafe { GetProcAddress(module, tarpon_metal::external::RECORD.as_ptr().cast()) }
                    .map(|f| {
                    // SAFETY: exact `TarponMetalRecord` ABI exported by `tarpon-d3d12`.
                    unsafe {
                        std::mem::transmute::<
                            unsafe extern "system" fn() -> isize,
                            tarpon_metal::external::RecordFn,
                        >(f)
                    }
                })?;
            // SAFETY: valid module handle and NUL-terminated export name.
            let present_pace = unsafe {
                GetProcAddress(module, tarpon_metal::external::PRESENT_PACE.as_ptr().cast())
            }
            .map(|f| {
                // SAFETY: exact `TarponPresentPace` ABI exported by `tarpon-d3d12`.
                unsafe {
                    std::mem::transmute::<
                        unsafe extern "system" fn() -> isize,
                        tarpon_metal::external::PresentPaceFn,
                    >(f)
                }
            });
            // SAFETY: valid module handle and NUL-terminated export name.
            let buffer =
                unsafe { GetProcAddress(module, tarpon_metal::external::BUFFER.as_ptr().cast()) }
                    .map(|f| {
                        // SAFETY: exact `TarponMetalBuffer` ABI exported by `tarpon-d3d12`.
                        unsafe {
                            std::mem::transmute::<
                                unsafe extern "system" fn() -> isize,
                                tarpon_metal::external::BufferFn,
                            >(f)
                        }
                    });
            // SAFETY: valid module handle and NUL-terminated export name.
            let resident =
                unsafe { GetProcAddress(module, tarpon_metal::external::RESIDENT.as_ptr().cast()) }
                    .map(|f| {
                        // SAFETY: exact `TarponMetalResident` ABI exported by `tarpon-d3d12`.
                        unsafe {
                            std::mem::transmute::<
                                unsafe extern "system" fn() -> isize,
                                tarpon_metal::external::ResidentFn,
                            >(f)
                        }
                    });
            Some(MetalExports {
                texture,
                record,
                buffer,
                resident,
                present_pace,
            })
        })
        .as_ref()
}

/// Whether the active `d3d12.dll` exports `TarponMetalTexture` and
/// `TarponMetalRecord` (i.e. `--host metal`).
pub fn metal_record_supported() -> bool {
    metal_exports().is_some()
}

/// Queries the underlying Metal texture of a host `ID3D12Resource`.
pub fn metal_texture(resource: &ID3D12Resource) -> Option<tarpon_metal::external::Texture> {
    let exports = metal_exports()?;
    let mut out = tarpon_metal::external::Texture::default();
    // SAFETY: live resource pointer and writable stack struct.
    let hr = unsafe { (exports.texture)(resource.as_raw(), &mut out) };
    (hr >= 0 && out.texture != 0).then_some(out)
}

/// The Metal buffer behind a host buffer `ID3D12Resource` (`None` for a
/// texture, or from a `d3d12.dll` without the export).
pub fn metal_buffer(resource: &ID3D12Resource) -> Option<tarpon_metal::external::Buffer> {
    let f = metal_exports()?.buffer?;
    let mut out = tarpon_metal::external::Buffer::default();
    // SAFETY: live resource pointer and writable stack struct.
    let hr = unsafe { f(resource.as_raw(), &mut out) };
    (hr >= 0 && out.buffer != 0).then_some(out)
}

/// The title memory the host holds, for the GPU to read by address
/// (`TARPON_RT_METAL_BUILD`, `tarpon-hle`'s `rt_metal_build`): the device,
/// `(title address, length, GPU address)` triples sorted by address and
/// without overlaps, and the Metal buffers they lie in. `None` where the
/// host is not the Metal one or a lock is busy (the caller skips that build).
#[derive(Debug, Clone, Default)]
pub struct RtMemory {
    pub device: u64,
    pub segments: Vec<u64>,
    /// The Metal buffer of each segment (parallel to the triples, repeats allowed).
    pub buffers: Vec<u64>,
}

/// The copies every page table names, as [`RtMemory`]. Cached per copy
/// generation.
pub fn rt_memory() -> Option<Arc<RtMemory>> {
    #[cfg(windows)]
    {
        use std::sync::Mutex;
        static CACHE: Mutex<Option<(u64, Arc<RtMemory>)>> = Mutex::new(None);
        let generation = crate::shadow::generation();
        let mut cache = CACHE.try_lock().ok()?;
        if let Some((g, m)) = cache.as_ref().filter(|(g, _)| *g == generation) {
            let _ = g;
            return Some(m.clone());
        }
        let copies = crate::memory::rt_copies()?;
        let mut mem = RtMemory::default();
        let mut last_end = 0u64;
        for (start, len, gpu, resource) in copies {
            // Overlapping pieces: the first stands.
            if start < last_end || len == 0 || gpu == 0 {
                continue;
            }
            let Some(b) = metal_buffer(&resource) else {
                continue;
            };
            mem.device = b.device;
            mem.segments.extend_from_slice(&[start, len, gpu]);
            mem.buffers.push(b.buffer);
            last_end = start.saturating_add(len);
        }
        if mem.device == 0 || mem.segments.is_empty() {
            return None;
        }
        let mem = Arc::new(mem);
        *cache = Some((generation, mem.clone()));
        Some(mem)
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// The ray-query path (`TARPON_RT_QUERY`): makes the Metal allocations in `resident` resident on the
/// queue (once each; an acceleration structure the unix side made) and binds the top-level structure
/// whose header is at `header_va` at the heap slot the translated shaders read. How many heaps got it.
pub fn rt_bind(resident: &[u64]) {
    rt_resident(resident);
    #[cfg(windows)]
    crate::descriptor::note_rtas_bound();
}

/// The slot the top-level structure built at `dest` is bound in (`tarpon_shader::rtslots`: the first free probe of
/// its key, the same place every time) and the GPU addresses of that slot's heap entry in each shader-visible
/// view heap that has them, plus every entry no structure has claimed yet, which holds this one until its own
/// arrives (a query against an entry nothing was bound to would see garbage; this way it sees a structure).
/// `None` when the key cannot be placed (no free probe, or key 0): the caller turns ray tracing off.
pub fn rt_slots(dest: u64) -> Option<(u32, Vec<u64>)> {
    rt_slots_with(dest, true)
}

/// [`rt_slots`] without placing the key (`TARPON_RT_PREENCODE_PROBE`): what a call would return now, with
/// the table, the log and the counters left as they are. A key not placed yet is answered as if it were
/// (its slot first, then the free entries without it).
pub fn rt_slots_peek(dest: u64) -> Option<(u32, Vec<u64>)> {
    rt_slots_with(dest, false)
}

fn rt_slots_with(dest: u64, place: bool) -> Option<(u32, Vec<u64>)> {
    #[cfg(windows)]
    {
        use tarpon_shader::rtslots::{PROBES, SLOTS, key_of, probe};
        static KEYS: Mutex<[u32; SLOTS as usize]> = Mutex::new([0; SLOTS as usize]);
        let key = key_of(dest);
        if key == 0 {
            if place {
                tracing::warn!(
                    dest = format_args!("{dest:#x}"),
                    "TARPON_RT_QUERY: a top-level structure with key 0 cannot be bound"
                );
            }
            return None;
        }
        let mut keys = KEYS.lock().unwrap_or_else(|e| e.into_inner());
        let mut own = None;
        if tarpon_shader::rtslots::resolve_by_hash() {
            // Diagnostic: the home slot, whoever holds it.
            let s = probe(key, 0);
            if place {
                keys[s as usize] = key;
            }
            own = Some(s);
        }
        for j in 0..PROBES {
            if own.is_some() {
                break;
            }
            let s = probe(key, j);
            if keys[s as usize] == key {
                own = Some(s);
                break;
            }
            if keys[s as usize] == 0 {
                if place {
                    keys[s as usize] = key;
                }
                own = Some(s);
                break;
            }
        }
        static PLACED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if place
            && let Some(s) = own
            && PLACED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 48
        {
            tracing::info!(
                dest = format_args!("{dest:#x}"),
                key = format_args!("{key:#x}"),
                slot = s,
                "TARPON_RT_QUERY: a top-level structure is bound (key = dest >> 8, what a walk's base register must equal)"
            );
        }
        let Some(own) = own else {
            if !place {
                return None;
            }
            tracing::warn!(
                dest = format_args!("{dest:#x}"),
                "TARPON_RT_QUERY: no free slot among the {PROBES} probes of this top-level structure: ray tracing is turned off"
            );
            return None;
        };
        let mut indices = vec![own];
        indices.extend((0..SLOTS).filter(|&k| keys[k as usize] == 0 && (place || k != own)));
        Some((own, crate::descriptor::rtas_slots(&indices)))
    }
    #[cfg(not(windows))]
    {
        let _ = (dest, place);
        None
    }
}

/// The GPU addresses of the leaf-table heap entry (`emit::LEAF_TABLE_VIEW`) in each shader-visible view heap that
/// has room for it: the unix side writes the table's buffer view there, on the GPU, behind the instance words.
pub fn rt_leaf_slots() -> Vec<u64> {
    #[cfg(windows)]
    {
        crate::descriptor::rtas_slots(&[
            tarpon_shader::emit::TLAS_VIEW - tarpon_shader::emit::LEAF_TABLE_VIEW
        ])
    }
    #[cfg(not(windows))]
    {
        Vec::new()
    }
}

/// Makes Metal allocations (acceleration structures the unix side made) resident on the queue, once each.
pub fn rt_resident(handles: &[u64]) {
    #[cfg(windows)]
    {
        use std::collections::HashSet;
        static MADE: Mutex<Option<HashSet<u64>>> = Mutex::new(None);
        let Some(f) = metal_exports().and_then(|e| e.resident) else {
            return;
        };
        let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
        let made = made.get_or_insert_with(HashSet::new);
        // `TARPON_PROTECT_PROBE=2`: counts the ray-tracing call in progress.
        let _probe = crate::protect_probe::rt();
        for &h in handles {
            if made.insert(h) {
                // SAFETY: a live Metal allocation made by the unix side.
                unsafe { f(h, 1) };
            }
        }
    }
    #[cfg(not(windows))]
    let _ = handles;
}

/// Records Metal work directly into a host `ID3D12GraphicsCommandList`.
/// Ownership of `work.ctx` transfers to the command list (which always calls
/// `work.release`, including on error).
pub fn metal_record(list: &ID3D12GraphicsCommandList, work: &tarpon_metal::external::Work) -> bool {
    let Some(exports) = metal_exports() else {
        // SAFETY: caller expects `release` on failure just like `TarponMetalRecord`.
        unsafe { (work.release)(work.ctx) };
        return false;
    };
    // SAFETY: live host list and valid `Work` contract.
    let hr = unsafe { (exports.record)(list.as_raw(), work) };
    hr >= 0
}

/// Passed to [`present_pace`] for "frame generation asks for nothing this
/// turn": the interval's or the GPU pacer's ask applies again.
pub const PACE_CLEAR: f64 = -1.0;

/// Sets display pacing (`presentDrawable:afterMinimumDuration:`) on a
/// `tarpon-d3d12` swap chain; `0.0` shows the picture at once (the
/// interpolated one; `TARPON_FG_PACE_EXACT=0` makes it clear the pace as
/// before), [`PACE_CLEAR`] clears the pace.
pub fn present_pace(swap_chain: &IDXGISwapChain3, seconds: f64) -> bool {
    let Some(pace) = metal_exports().and_then(|e| e.present_pace) else {
        return false;
    };
    // SAFETY: live swap chain interface pointer.
    unsafe { pace(swap_chain.as_raw().cast::<c_void>(), seconds) >= 0 }
}

/// Encodes a Metal blit texture-to-texture copy of `size` from `(0, 0)` of
/// `src` to `(0, 0)` of `dst`, properly ordered with `fence`.
///
/// # Safety
/// `cmdbuf` has no encoder open; `fence` is 0 or a live `MTLFence`; `src` and
/// `dst` are live Metal textures of compatible format and at least `size`.
pub unsafe fn encode_blit_copy(
    wm: &tarpon_metal::Winemetal,
    cmdbuf: tarpon_metal::Handle,
    fence: tarpon_metal::Handle,
    src: tarpon_metal::Handle,
    dst: tarpon_metal::Handle,
    size: [u32; 2],
) {
    use tarpon_metal::{CmdBase, CmdCopyTextureToTexture, CmdFence, Origin, Size, blit};
    let mut update = CmdFence {
        base: CmdBase::new(blit::UPDATE_FENCE),
        fence,
    };
    let mut copy = CmdCopyTextureToTexture {
        base: CmdBase::new(blit::COPY_TEXTURE_TO_TEXTURE),
        src,
        src_slice: 0,
        src_level: 0,
        src_origin: Origin::default(),
        src_size: Size {
            width: u64::from(size[0].max(1)),
            height: u64::from(size[1].max(1)),
            depth: 1,
        },
        dst,
        dst_slice: 0,
        dst_level: 0,
        dst_origin: Origin::default(),
    };
    if fence != 0 {
        copy.base.next.ptr = (&raw const update.base).cast();
    }
    let mut wait = CmdFence {
        base: CmdBase::new(blit::WAIT_FOR_FENCE),
        fence,
    };
    wait.base.next.ptr = (&raw const copy.base).cast();
    let head = if fence != 0 { &wait.base } else { &copy.base };
    // SAFETY: by caller; commands live on this stack through `encodeCommands`.
    unsafe {
        let encoder = (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
        (wm.MTLBlitCommandEncoder_encodeCommands)(encoder, head);
        (wm.MTLCommandEncoder_endEncoding)(encoder);
    }
    let _ = &mut update;
}

/// Whether MVFG frame generation (`TARPON_MVFG=1`) is requested and
/// supported by the active Metal host. It is checked first: with both it and
/// `TARPON_FRAMEGEN` set, MVFG's own generation takes the pair (the host
/// logs that once).
pub fn mvfg_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::switch::on("TARPON_MVFG");
        if asked && !metal_record_supported() {
            tracing::warn!(
                "TARPON_MVFG=1 requested, but native Metal host exports are unavailable"
            );
            return false;
        }
        if asked {
            tracing::info!("MVFG frame generation enabled (TARPON_MVFG=1)");
        }
        asked
    })
}

/// Whether MVFG generates pictures now: it was enabled at the start and the
/// in-game menu has not turned it off.
pub fn mvfg_active() -> bool {
    mvfg_enabled() && tarpon_core::overlay::registry().get_bool(tarpon_core::overlay::Id::Mvfg)
}

/// Whether MetalFX Frame Generation generates pictures now: enabled at the
/// start and not turned off in the menu.
pub fn framegen_active() -> bool {
    framegen_enabled()
        && tarpon_core::overlay::registry().get_bool(tarpon_core::overlay::Id::Framegen)
}

/// Whether MetalFX Frame Generation (`TARPON_FRAMEGEN=1`) is requested and
/// supported by the active Metal host.
pub fn framegen_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = crate::switch::on("TARPON_FRAMEGEN");
        if asked && !metal_record_supported() {
            tracing::warn!(
                "TARPON_FRAMEGEN=1 requested, but native Metal host exports are unavailable"
            );
            return false;
        }
        if asked {
            tracing::info!("MetalFX Frame Generation enabled (TARPON_FRAMEGEN=1)");
        }
        asked
    })
}

/// Packed depth + motion-vector snapshot and camera metadata handed off from
/// `fidelityfx::ffxDispatch` to `Host::present` for frame interpolation.
#[derive(Clone)]
pub struct FrameGenSnapshot {
    /// Monotone generation assigned when the command list carrying this
    /// snapshot is submitted (`ExecuteCommandLists`), or directly pushed.
    pub generation: u64,
    pub snapshot: Arc<tarpon_metal::framegen::Owned>,
    pub render: [u32; 2],
    pub motion_scale: [f32; 2],
    pub jitter: [f32; 2],
    pub frame_ms: f32,
    pub near: f32,
    pub far: f32,
    pub fov_radians: f32,
    pub reset: bool,
    pub depth_reversed: bool,
}

const FG_POOL_LIMIT: usize = 8;
const FG_RING_LIMIT: usize = 8;

static NEXT_FG_GENERATION: AtomicU64 = AtomicU64::new(1);
static FG_RING: Mutex<VecDeque<FrameGenSnapshot>> = Mutex::new(VecDeque::new());

struct SnapshotPool {
    render: [u32; 2],
    slots: Vec<Arc<tarpon_metal::framegen::Owned>>,
}

static FG_POOL: Mutex<Option<SnapshotPool>> = Mutex::new(None);

/// Acquires a reusable RGBA32Float snapshot texture of `render` size from a
/// small ring pool (allocating lazily up to [`FG_POOL_LIMIT`] textures so
/// queued async presents never overwrite an in-flight snapshot).
pub fn acquire_framegen_snapshot(
    wm: &tarpon_metal::Winemetal,
    device: tarpon_metal::Handle,
    render: [u32; 2],
) -> Option<Arc<tarpon_metal::framegen::Owned>> {
    let mut guard = FG_POOL.lock().unwrap_or_else(|e| e.into_inner());
    let pool = match guard.as_mut() {
        Some(p) if p.render == render => p,
        _ => {
            *guard = Some(SnapshotPool {
                render,
                slots: Vec::with_capacity(FG_POOL_LIMIT),
            });
            guard.as_mut().unwrap()
        }
    };
    for slot in &pool.slots {
        if Arc::strong_count(slot) == 1 {
            return Some(slot.clone());
        }
    }
    let tex = Arc::new(tarpon_metal::framegen::new_snapshot(wm, device, render)?);
    if pool.slots.len() < FG_POOL_LIMIT {
        pool.slots.push(tex.clone());
    }
    Some(tex)
}

/// Attaches a packed snapshot to the title command `list` that recorded its
/// pack pass, so it is published into the handoff ring only when that list is
/// submitted (`ExecuteCommandLists`) and cleared if the list is reset first.
pub fn attach_framegen_snapshot(list: *const Object, snap: FrameGenSnapshot) {
    if list.is_null() {
        let _ = push_framegen_snapshot(snap);
    } else {
        crate::list::set_framegen_snapshot(list, snap);
    }
}

/// Pushes a submitted snapshot into the handoff ring with a fresh monotone
/// generation and returns that generation.
pub fn push_framegen_snapshot(mut snap: FrameGenSnapshot) -> u64 {
    let generation = NEXT_FG_GENERATION.fetch_add(1, Ordering::Relaxed);
    snap.generation = generation;
    let mut ring = FG_RING.lock().unwrap_or_else(|e| e.into_inner());
    while ring.len() >= FG_RING_LIMIT {
        ring.pop_front();
    }
    ring.push_back(snap);
    generation
}

/// Takes the most recent submitted snapshot for a `PresentX` call and drains
/// any older unconsumed snapshots from the ring.
pub fn take_latest_framegen_snapshot() -> Option<FrameGenSnapshot> {
    let mut ring = FG_RING.lock().unwrap_or_else(|e| e.into_inner());
    let latest = ring.pop_back();
    ring.clear();
    latest
}

/// Counters of frames presented by FrameGen: `[interpolated, real]`.
static FG_PRESENTED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// In-between pictures FrameGen presented since the start (the window
/// caption's pictures a second, `crate::caption`).
static FG_GENERATED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_framegen_presented(interpolated: bool) {
    FG_PRESENTED[usize::from(!interpolated)].fetch_add(1, Ordering::Relaxed);
    if interpolated {
        FG_GENERATED.fetch_add(1, Ordering::Relaxed);
    }
}

/// In-between pictures FrameGen presented since the start.
pub(crate) fn framegen_generated() -> u64 {
    FG_GENERATED.load(Ordering::Relaxed)
}

pub(crate) fn take_framegen_presented() -> (u64, u64) {
    (
        FG_PRESENTED[0].swap(0, Ordering::Relaxed),
        FG_PRESENTED[1].swap(0, Ordering::Relaxed),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_snapshot(
        jitter_x: f32,
        reset: bool,
    ) -> (FrameGenSnapshot, Arc<tarpon_metal::framegen::Owned>) {
        let owned = Arc::new(tarpon_metal::framegen::Owned(0));
        let snap = FrameGenSnapshot {
            generation: 0,
            snapshot: owned.clone(),
            render: [1280, 720],
            motion_scale: [1.0, 1.0],
            jitter: [jitter_x, 0.25],
            frame_ms: 16.6,
            near: 0.1,
            far: 1000.0,
            fov_radians: 1.0,
            reset,
            depth_reversed: true,
        };
        (snap, owned)
    }

    #[test]
    fn framegen_ring_assigns_monotone_generations_and_drains_completely() {
        let _ = take_latest_framegen_snapshot();
        let (s1, o1) = dummy_snapshot(0.1, false);
        let (s2, o2) = dummy_snapshot(0.2, true);
        let g1 = push_framegen_snapshot(s1);
        let g2 = push_framegen_snapshot(s2);
        assert!(
            g2 > g1,
            "generations must increase monotonically ({g1} -> {g2})"
        );

        let taken = take_latest_framegen_snapshot().expect("latest snapshot");
        assert_eq!(taken.generation, g2);
        assert_eq!(taken.jitter[0], 0.2);
        assert!(taken.reset);
        // Older snapshot was drained and released; ring does not retain entries.
        assert_eq!(Arc::strong_count(&o1), 1);
        assert!(take_latest_framegen_snapshot().is_none());
        drop(taken);
        assert_eq!(Arc::strong_count(&o2), 1);
    }
}
