//! `TARPON_RT_PREENCODE_PROBE=1` (counting only, off by default; works with
//! `TARPON_RT_PREENCODE` off): the d3d12 side of the probe whose record
//! format, comparison and counters are `tarpon_metal::rtprobe`.
//!
//! The recorder of the ray-tracing pieces (`tarpon-hle`) registers a function
//! that reads a piece's exact inputs ([`TarponRtProbeRegister`]).
//! `tarpon-gpu` calls [`TarponRtProbe`] at the two points a pre-encode could
//! be asked at, with the lists of a launch job: the piece's inputs are
//! written down in its [`Recorded`](crate::external::Recorded). Right before
//! a piece is encoded in place on the launch path ([`in_place`]) they are
//! read again and compared with both records.
//!
//! Nothing is encoded early, no command buffer is made, and the function the
//! recorder gave reads state only (it places no key, takes no lock a launch
//! waits on and writes nothing but the piece's own record).

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use tarpon_metal::rtprobe::{Asked, Inputs, Point, Tally};

type InputsFn = unsafe extern "system" fn(ctx: *mut c_void, fence_set: u32, out: *mut u64, cap: usize) -> usize;

/// The recorder's inputs function, or 0.
static INPUTS_FN: AtomicUsize = AtomicUsize::new(0);
/// `tarpon-gpu`'s guard function at the last ask, or 0.
static GUARD_FN: AtomicUsize = AtomicUsize::new(0);
/// Counters since the last report line, and since the start.
static TALLY: Mutex<Tally> = Mutex::new(Tally::new());
static TOTAL: Mutex<Tally> = Mutex::new(Tally::new());

/// What a piece's record holds: the inputs at each ask point.
pub(crate) type Asks = Mutex<[Option<Asked>; Point::COUNT]>;

/// The recorder gives its inputs function.
///
/// # Safety
/// `f` is an `extern "system" fn(ctx, fence_set, out, cap) -> usize` that stays valid for the run.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponRtProbeRegister(f: usize) {
    INPUTS_FN.store(f, Ordering::Release);
}

/// Whether the probe has a function to read inputs with.
pub(crate) fn active() -> bool {
    INPUTS_FN.load(Ordering::Acquire) != 0
}

/// A piece's inputs now (`fence_set`: the chain fence it is encoded behind is not 0).
fn gather(work: &external::Recorded, fence_set: bool) -> Option<Inputs> {
    let f = INPUTS_FN.load(Ordering::Acquire);
    if f == 0 {
        return None;
    }
    // SAFETY: registered by the recorder: `extern "system" fn(ctx, fence_set, out, cap) -> usize`.
    let f = unsafe { std::mem::transmute::<usize, InputsFn>(f) };
    let ctx = work.work().ctx;
    let mut buf = vec![0u64; 256];
    for _ in 0..4 {
        // SAFETY: the piece's context is live while its `Recorded` is; `buf` has `cap` words.
        let n = unsafe { f(ctx, u32::from(fence_set), buf.as_mut_ptr(), buf.len()) };
        if n <= buf.len() {
            buf.truncate(n);
            return Some(Inputs::from_words(buf));
        }
        buf = vec![0u64; n + 64];
    }
    None
}

/// A piece's exact inputs now, for the pre-encode (`TARPON_RT_PREENCODE=2`): what its encode reads, or None
/// where the recorder gave no function.
pub(crate) fn inputs_now(work: &external::Recorded, fence_set: bool) -> Option<Inputs> {
    gather(work, fence_set)
}

fn guard_with(f: usize) -> u64 {
    if f == 0 {
        return 0;
    }
    // SAFETY: set by `TarponRtProbe` from `tarpon-gpu`: `extern "system" fn() -> u64`.
    unsafe { std::mem::transmute::<usize, unsafe extern "system" fn() -> u64>(f)() }
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ crate::preencode::moved_count()
}

/// Writes down the inputs of the ray-tracing pieces in `lists` (the lists of a launch job) at ask point `point`
/// (0 submit, 1 release). `guard` is `tarpon-gpu`'s guard function.
///
/// # Safety
/// `lists` is `count` command lists (or null entries) of this DLL, `guard` null or `extern "system" fn() -> u64`.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponRtProbe(
    lists: *const Option<ID3D12CommandList>,
    count: u32,
    point: u32,
    guard: usize,
) {
    if lists.is_null() || !active() || point as usize >= Point::COUNT {
        return;
    }
    GUARD_FN.store(guard, Ordering::Release);
    // SAFETY: by the caller.
    let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
    for list in lists.iter().flatten() {
        let Ok(list) = list.cast_object_ref::<List>() else {
            continue;
        };
        let recorded = list.cmds.lock().unwrap_or_else(|e| e.into_inner()).clone();
        for cmd in &recorded.cmds {
            if let Cmd::Metal(work) = cmd
                && work.is_rt()
                && let Some(inputs) = gather(work, true)
            {
                let g = guard_with(GUARD_FN.load(Ordering::Acquire));
                work.probe.lock().unwrap_or_else(|e| e.into_inner())[point as usize] = Some(Asked { inputs, guard: g });
            }
        }
    }
}

/// A piece of ray-tracing work is about to be encoded in place on the launch path: its inputs now, compared
/// with the ones written down at each ask point.
pub(crate) fn in_place(work: &external::Recorded, fence_set: bool) {
    if !active() {
        return;
    }
    let Some(now) = gather(work, fence_set) else {
        return;
    };
    let guard_now = guard_with(GUARD_FN.load(Ordering::Acquire));
    let asked = std::mem::take(&mut *work.probe.lock().unwrap_or_else(|e| e.into_inner()));
    let mut t = TALLY.lock().unwrap_or_else(|e| e.into_inner());
    t.pieces += 1;
    for (p, point) in [Point::Submit, Point::Release].into_iter().enumerate() {
        t.note(point, asked[p].as_ref(), &now, guard_now);
    }
}

/// The counters since the last line, per present, or empty when nothing was compared.
pub(crate) fn report(per: f64) -> String {
    let t = std::mem::take(&mut *TALLY.lock().unwrap_or_else(|e| e.into_inner()));
    if t.pieces == 0 {
        return String::new();
    }
    let mut total = TOTAL.lock().unwrap_or_else(|e| e.into_inner());
    total.add(&t);
    format!("; {}", tarpon_metal::rtprobe::line(&t, &total, per))
}
