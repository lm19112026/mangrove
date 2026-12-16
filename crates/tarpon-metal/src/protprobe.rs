//! The protect probe's PE half of the tarponmsc side (`TARPON_PROTECT_PROBE=2`,
//! counting only; every entry point is one `OnceLock` read when the probe
//! is off).
//!
//! The unix library (`crates/tarponmsc-unix`'s `protprobe`) samples the
//! guard thread's leaf frames while a `VirtualProtect` runs long, and holds
//! three counters every DLL of the process shares ([`Counters`]: the game's
//! Mach VM calls, ray-tracing unix calls and xmem map calls in progress).
//! The blocks here are laid out field for field as the unix library's.

use std::sync::atomic::{AtomicU32, Ordering};

/// Bytes of one symbol in a sample (NUL-terminated).
pub const SYM_LEN: usize = 56;
/// The leaf and up to six callers.
pub const MAX_FRAMES: usize = 7;
/// Samples returned per slow call.
pub const MAX_SAMPLES: usize = 3;
/// Holder entries returned per slow call.
pub const MAX_HOLDERS: usize = 8;

pub const OP_REGISTER: u32 = 0;
pub const OP_BEGIN: u32 = 1;
pub const OP_END: u32 = 2;
pub const OP_CPU: u32 = 3;
pub const OP_CONFIG: u32 = 4;
pub const OP_COUNTERS: u32 = 5;
pub const OP_STATS: u32 = 6;

/// What runs now, in all of the process's DLLs.
#[repr(C)]
pub struct Counters {
    /// Our Mach VM calls.
    pub mach: AtomicU32,
    /// Ray-tracing unix calls.
    pub rt: AtomicU32,
    /// xmem map and unmap calls.
    pub xmem: AtomicU32,
    pub reserved: AtomicU32,
}

impl Counters {
    /// Counters at zero (tests; the process's own live in the unix library).
    pub const fn new() -> Counters {
        Counters {
            mach: AtomicU32::new(0),
            rt: AtomicU32::new(0),
            xmem: AtomicU32::new(0),
            reserved: AtomicU32::new(0),
        }
    }

    /// What runs now: Mach calls, ray-tracing calls, xmem calls.
    pub fn sample(&self) -> [u32; 3] {
        [
            self.mach.load(Ordering::Relaxed),
            self.rt.load(Ordering::Relaxed),
            self.xmem.load(Ordering::Relaxed),
        ]
    }
}

impl Default for Counters {
    fn default() -> Self {
        Counters::new()
    }
}

/// One sample of a thread (`protprobe::SampleOut`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SampleOut {
    pub state: u32,
    pub n_frames: u32,
    pub suspend_ns: u64,
    pub frames: [[u8; SYM_LEN]; MAX_FRAMES],
}

impl SampleOut {
    pub const ZERO: SampleOut = SampleOut {
        state: 0,
        n_frames: 0,
        suspend_ns: 0,
        frames: [[0; SYM_LEN]; MAX_FRAMES],
    };

    /// Frame `i` as text.
    pub fn frame(&self, i: usize) -> &str {
        let f = &self.frames[i];
        std::str::from_utf8(&f[..f.iter().position(|&b| b == 0).unwrap_or(SYM_LEN)]).unwrap_or("?")
    }
}

/// One holder candidate (`protprobe::HolderOut`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct HolderOut {
    pub count: u32,
    pub reserved: u32,
    pub name: [u8; 2 * SYM_LEN],
}

impl HolderOut {
    pub const ZERO: HolderOut = HolderOut {
        count: 0,
        reserved: 0,
        name: [0; 2 * SYM_LEN],
    };

    /// The name as text.
    pub fn text(&self) -> &str {
        std::str::from_utf8(
            &self.name[..self
                .name
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(self.name.len())],
        )
        .unwrap_or("?")
    }
}

/// A request to unix call 19 (`protprobe::ProbeParams`, field for field).
#[repr(C)]
pub struct ProbeParams {
    pub op: u32,
    pub slot: u32,
    pub arg0: u64,
    pub arg1: u64,
    pub cpu_ns: u64,
    pub n_samples: u32,
    pub n_holders: u32,
    pub samples: [SampleOut; MAX_SAMPLES],
    pub holders: [HolderOut; MAX_HOLDERS],
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<SampleOut>() == 16 + SYM_LEN * MAX_FRAMES);
const _: () = assert!(size_of::<HolderOut>() == 8 + 2 * SYM_LEN);

impl ProbeParams {
    /// A block for `op`, everything else zero.
    pub fn new(op: u32) -> Box<ProbeParams> {
        Box::new(ProbeParams {
            op,
            slot: 0,
            arg0: 0,
            arg1: 0,
            cpu_ns: 0,
            n_samples: 0,
            n_holders: 0,
            samples: [SampleOut::ZERO; MAX_SAMPLES],
            holders: [HolderOut::ZERO; MAX_HOLDERS],
            error: [0; 256],
        })
    }
}

/// Whether `TARPON_PROTECT_PROBE=2` (read once).
pub fn v2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_PROTECT_PROBE").is_some_and(|v| v == "2"))
}

/// The process-wide counters of the unix library, whatever the switch says
/// (tests); `None` without a tarponmsc that has them.
#[cfg(windows)]
pub fn shared_counters() -> Option<&'static Counters> {
    static C: std::sync::OnceLock<Option<&'static Counters>> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        let msc = crate::Msc::get().filter(|m| m.has_protprobe())?;
        let mut p = ProbeParams::new(OP_COUNTERS);
        // SAFETY: a block live for the call.
        unsafe { msc.protprobe(&mut p) }.ok()?;
        // SAFETY: the address of a static in the unix library, which stays
        // loaded for the life of the process.
        (p.arg0 != 0).then(|| unsafe { &*(p.arg0 as *const Counters) })
    })
}

/// The process-wide counters, when the probe is on (`TARPON_PROTECT_PROBE=2`)
/// and the unix library has them.
#[cfg(windows)]
pub fn counters() -> Option<&'static Counters> {
    if v2() { shared_counters() } else { None }
}

/// Test op 7 / 8 of the unix call (`ms` as the argument): a mutex wait
/// inside a unix call (a helper holds a pthread mutex for `ms`), or a spin
/// in syscalls for `ms`.
#[cfg(windows)]
pub fn test_call(block: bool, ms: u64) -> bool {
    const OP_TEST_BLOCK: u32 = 7;
    const OP_TEST_SPIN: u32 = 8;
    with(
        if block { OP_TEST_BLOCK } else { OP_TEST_SPIN },
        |p| p.arg0 = ms,
        |_| (),
    )
    .is_some()
}

/// No counters off Windows.
#[cfg(not(windows))]
pub fn counters() -> Option<&'static Counters> {
    None
}

/// No counters off Windows.
#[cfg(not(windows))]
pub fn shared_counters() -> Option<&'static Counters> {
    None
}

/// Counts an activity while it lives.
pub struct Active(Option<&'static AtomicU32>);

impl Active {
    /// Counts one more of `counter` until dropped.
    pub fn begin(counter: &'static AtomicU32) -> Active {
        counter.fetch_add(1, Ordering::Relaxed);
        Active(Some(counter))
    }

    /// Counts nothing.
    pub const fn none() -> Active {
        Active(None)
    }
}

impl Drop for Active {
    fn drop(&mut self) {
        if let Some(c) = self.0 {
            c.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

fn on(pick: impl FnOnce(&'static Counters) -> &'static AtomicU32) -> Active {
    if !v2() {
        return Active(None);
    }
    counters().map_or(Active(None), |c| Active::begin(pick(c)))
}

/// Around one of our Mach VM calls (remap, protect, deallocate).
pub fn mach_call() -> Active {
    on(|c| &c.mach)
}

/// Around a ray-tracing unix call.
pub fn rt_call() -> Active {
    on(|c| &c.rt)
}

/// Around an xmem map or unmap call.
pub fn xmem_call() -> Active {
    on(|c| &c.xmem)
}

#[cfg(windows)]
thread_local! {
    static PARAMS: std::cell::RefCell<Box<ProbeParams>> = std::cell::RefCell::new(ProbeParams::new(0));
}

/// Runs `op` on this thread's request block and hands `f` the answer.
#[cfg(windows)]
fn with<T>(
    op: u32,
    set: impl FnOnce(&mut ProbeParams),
    f: impl FnOnce(&ProbeParams) -> T,
) -> Option<T> {
    let msc = crate::Msc::get().filter(|m| m.has_protprobe())?;
    PARAMS.with(|p| {
        let mut p = p.borrow_mut();
        p.op = op;
        p.n_samples = 0;
        p.n_holders = 0;
        set(&mut p);
        // SAFETY: the thread's own block, live for the call.
        unsafe { msc.protprobe(&mut p) }.ok()?;
        Some(f(&p))
    })
}

/// Registers the calling thread with the unix side; `sampled` asks the
/// watcher to sample it while a call runs long. Its slot.
#[cfg(windows)]
pub fn register(sampled: bool) -> Option<u32> {
    with(OP_REGISTER, |p| p.arg0 = u64::from(sampled), |p| p.slot)
}

/// Marks a call begun on `slot`; the thread's CPU time in ns.
#[cfg(windows)]
pub fn begin(slot: u32) -> Option<u64> {
    with(OP_BEGIN, |p| p.slot = slot, |p| p.cpu_ns)
}

/// What a call's end brings: the thread's CPU time, the watcher's samples
/// and the holder candidates it found.
#[derive(Clone)]
pub struct Ended {
    pub cpu_ns: u64,
    pub samples: Vec<SampleOut>,
    pub holders: Vec<(String, u32)>,
}

/// Marks the call on `slot` ended and takes its samples.
#[cfg(windows)]
pub fn end(slot: u32) -> Option<Ended> {
    with(
        OP_END,
        |p| p.slot = slot,
        |p| Ended {
            cpu_ns: p.cpu_ns,
            samples: p.samples[..(p.n_samples as usize).min(MAX_SAMPLES)].to_vec(),
            holders: p.holders[..(p.n_holders as usize).min(MAX_HOLDERS)]
                .iter()
                .map(|h| (h.text().to_string(), h.count))
                .collect(),
        },
    )
}

/// The calling thread's CPU time (user and system) in ns.
#[cfg(windows)]
pub fn cpu_now() -> Option<u64> {
    with(OP_CPU, |_| {}, |p| p.cpu_ns)
}

/// Sets the slow-call threshold (ns) and the watcher's poll interval (us);
/// zero leaves a value as it is (tests).
#[cfg(windows)]
pub fn configure(threshold_ns: u64, poll_us: u64) -> bool {
    with(
        OP_CONFIG,
        |p| {
            p.arg0 = threshold_ns;
            p.arg1 = poll_us;
        },
        |_| (),
    )
    .is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    static C: Counters = Counters::new();

    #[test]
    fn activities_count_while_they_live_and_across_threads() {
        let a = Active::begin(&C.mach);
        let (up_tx, up_rx) = std::sync::mpsc::channel();
        let (down_tx, down_rx) = std::sync::mpsc::channel::<()>();
        let down_rx = std::sync::Mutex::new(down_rx);
        std::thread::scope(|s| {
            for _ in 0..3 {
                let up = up_tx.clone();
                let down = &down_rx;
                s.spawn(move || {
                    let _m = Active::begin(&C.mach);
                    let _r = Active::begin(&C.rt);
                    let _x = Active::begin(&C.xmem);
                    up.send(()).unwrap();
                    let _ = down.lock().unwrap().recv();
                });
            }
            for _ in 0..3 {
                up_rx.recv().unwrap();
            }
            assert_eq!(C.sample(), [4, 3, 3]);
            drop(down_tx);
        });
        assert_eq!(C.sample(), [1, 0, 0]);
        drop(a);
        assert_eq!(C.sample(), [0, 0, 0]);
    }

    #[test]
    fn off_counts_nothing() {
        // Not `TARPON_PROTECT_PROBE=2` in a test process.
        assert!(!v2());
        let _m = mach_call();
        let _r = rt_call();
        let _x = xmem_call();
        assert!(counters().is_none());
        let _n = Active::none();
    }

    #[test]
    fn the_blocks_have_the_unix_sides_sizes() {
        assert_eq!(size_of::<SampleOut>(), 16 + 56 * 7);
        assert_eq!(size_of::<HolderOut>(), 8 + 112);
        assert_eq!(
            size_of::<ProbeParams>(),
            40 + 3 * size_of::<SampleOut>() + 8 * size_of::<HolderOut>() + 256
        );
        assert_eq!(size_of::<Counters>(), 16);
    }
}
