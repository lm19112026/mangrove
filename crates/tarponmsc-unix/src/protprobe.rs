//! The protect probe's unix half (`TARPON_PROTECT_PROBE=2`, unix call 19;
//! counting only, nothing here runs unless the PE side asks).
//!
//! Wine's `VirtualProtect` takes a process-wide mutex and calls `mprotect`
//! under it. When a guard call takes 10-150 ms, the probe has to tell a wait
//! for that mutex (held by another thread) from time inside the syscall
//! itself. A whole-process `sample` stalls the game, so this module samples
//! one thread, the ledger thread, and only while one call has run long:
//!
//! - the ledger thread registers itself ([`OP_REGISTER`]: its Mach thread
//!   port goes into a slot) and brackets every guard call with
//!   [`OP_BEGIN`] / [`OP_END`], which stamp the call's start (a slot's
//!   sequence number is odd while a call runs) and return the thread's CPU
//!   time, so the PE side can compare CPU time with wall time per call;
//! - a watcher thread polls the slots about every millisecond. A call that
//!   has run [`Config::threshold_ns`] (5 ms) or more is sampled up to
//!   [`MAX_SAMPLES`] times: `thread_info` for the run state, `thread_suspend`,
//!   `thread_get_state` (x86 state, which Rosetta translates), a bounded
//!   frame-pointer walk with validated reads (`mach_vm_read_overwrite`),
//!   `thread_resume`. Nothing is symbolized or allocated while the thread is
//!   suspended: `dladdr` and the heap take locks the suspended thread may
//!   hold. The call's [`OP_END`] hands the samples back;
//! - when a sample is a mutex wait, one survey of the other threads names
//!   the likely holder: every thread whose stack is in `ntdll.so` and whose
//!   leaf is not itself a wait, as `leaf<-first ntdll.so function`, counted.
//!
//! While no call is long the watcher only reads a few atomics a thousand
//! times a second. [`Counters`] are three process-wide counters the PE side
//! (the game, `d3d12.dll`, the HLE) raises around its own Mach VM, ray
//! tracing and xmem calls; they live here because every DLL of the process
//! shares this one library.

use std::ffi::{CStr, c_char, c_void};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// Bytes of one symbol in a sample (NUL-terminated, truncated).
pub const SYM_LEN: usize = 56;
/// The leaf and up to six callers.
pub const MAX_FRAMES: usize = 7;
/// The longest a survey of the other threads may take.
const SURVEY_BUDGET_NS: u64 = 4_000_000;
/// Samples kept per slow call.
pub const MAX_SAMPLES: usize = 3;
/// Holder entries kept per slow call.
pub const MAX_HOLDERS: usize = 8;
/// Registered threads at most.
pub const SLOTS: usize = 16;

/// In: `arg0` bit 0: sample this thread when its calls run long. Out: `slot`.
pub const OP_REGISTER: u32 = 0;
/// In: `slot`. Marks the call begun; out: `cpu_ns` (the thread's CPU time).
pub const OP_BEGIN: u32 = 1;
/// In: `slot`. Marks the call ended; out: `cpu_ns`, and the call's samples.
pub const OP_END: u32 = 2;
/// Out: `cpu_ns`, the calling thread's CPU time.
pub const OP_CPU: u32 = 3;
/// In: `arg0` the slow-call threshold in ns (0: unchanged), `arg1` the
/// poll interval in us (0: unchanged).
pub const OP_CONFIG: u32 = 4;
/// Out: `arg0`, the address of the process-wide [`Counters`].
pub const OP_COUNTERS: u32 = 5;
/// Out: `arg0` the watcher's samples taken, `arg1` its surveys made.
pub const OP_STATS: u32 = 6;
/// Test op: a helper thread holds a pthread mutex for `arg0` ms while the
/// caller blocks on it (a mutex wait inside a unix call).
pub const OP_TEST_BLOCK: u32 = 7;
/// Test op: the caller spins in `getppid` syscalls for `arg0` ms.
pub const OP_TEST_SPIN: u32 = 8;

/// What the PE sides count while their call runs. `repr(C)`: the PE side
/// reads the same bytes.
#[repr(C)]
pub struct Counters {
    /// Our Mach VM calls (remaps, protects, deallocates).
    pub mach: AtomicU32,
    /// Ray-tracing unix calls.
    pub rt: AtomicU32,
    /// The xmem map and unmap calls.
    pub xmem: AtomicU32,
    pub reserved: AtomicU32,
}

static COUNTERS: Counters = Counters {
    mach: AtomicU32::new(0),
    rt: AtomicU32::new(0),
    xmem: AtomicU32::new(0),
    reserved: AtomicU32::new(0),
};

/// One sample of a thread: its run state before the stop, how long the stop
/// took, and the frames as `symbol@image`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SampleOut {
    /// `thread_info`'s run state: 1 running, 2 stopped, 3 waiting,
    /// 4 uninterruptible, 5 halted; 0 unknown.
    pub state: u32,
    /// Frames filled (leaf first).
    pub n_frames: u32,
    /// How long `thread_suspend` took, in ns. A stop that takes long means
    /// the thread was on a CPU (running); the frames then show where it
    /// ended up, not where it was.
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
}

/// One holder candidate: `leaf<-ntdll function` and how many threads had it.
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
}

/// A request to unix call 19 (`tarpon_metal::protprobe::ProbeParams`, field
/// for field).
#[repr(C)]
pub struct ProbeParams {
    pub op: u32,
    pub slot: u32,
    pub arg0: u64,
    pub arg1: u64,
    pub cpu_ns: u64,
    /// Out of [`OP_END`]: the samples and holders filled.
    pub n_samples: u32,
    pub n_holders: u32,
    pub samples: [SampleOut; MAX_SAMPLES],
    pub holders: [HolderOut; MAX_HOLDERS],
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<SampleOut>() == 16 + SYM_LEN * MAX_FRAMES);
const _: () = assert!(size_of::<HolderOut>() == 8 + 2 * SYM_LEN);
const _: () = assert!(
    size_of::<ProbeParams>()
        == 40 + MAX_SAMPLES * size_of::<SampleOut>() + MAX_HOLDERS * size_of::<HolderOut>() + 256
);

/// The slow-call threshold and the poll interval.
struct Config {
    threshold_ns: AtomicU64,
    poll_us: AtomicU64,
}

static CONFIG: Config = Config {
    threshold_ns: AtomicU64::new(5_000_000),
    poll_us: AtomicU64::new(1_000),
};

/// A sample is taken when a call has run this many thresholds.
const SAMPLE_AT: [u64; MAX_SAMPLES] = [1, 3, 8];

struct SlotData {
    /// The call the samples belong to.
    seq: u64,
    n: usize,
    samples: [SampleOut; MAX_SAMPLES],
    holders: [HolderOut; MAX_HOLDERS],
    n_holders: usize,
}

struct Slot {
    used: AtomicBool,
    /// Whether the watcher samples this thread.
    sampled: AtomicBool,
    port: AtomicU32,
    /// Odd while a call runs.
    seq: AtomicU64,
    start_ns: AtomicU64,
    /// The watcher is sampling this slot's thread.
    busy: AtomicBool,
    data: Mutex<SlotData>,
}

impl Slot {
    const fn new() -> Slot {
        Slot {
            used: AtomicBool::new(false),
            sampled: AtomicBool::new(false),
            port: AtomicU32::new(0),
            seq: AtomicU64::new(0),
            start_ns: AtomicU64::new(0),
            busy: AtomicBool::new(false),
            data: Mutex::new(SlotData {
                seq: 0,
                n: 0,
                samples: [SampleOut::ZERO; MAX_SAMPLES],
                holders: [HolderOut::ZERO; MAX_HOLDERS],
                n_holders: 0,
            }),
        }
    }
}

#[allow(clippy::declare_interior_mutable_const)]
const SLOT: Slot = Slot::new();
static TABLE: [Slot; SLOTS] = [SLOT; SLOTS];
static NEXT_SLOT: AtomicU32 = AtomicU32::new(0);
static WATCHER_PORT: AtomicU32 = AtomicU32::new(0);
static WATCHER_STARTED: AtomicBool = AtomicBool::new(false);
static SAMPLES_TAKEN: AtomicU64 = AtomicU64::new(0);
static SURVEYS_MADE: AtomicU64 = AtomicU64::new(0);

// ---- Mach and libc -------------------------------------------------------

const KERN_SUCCESS: i32 = 0;
const X86_THREAD_STATE64: i32 = 4;
const X86_THREAD_STATE64_COUNT: u32 = 42;
const THREAD_BASIC_INFO: i32 = 3;
const CLOCK_UPTIME_RAW: u32 = 8;

unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_thread_self() -> u32;
    fn thread_suspend(thread: u32) -> i32;
    fn thread_resume(thread: u32) -> i32;
    fn thread_get_state(thread: u32, flavor: i32, state: *mut u32, count: *mut u32) -> i32;
    fn thread_info(thread: u32, flavor: i32, info: *mut c_void, count: *mut u32) -> i32;
    fn task_threads(task: u32, list: *mut *mut u32, count: *mut u32) -> i32;
    fn mach_port_deallocate(task: u32, name: u32) -> i32;
    fn vm_deallocate(task: u32, address: *mut c_void, size: u64) -> i32;
    fn mach_vm_read_overwrite(
        task: u32,
        address: u64,
        size: u64,
        data: u64,
        out_size: *mut u64,
    ) -> i32;
    fn clock_gettime_nsec_np(clock: u32) -> u64;
    fn usleep(us: u32) -> i32;
    fn dladdr(addr: *const c_void, info: *mut DlInfo) -> i32;
}

#[repr(C)]
struct DlInfo {
    fname: *const c_char,
    fbase: *mut c_void,
    sname: *const c_char,
    saddr: *mut c_void,
}

fn mono_ns() -> u64 {
    // SAFETY: a plain clock read.
    unsafe { clock_gettime_nsec_np(CLOCK_UPTIME_RAW) }
}

/// The CPU time (user and system) of the thread behind `port`, in ns, from
/// `thread_info`. (`clock_gettime(CLOCK_THREAD_CPUTIME_ID)` is not usable
/// here: under Rosetta its answer is in the Mac's 24 MHz clock ticks, 41.7
/// times too small.)
pub fn thread_cpu_ns(port: u32) -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct Basic {
        user: [i32; 2],
        system: [i32; 2],
        rest: [i32; 6],
    }
    let mut info = Basic::default();
    let mut n = (size_of::<Basic>() / 4) as u32;
    // SAFETY: the port and a buffer of `thread_basic_info`'s size.
    let kr = unsafe { thread_info(port, THREAD_BASIC_INFO, (&raw mut info).cast(), &raw mut n) };
    if kr != KERN_SUCCESS {
        return 0;
    }
    let micros = |t: [i32; 2]| i64::from(t[0]) * 1_000_000 + i64::from(t[1]);
    ((micros(info.user) + micros(info.system)).max(0) as u64) * 1_000
}

thread_local! {
    /// This thread's own port, taken once (one send right per thread).
    // SAFETY: a plain Mach call.
    static SELF_PORT: u32 = unsafe { mach_thread_self() };
}

// ---- Capturing a thread ----------------------------------------------------

/// What one stop of a thread gave: raw addresses only.
#[derive(Clone, Copy, Default)]
pub struct Raw {
    pub state: u32,
    pub suspend_ns: u64,
    pub n: usize,
    /// The instruction pointer, then the callers' return addresses.
    pub pcs: [u64; MAX_FRAMES],
    /// The word at the stack pointer: the return address when the leaf is a
    /// frameless syscall stub.
    pub at_sp: u64,
}

/// A user address worth reading.
fn plausible(addr: u64) -> bool {
    addr >= 0x1000 && addr < 0x0000_8000_0000_0000 && addr % 8 == 0
}

/// Reads `N` bytes of this task's memory at `addr` into `buf`, validated by
/// the kernel (an unmapped address answers an error, not a fault).
fn read_task<const N: usize>(addr: u64, buf: &mut [u64; N]) -> bool {
    let mut got = 0u64;
    // SAFETY: `buf` is live for the call and `N * 8` bytes long; the kernel
    // validates `addr`.
    let kr = unsafe {
        mach_vm_read_overwrite(
            mach_task_self_,
            addr,
            (N * 8) as u64,
            buf.as_mut_ptr() as u64,
            &raw mut got,
        )
    };
    kr == KERN_SUCCESS && got == (N * 8) as u64
}

/// The run state `thread_info` gives (read before the stop: a stopped
/// thread reports "stopped").
fn run_state(port: u32) -> u32 {
    #[repr(C)]
    #[derive(Default)]
    struct Basic {
        user: [i32; 2],
        system: [i32; 2],
        cpu_usage: i32,
        policy: i32,
        run_state: i32,
        flags: i32,
        suspend_count: i32,
        sleep_time: i32,
    }
    let mut info = Basic::default();
    let mut n = (size_of::<Basic>() / 4) as u32;
    // SAFETY: the port and a buffer of `thread_basic_info`'s size.
    let kr = unsafe { thread_info(port, THREAD_BASIC_INFO, (&raw mut info).cast(), &raw mut n) };
    if kr == KERN_SUCCESS {
        info.run_state.max(0) as u32
    } else {
        0
    }
}

/// Stops `port`'s thread, reads its registers and walks its frame-pointer
/// chain, and lets it run again. Only Mach calls and reads into the stack
/// happen while it is stopped.
pub fn capture(port: u32, with_state: bool) -> Option<Raw> {
    let mut raw = Raw::default();
    if with_state {
        raw.state = run_state(port);
    }
    let began = mono_ns();
    // SAFETY: a thread port of this task; balanced by the resume below.
    if unsafe { thread_suspend(port) } != KERN_SUCCESS {
        return None;
    }
    raw.suspend_ns = mono_ns().saturating_sub(began);
    let mut regs = [0u64; 21];
    let mut count = X86_THREAD_STATE64_COUNT;
    // SAFETY: room for the 42 words of the x86-64 state.
    let kr = unsafe {
        thread_get_state(
            port,
            X86_THREAD_STATE64,
            regs.as_mut_ptr().cast(),
            &raw mut count,
        )
    };
    let ok = kr == KERN_SUCCESS && count == X86_THREAD_STATE64_COUNT;
    if ok {
        // rax rbx rcx rdx rdi rsi rbp rsp r8-r15 rip rflags cs fs gs
        let (rbp, rsp, rip) = (regs[6], regs[7], regs[16]);
        raw.pcs[0] = rip;
        raw.n = 1;
        let mut word = [0u64; 1];
        if plausible(rsp) && read_task(rsp, &mut word) {
            raw.at_sp = word[0];
        }
        let mut fp = rbp;
        while raw.n < MAX_FRAMES && plausible(fp) {
            let mut pair = [0u64; 2];
            if !read_task(fp, &mut pair) {
                break;
            }
            let (next, ret) = (pair[0], pair[1]);
            if ret < 0x1000 {
                break;
            }
            raw.pcs[raw.n] = ret;
            raw.n += 1;
            // A frame pointer goes up and stays within a stack's reach.
            if next <= fp || next - fp > (64 << 20) {
                break;
            }
            fp = next;
        }
    }
    // SAFETY: the matching resume of the suspend above.
    unsafe { thread_resume(port) };
    ok.then_some(raw)
}

// ---- Symbols -----------------------------------------------------------------

/// `symbol@image` for the code address `pc` (a return address when `ret`:
/// looked up one byte earlier, inside the call).
pub fn symbolize(pc: u64, ret: bool, out: &mut [u8; SYM_LEN]) {
    let mut info = DlInfo {
        fname: std::ptr::null(),
        fbase: std::ptr::null_mut(),
        sname: std::ptr::null(),
        saddr: std::ptr::null_mut(),
    };
    let at = if ret { pc.wrapping_sub(1) } else { pc };
    // SAFETY: `info` outlives the call; any address is accepted.
    let found = unsafe { dladdr(at as *const c_void, &raw mut info) } != 0;
    // The symbol (cut to fit) and the image tag after it.
    let mut name = String::new();
    let mut tag = String::new();
    if found {
        let image = if info.fname.is_null() {
            ""
        } else {
            // SAFETY: dladdr's file name is NUL-terminated.
            unsafe { CStr::from_ptr(info.fname) }
                .to_str()
                .unwrap_or("")
                .rsplit('/')
                .next()
                .unwrap_or("")
        };
        let keep_image = !image.starts_with("libsystem_") && !image.is_empty();
        if info.sname.is_null() {
            name = format!("{image}+{:#x}", at.wrapping_sub(info.fbase as u64));
        } else {
            // SAFETY: dladdr's symbol name is NUL-terminated.
            name = unsafe { CStr::from_ptr(info.sname) }
                .to_str()
                .unwrap_or("?")
                .to_string();
            if keep_image {
                tag = format!("@{}", &image[..image.len().min(15)]);
            }
        }
    } else {
        name.push('?');
    }
    name.truncate(SYM_LEN - 1 - tag.len());
    let text = format!("{name}{tag}");
    out.fill(0);
    let n = text.len().min(SYM_LEN - 1);
    out[..n].copy_from_slice(&text.as_bytes()[..n]);
}

fn text_of(sym: &[u8; SYM_LEN]) -> &str {
    let end = sym.iter().position(|&b| b == 0).unwrap_or(SYM_LEN);
    std::str::from_utf8(&sym[..end]).unwrap_or("?")
}

/// A frameless leaf in a system stub keeps its caller's return address at
/// the stack pointer, where the frame-pointer walk cannot see it.
fn stub_leaf(sym: &str) -> bool {
    !sym.contains('@')
}

/// Turns a stop's addresses into frames.
pub fn frames_of(raw: &Raw) -> SampleOut {
    let mut out = SampleOut::ZERO;
    out.state = raw.state;
    out.suspend_ns = raw.suspend_ns;
    let mut n = 0;
    symbolize(raw.pcs[0], false, &mut out.frames[0]);
    n += 1;
    if stub_leaf(text_of(&out.frames[0])) && raw.at_sp != 0 && n < MAX_FRAMES {
        let mut cand = [0u8; SYM_LEN];
        symbolize(raw.at_sp, true, &mut cand);
        // Only a code address that belongs to an image counts.
        if text_of(&cand) != "?" {
            out.frames[n] = cand;
            n += 1;
        }
    }
    for &pc in &raw.pcs[1..raw.n] {
        if n == MAX_FRAMES {
            break;
        }
        symbolize(pc, true, &mut out.frames[n]);
        n += 1;
    }
    out.n_frames = n as u32;
    out
}

/// Whether a symbol is a wait for a lock.
pub fn is_mutex_wait(sym: &str) -> bool {
    [
        "psynch_mutexwait",
        "pthread_mutex_lock",
        "lock_wait",
        "ulock_wait",
    ]
    .iter()
    .any(|p| sym.contains(p))
}

/// Whether a sample is a mutex wait: the leaf or one of the next two frames.
pub fn sample_is_mutex_wait(s: &SampleOut) -> bool {
    (0..(s.n_frames as usize).min(3)).any(|i| is_mutex_wait(text_of(&s.frames[i])))
}

/// Whether a symbol is one of `ntdll.so`'s `virtual.c` functions (Wine's
/// virtual memory manager, whose process-wide `virtual_mutex` every
/// `VirtualProtect` takes): the `Nt*` entry points on virtual memory and
/// views, the `virtual_*` helpers and the view and page helpers.
pub fn is_virtual_c(sym: &str) -> bool {
    // A frame reads `symbol@image`; a split-out cold part ends in `.cold.N`.
    let name = sym.split('@').next().unwrap_or(sym);
    let name = name.split(".cold").next().unwrap_or(name);
    const EXACT: [&str; 22] = [
        "allocate_virtual_memory",
        "decommit_pages",
        "free_pages",
        "free_pages_preserve_placeholder",
        "map_view",
        "unmap_view_of_section",
        "create_view",
        "delete_view",
        "register_view",
        "unregister_view",
        "remove_pages_from_view",
        "map_file_into_view",
        "mprotect_range",
        "set_vprot",
        "get_vprot_flags",
        "get_committed_size",
        "find_reserved_free_area",
        "reserve_area",
        "mmap_add_reserved_area",
        "anon_mmap_alloc",
        "anon_mmap_fixed",
        "anon_mmap_tryfixed",
    ];
    name.starts_with("virtual_")
        || EXACT.contains(&name)
        || (name.starts_with("Nt")
            && ["VirtualMemory", "ViewOfSection", "UserPhysicalPages"]
                .iter()
                .any(|k| name.contains(k)))
}

// ---- The survey of the other threads -----------------------------------------

/// Names the likely holders of a mutex the target waits for: the other
/// threads that are inside a `virtual.c` function. Each thread is stopped
/// for a few microseconds, and nothing is symbolized until all are running
/// again.
fn survey(target: u32, out: &mut SlotData) {
    const MAX: usize = 192;
    let mut ports: *mut u32 = std::ptr::null_mut();
    let mut n_ports = 0u32;
    // SAFETY: this task's thread list, freed below.
    if unsafe { task_threads(mach_task_self_, &raw mut ports, &raw mut n_ports) } != KERN_SUCCESS {
        return;
    }
    // SAFETY: the list `task_threads` filled.
    let list: &[u32] = unsafe { std::slice::from_raw_parts(ports, n_ports as usize) };
    let me = WATCHER_PORT.load(Ordering::Relaxed);
    let mut raws = [Raw::default(); MAX];
    let mut n = 0;
    // A thread that is on a CPU in the kernel keeps its stop waiting until
    // it returns; the survey gives up on the rest after this long.
    let until = mono_ns() + SURVEY_BUDGET_NS;
    for &port in list.iter().take(MAX) {
        if port == target || port == me {
            continue;
        }
        if mono_ns() > until {
            break;
        }
        if let Some(raw) = capture(port, false) {
            raws[n] = raw;
            n += 1;
        }
    }
    for &port in list {
        // SAFETY: a send right `task_threads` gave us.
        unsafe { mach_port_deallocate(mach_task_self_, port) };
    }
    // SAFETY: the array `task_threads` allocated.
    unsafe {
        vm_deallocate(mach_task_self_, ports.cast(), u64::from(n_ports) * 4);
    }
    SURVEYS_MADE.fetch_add(1, Ordering::Relaxed);
    out.n_holders = 0;
    for raw in &raws[..n] {
        let sample = frames_of(raw);
        let leaf = text_of(&sample.frames[0])
            .split('@')
            .next()
            .unwrap_or("?")
            .to_string();
        // Another thread inside a `virtual.c` function either holds the
        // mutex (its leaf then is the syscall or the server call it makes
        // under it) or waits for it (its leaf is a mutex wait).
        let in_virtual = (0..sample.n_frames as usize)
            .map(|i| text_of(&sample.frames[i]))
            .find(|s| is_virtual_c(s));
        let Some(first) = in_virtual else {
            continue;
        };
        let name = format!("{}<-{}", leaf, first.split('@').next().unwrap_or(first));
        let kept = &mut out.holders[..out.n_holders];
        if let Some(h) = kept
            .iter_mut()
            .find(|h| cstr_of(&h.name) == name.as_bytes())
        {
            h.count += 1;
        } else if out.n_holders < MAX_HOLDERS {
            let h = &mut out.holders[out.n_holders];
            h.count = 1;
            h.name.fill(0);
            let len = name.len().min(h.name.len() - 1);
            h.name[..len].copy_from_slice(&name.as_bytes()[..len]);
            out.n_holders += 1;
        }
    }
}

fn cstr_of(bytes: &[u8]) -> &[u8] {
    &bytes[..bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len())]
}

// ---- The watcher -------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct Seen {
    seq: u64,
    taken: usize,
    surveyed: bool,
}

fn watcher() {
    // SAFETY: this thread's own port, kept for the survey's exclusion.
    WATCHER_PORT.store(unsafe { mach_thread_self() }, Ordering::Relaxed);
    let mut seen = [Seen::default(); SLOTS];
    loop {
        // SAFETY: a sleep.
        unsafe { usleep(CONFIG.poll_us.load(Ordering::Relaxed).clamp(100, 100_000) as u32) };
        let threshold = CONFIG.threshold_ns.load(Ordering::Relaxed);
        for (i, slot) in TABLE.iter().enumerate() {
            if !slot.used.load(Ordering::Acquire) || !slot.sampled.load(Ordering::Acquire) {
                continue;
            }
            let seq = slot.seq.load(Ordering::SeqCst);
            if seq & 1 == 0 {
                continue;
            }
            if seen[i].seq != seq {
                seen[i] = Seen {
                    seq,
                    ..Seen::default()
                };
            }
            if seen[i].taken >= MAX_SAMPLES {
                continue;
            }
            let elapsed = mono_ns().saturating_sub(slot.start_ns.load(Ordering::Acquire));
            if elapsed < threshold.saturating_mul(SAMPLE_AT[seen[i].taken]) {
                continue;
            }
            seen[i].taken += 1;
            sample_slot(slot, seq, &mut seen[i]);
        }
    }
}

fn sample_slot(slot: &Slot, seq: u64, seen: &mut Seen) {
    slot.busy.store(true, Ordering::SeqCst);
    // The call may have ended since the poll; then there is nothing to sample.
    if slot.seq.load(Ordering::SeqCst) != seq {
        slot.busy.store(false, Ordering::SeqCst);
        return;
    }
    let raw = capture(slot.port.load(Ordering::Relaxed), true);
    // The thread runs again from here on.
    let sample = raw.map(|r| (r, frames_of(&r)));
    if let Some((_, s)) = &sample {
        SAMPLES_TAKEN.fetch_add(1, Ordering::Relaxed);
        let mut data = slot.data.lock().unwrap_or_else(|e| e.into_inner());
        if data.seq != seq {
            data.seq = seq;
            data.n = 0;
            data.n_holders = 0;
        }
        if slot.seq.load(Ordering::SeqCst) == seq && data.n < MAX_SAMPLES {
            let k = data.n;
            data.samples[k] = *s;
            data.n += 1;
        }
        let want_survey = !seen.surveyed && sample_is_mutex_wait(s);
        drop(data);
        if want_survey {
            seen.surveyed = true;
            let mut found = SlotData {
                seq,
                n: 0,
                samples: [SampleOut::ZERO; MAX_SAMPLES],
                holders: [HolderOut::ZERO; MAX_HOLDERS],
                n_holders: 0,
            };
            survey(slot.port.load(Ordering::Relaxed), &mut found);
            let mut data = slot.data.lock().unwrap_or_else(|e| e.into_inner());
            if data.seq == seq {
                data.holders = found.holders;
                data.n_holders = found.n_holders;
            }
        }
    }
    slot.busy.store(false, Ordering::SeqCst);
}

fn start_watcher() {
    if !WATCHER_STARTED.swap(true, Ordering::SeqCst)
        && std::thread::Builder::new()
            .name("tarpon-protwatch".into())
            .spawn(watcher)
            .is_err()
    {
        WATCHER_STARTED.store(false, Ordering::SeqCst);
    }
}

// ---- The call ------------------------------------------------------------------

fn slot_of(p: &ProbeParams) -> Result<&'static Slot, String> {
    TABLE
        .get(p.slot as usize)
        .filter(|s| s.used.load(Ordering::Acquire))
        .ok_or_else(|| format!("no probe slot {}", p.slot))
}

/// Runs one request.
///
/// # Safety
/// `p` is live for the call; for `OP_REGISTER` the calling thread keeps
/// calling `OP_BEGIN` / `OP_END` with the slot it gets.
pub unsafe fn run(p: &mut ProbeParams) -> Result<(), String> {
    match p.op {
        OP_REGISTER => {
            let k = NEXT_SLOT.fetch_add(1, Ordering::SeqCst) as usize;
            let Some(slot) = TABLE.get(k) else {
                return Err("all probe slots are taken".into());
            };
            // SAFETY: the calling thread's own port (a new send right).
            slot.port
                .store(unsafe { mach_thread_self() }, Ordering::Relaxed);
            slot.sampled.store(p.arg0 & 1 != 0, Ordering::Release);
            slot.used.store(true, Ordering::Release);
            p.slot = k as u32;
            p.n_samples = 0;
            if p.arg0 & 1 != 0 {
                start_watcher();
            }
            Ok(())
        }
        OP_BEGIN => {
            let slot = slot_of(p)?;
            slot.start_ns.store(mono_ns(), Ordering::Release);
            let seq = slot.seq.load(Ordering::Relaxed);
            slot.seq.store(seq | 1, Ordering::SeqCst);
            p.cpu_ns = thread_cpu_ns(slot.port.load(Ordering::Relaxed));
            Ok(())
        }
        OP_END => {
            let slot = slot_of(p)?;
            p.cpu_ns = thread_cpu_ns(slot.port.load(Ordering::Relaxed));
            let seq = slot.seq.load(Ordering::Relaxed);
            slot.seq.store((seq | 1) + 1, Ordering::SeqCst);
            // A sample under way finishes in microseconds; wait for it, but
            // not for long.
            let until = mono_ns() + 2_000_000;
            while slot.busy.load(Ordering::SeqCst) && mono_ns() < until {
                std::hint::spin_loop();
            }
            let mut data = slot.data.lock().unwrap_or_else(|e| e.into_inner());
            p.n_samples = 0;
            p.n_holders = 0;
            if data.seq == (seq | 1) {
                p.n_samples = data.n as u32;
                p.n_holders = data.n_holders as u32;
                p.samples[..data.n].copy_from_slice(&data.samples[..data.n]);
                p.holders[..data.n_holders].copy_from_slice(&data.holders[..data.n_holders]);
                data.seq = 0;
                data.n = 0;
                data.n_holders = 0;
            }
            Ok(())
        }
        OP_CPU => {
            p.cpu_ns = thread_cpu_ns(SELF_PORT.with(|p| *p));
            Ok(())
        }
        OP_CONFIG => {
            if p.arg0 != 0 {
                CONFIG.threshold_ns.store(p.arg0, Ordering::Relaxed);
            }
            if p.arg1 != 0 {
                CONFIG.poll_us.store(p.arg1, Ordering::Relaxed);
            }
            Ok(())
        }
        OP_COUNTERS => {
            p.arg0 = (&raw const COUNTERS) as u64;
            Ok(())
        }
        OP_STATS => {
            p.arg0 = SAMPLES_TAKEN.load(Ordering::Relaxed);
            p.arg1 = SURVEYS_MADE.load(Ordering::Relaxed);
            Ok(())
        }
        OP_TEST_BLOCK => {
            test_block(p.arg0);
            Ok(())
        }
        OP_TEST_SPIN => {
            test_spin(p.arg0);
            Ok(())
        }
        other => Err(format!("unknown probe op {other}")),
    }
}

/// A pthread mutex (64 bytes on macOS), made once.
fn test_mutex() -> usize {
    unsafe extern "C" {
        fn pthread_mutex_init(m: *mut c_void, attr: *const c_void) -> i32;
    }
    static M: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *M.get_or_init(|| {
        let m = Box::into_raw(Box::new([0u64; 8])).cast::<c_void>();
        // SAFETY: a fresh, leaked block of a pthread mutex's size.
        unsafe { pthread_mutex_init(m, std::ptr::null()) };
        m as usize
    })
}

/// [`OP_TEST_BLOCK`]: a helper thread locks the test mutex and keeps it for
/// `ms`; the caller waits until it holds it, then blocks on it.
fn test_block(ms: u64) {
    unsafe extern "C" {
        fn pthread_mutex_lock(m: *mut c_void) -> i32;
        fn pthread_mutex_unlock(m: *mut c_void) -> i32;
    }
    static HOLDING: AtomicBool = AtomicBool::new(false);
    let m = test_mutex();
    HOLDING.store(false, Ordering::SeqCst);
    let helper = std::thread::spawn(move || {
        // SAFETY: the leaked test mutex.
        unsafe { pthread_mutex_lock(m as *mut c_void) };
        HOLDING.store(true, Ordering::SeqCst);
        std::thread::sleep(std::time::Duration::from_millis(ms));
        // SAFETY: locked above, by this thread.
        unsafe { pthread_mutex_unlock(m as *mut c_void) };
    });
    while !HOLDING.load(Ordering::SeqCst) {
        std::hint::spin_loop();
    }
    // SAFETY: the leaked test mutex; blocks until the helper lets go.
    unsafe {
        pthread_mutex_lock(m as *mut c_void);
        pthread_mutex_unlock(m as *mut c_void);
    }
    let _ = helper.join();
}

/// [`OP_TEST_SPIN`].
fn test_spin(ms: u64) {
    unsafe extern "C" {
        fn getppid() -> i32;
    }
    let until = mono_ns() + ms * 1_000_000;
    while mono_ns() < until {
        // SAFETY: a plain syscall.
        unsafe { getppid() };
    }
}

/// The process-wide counters (tests).
pub fn counters() -> &'static Counters {
    &COUNTERS
}
