//! What the Mac's kernel knows about our threads, asked from inside the
//! process (`MANGROVE_CORES`): the core layout
//! (`hw.perflevel*`) and each thread's processor time by the kind of core
//! it ran on.
//!
//! Under Wine on a Mac this process is a macOS process whose x86-64 code
//! Rosetta 2 translates, PE code included, and Rosetta passes a `syscall`
//! instruction on to the kernel as it does for any Intel Mac binary. So the
//! calls below are plain BSD system calls made from here: no unix library
//! (winemetal's and mangrovemsc's are part of the Wine install), no root.
//! They are made only when ntdll's `wine_get_host_version` names Darwin
//! ([`available`]); anywhere else every function here says `None`.
//!
//! - `sysctlbyname` (274): `hw.nperflevels`, `hw.perflevel<n>.physicalcpu`
//!   and `.name`. On an M5 Max level 0 is "Super" (6 cores) and level 1
//!   "Performance" (12); on the chips before, "Performance" and
//!   "Efficiency".
//! - `proc_info` (336) with `PROC_PIDTHREADCOUNTS` (34, macOS 13 and
//!   later; xnu's `bsd/sys/proc_info.h`): a thread's instructions, cycles
//!   and user and system time for each perf level. With
//!   `PROC_PIDLISTTHREADIDS` (28) and `PROC_PIDTHREADID64INFO` (15): every
//!   thread of the process with its name and Mach priority.
//!
//! `the_kernel_is_asked_only_on_a_mac` makes every call under Wine on a
//! Mac; `mangrove_gpu::alias` makes its Mach traps the same way.
#![allow(dead_code)]

/// Perf levels kept (the kernel's structure has room for four).
pub const LEVELS: usize = 2;

/// One perf level's cores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Level {
    /// `hw.perflevel<n>.name`: "Super", "Performance", "Efficiency".
    pub name: String,
    /// `hw.perflevel<n>.physicalcpu`.
    pub cores: u32,
}

/// The Mac's cores by perf level, the fastest first.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct Layout {
    pub levels: Vec<Level>,
}

impl Layout {
    /// Cores of the fastest level: the ones a frame's chain should run on.
    pub fn top(&self) -> u32 {
        self.levels.first().map_or(0, |l| l.cores)
    }

    /// Cores of the levels below the fastest that are not efficiency cores.
    pub fn second(&self) -> u32 {
        self.levels
            .iter()
            .skip(1)
            .filter(|l| !l.name.eq_ignore_ascii_case("efficiency"))
            .map(|l| l.cores)
            .sum()
    }

    /// Efficiency cores.
    pub fn efficiency(&self) -> u32 {
        self.levels
            .iter()
            .skip(1)
            .filter(|l| l.name.eq_ignore_ascii_case("efficiency"))
            .map(|l| l.cores)
            .sum()
    }

    /// The name of level `i`, for a report.
    pub fn name(&self, i: usize) -> &str {
        self.levels.get(i).map_or("level", |l| l.name.as_str())
    }

    /// "6 Super + 12 Performance".
    pub fn text(&self) -> String {
        let each: Vec<String> = self
            .levels
            .iter()
            .map(|l| format!("{} {}", l.cores, l.name))
            .collect();
        each.join(" + ")
    }

    /// From `MANGROVE_HW_CORES_SUPER`, `_PERFORMANCE` and `_EFFICIENCY`, for
    /// a host where the kernel cannot be asked.
    pub fn from_vars(get: impl Fn(&str) -> Option<String>) -> Option<Self> {
        let n = |name: &str| {
            get(name)
                .and_then(|v| v.trim().parse::<u32>().ok())
                .unwrap_or(0)
        };
        let mut levels = Vec::new();
        for (name, var) in [
            ("Super", "MANGROVE_HW_CORES_SUPER"),
            ("Performance", "MANGROVE_HW_CORES_PERFORMANCE"),
            ("Efficiency", "MANGROVE_HW_CORES_EFFICIENCY"),
        ] {
            let cores = n(var);
            if cores > 0 {
                levels.push(Level {
                    name: name.into(),
                    cores,
                });
            }
        }
        (!levels.is_empty()).then_some(Self { levels })
    }
}

/// A thread's counters on one perf level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct LevelCounts {
    pub instructions: u64,
    pub cycles: u64,
    /// User and system time, in the kernel's ticks ([`TICK_NS`]).
    pub user: u64,
    pub system: u64,
    pub energy_nj: u64,
}

impl LevelCounts {
    /// Processor time, ns.
    pub fn ns(&self) -> f64 {
        (self.user + self.system) as f64 * TICK_NS
    }
}

/// The kernel's tick on Apple Silicon, ns (125/3; Rosetta shows this
/// process a timebase of 1/1, the counters stay in real ticks).
pub const TICK_NS: f64 = 125.0 / 3.0;

/// A thread as the kernel lists it.
#[derive(Clone, Debug, Default)]
pub struct Thread {
    /// The kernel's 64-bit thread id.
    pub id: u64,
    /// Its pthread name (Wine sets it from the Windows thread description).
    pub name: String,
    /// Its Mach base priority (31 a normal thread at nice 0).
    pub priority: i32,
    pub counts: [LevelCounts; LEVELS],
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod sys {
    use super::{LEVELS, Layout, Level, LevelCounts, Thread};
    use std::sync::OnceLock;

    const SYS_GETPID: u64 = 20;
    const SYS_SYSCTLBYNAME: u64 = 274;
    const SYS_PROC_INFO: u64 = 336;
    const SYS_THREAD_SELFID: u64 = 372;
    const PROC_INFO_CALL_PIDINFO: u64 = 2;
    const PROC_PIDTHREADID64INFO: u64 = 15;
    const PROC_PIDLISTTHREADIDS: u64 = 28;
    const PROC_PIDTHREADCOUNTS: u64 = 34;

    /// A BSD system call (class 2): the result, or the kernel's errno.
    ///
    /// # Safety
    /// As the call itself: the arguments must be what it expects, and the
    /// process must run on Darwin ([`available`]).
    unsafe fn call(
        number: u64,
        a: u64,
        b: u64,
        c: u64,
        d: u64,
        e: u64,
        f: u64,
    ) -> Result<u64, u64> {
        let mut rax = 0x200_0000 | number;
        let failed: u8;
        // SAFETY: the caller's. The kernel reads rdi, rsi, rdx, r10, r8 and
        // r9, answers in rax and the carry flag, and clobbers rcx and r11.
        unsafe {
            core::arch::asm!(
                "syscall",
                "setc {failed}",
                failed = out(reg_byte) failed,
                inout("rax") rax,
                inout("rdi") a => _,
                inout("rsi") b => _,
                inout("rdx") c => _,
                inout("r10") d => _,
                inout("r8") e => _,
                inout("r9") f => _,
                out("rcx") _,
                out("r11") _,
                options(nostack),
            );
        }
        if failed != 0 { Err(rax) } else { Ok(rax) }
    }

    /// Whether the host is a Mac (Wine's `wine_get_host_version` names
    /// Darwin): the only place the calls are made.
    pub fn available() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            use std::ffi::{CStr, c_char};
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            type HostVersion = unsafe extern "C" fn(*mut *const c_char, *mut *const c_char);
            // SAFETY: ntdll is always loaded; both names end with a NUL.
            unsafe {
                let Some(f) = GetProcAddress(
                    GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
                    c"wine_get_host_version".as_ptr().cast(),
                ) else {
                    return false;
                };
                let f: HostVersion = std::mem::transmute(f);
                let (mut sysname, mut release) = (std::ptr::null(), std::ptr::null());
                f(&mut sysname, &mut release);
                !sysname.is_null() && CStr::from_ptr(sysname) == c"Darwin"
            }
        })
    }

    fn pid() -> u64 {
        static PID: OnceLock<u64> = OnceLock::new();
        // SAFETY: getpid takes nothing.
        *PID.get_or_init(|| unsafe { call(SYS_GETPID, 0, 0, 0, 0, 0, 0) }.unwrap_or(0))
    }

    /// `sysctlbyname(name)` into `out`: the bytes written.
    fn sysctl(name: &str, out: &mut [u8]) -> Option<usize> {
        let mut len = out.len();
        // SAFETY: the name's and the buffer's lengths are passed with them.
        unsafe {
            call(
                SYS_SYSCTLBYNAME,
                name.as_ptr() as u64,
                name.len() as u64,
                out.as_mut_ptr() as u64,
                &raw mut len as u64,
                0,
                0,
            )
        }
        .ok()?;
        Some(len.min(out.len()))
    }

    fn sysctl_u32(name: &str) -> Option<u32> {
        let mut b = [0u8; 8];
        match sysctl(name, &mut b)? {
            4 => Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            8 => u32::try_from(u64::from_le_bytes(b)).ok(),
            _ => None,
        }
    }

    fn sysctl_text(name: &str) -> Option<String> {
        let mut b = [0u8; 64];
        let n = sysctl(name, &mut b)?;
        let end = b[..n].iter().position(|&c| c == 0).unwrap_or(n);
        Some(String::from_utf8_lossy(&b[..end]).into_owned())
    }

    pub fn layout() -> Option<Layout> {
        if !available() {
            return None;
        }
        let n = sysctl_u32("hw.nperflevels")?;
        let mut levels = Vec::new();
        for i in 0..n.min(4) {
            let cores = sysctl_u32(&format!("hw.perflevel{i}.physicalcpu"))?;
            let name = sysctl_text(&format!("hw.perflevel{i}.name"))
                .unwrap_or_else(|| format!("level {i}"));
            levels.push(Level { name, cores });
        }
        (!levels.is_empty()).then_some(Layout { levels })
    }

    fn pidinfo<T>(flavor: u64, arg: u64, out: *mut T, bytes: usize) -> Option<usize> {
        // SAFETY: `out` has room for `bytes`, which the kernel is told.
        let n = unsafe {
            call(
                SYS_PROC_INFO,
                PROC_INFO_CALL_PIDINFO,
                pid(),
                flavor,
                arg,
                out as u64,
                bytes as u64,
            )
        }
        .ok()?;
        (n > 0).then_some(n as usize)
    }

    pub fn thread_id() -> Option<u64> {
        if !available() {
            return None;
        }
        // SAFETY: thread_selfid takes nothing.
        unsafe { call(SYS_THREAD_SELFID, 0, 0, 0, 0, 0, 0) }.ok()
    }

    /// xnu's `struct proc_threadcounts` with room for four levels.
    #[repr(C)]
    #[derive(Default)]
    struct Counts {
        len: u16,
        reserved0: u16,
        reserved1: u32,
        levels: [LevelCounts; 4],
    }

    pub fn thread_counts(id: u64) -> Option<[LevelCounts; LEVELS]> {
        if !available() {
            return None;
        }
        let mut c = Counts::default();
        pidinfo(PROC_PIDTHREADCOUNTS, id, &raw mut c, size_of::<Counts>())?;
        Some([c.levels[0], c.levels[1]])
    }

    /// `struct proc_threadinfo`.
    #[repr(C)]
    struct Info {
        user: u64,
        system: u64,
        cpu_usage: i32,
        policy: i32,
        run_state: i32,
        flags: i32,
        sleep_time: i32,
        curpri: i32,
        priority: i32,
        maxpriority: i32,
        name: [u8; 64],
    }

    pub fn threads() -> Option<Vec<Thread>> {
        if !available() {
            return None;
        }
        let mut ids = vec![0u64; 1024];
        let n = pidinfo(PROC_PIDLISTTHREADIDS, 0, ids.as_mut_ptr(), ids.len() * 8)? / 8;
        let mut out = Vec::with_capacity(n);
        for &id in &ids[..n.min(ids.len())] {
            // A thread may have ended since the list was made.
            let Some(counts) = thread_counts(id) else {
                continue;
            };
            // SAFETY: plain integers and bytes, any bit pattern is one.
            let mut info: Info = unsafe { std::mem::zeroed() };
            if pidinfo(PROC_PIDTHREADID64INFO, id, &raw mut info, size_of::<Info>()).is_none() {
                continue;
            }
            let end = info
                .name
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(info.name.len());
            out.push(Thread {
                id,
                name: String::from_utf8_lossy(&info.name[..end]).into_owned(),
                priority: info.priority,
                counts,
            });
        }
        Some(out)
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
mod sys {
    use super::{LEVELS, Layout, LevelCounts, Thread};
    pub fn available() -> bool {
        false
    }
    pub fn layout() -> Option<Layout> {
        None
    }
    pub fn thread_id() -> Option<u64> {
        None
    }
    pub fn thread_counts(_: u64) -> Option<[LevelCounts; LEVELS]> {
        None
    }
    pub fn threads() -> Option<Vec<Thread>> {
        None
    }
}

/// Whether the kernel can be asked: under Wine on a Mac.
pub fn available() -> bool {
    sys::available()
}

/// The Mac's cores by perf level: asked of the kernel, else from
/// `MANGROVE_HW_CORES_*`, else unknown.
pub fn layout() -> Option<&'static Layout> {
    static L: std::sync::OnceLock<Option<Layout>> = std::sync::OnceLock::new();
    L.get_or_init(|| sys::layout().or_else(|| Layout::from_vars(|name| std::env::var(name).ok())))
        .as_ref()
}

/// The calling thread's kernel id.
pub fn thread_id() -> Option<u64> {
    sys::thread_id()
}

/// A thread's counters by perf level.
pub fn thread_counts(id: u64) -> Option<[LevelCounts; LEVELS]> {
    sys::thread_counts(id)
}

/// Every thread of the process with its name, priority and counters.
pub fn threads() -> Option<Vec<Thread>> {
    sys::threads()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_layout_reads_from_the_launchers_variables() {
        let vars = |name: &str| match name {
            "MANGROVE_HW_CORES_SUPER" => Some("6".to_owned()),
            "MANGROVE_HW_CORES_PERFORMANCE" => Some("12".to_owned()),
            "MANGROVE_HW_CORES_EFFICIENCY" => Some("0".to_owned()),
            _ => None,
        };
        let l = Layout::from_vars(vars).unwrap();
        assert_eq!((l.top(), l.second(), l.efficiency()), (6, 12, 0));
        assert_eq!(l.text(), "6 Super + 12 Performance");
        let m4 = Layout::from_vars(|name| match name {
            "MANGROVE_HW_CORES_PERFORMANCE" => Some("10".to_owned()),
            "MANGROVE_HW_CORES_EFFICIENCY" => Some("4".to_owned()),
            _ => None,
        })
        .unwrap();
        assert_eq!((m4.top(), m4.second(), m4.efficiency()), (10, 0, 4));
        assert_eq!(Layout::from_vars(|_| None), None);
    }

    /// Under Wine on a Mac the kernel answers; anywhere else nothing is
    /// asked.
    #[test]
    fn the_kernel_is_asked_only_on_a_mac() {
        if !available() {
            assert!(thread_id().is_none() && threads().is_none());
            return;
        }
        let l = layout().expect("a layout");
        assert!(l.top() > 0, "{l:?}");
        let id = thread_id().expect("an id");
        let before = thread_counts(id).expect("counts");
        let mut x = 0u64;
        for i in 0..20_000_000u64 {
            x = std::hint::black_box(x.wrapping_add(i));
        }
        let after = thread_counts(id).expect("counts");
        let ns: f64 = (0..LEVELS).map(|i| after[i].ns() - before[i].ns()).sum();
        assert!(ns > 1e5, "{ns} ns for the loop; {before:?} {after:?}");
        let all = threads().expect("threads");
        assert!(
            all.iter().any(|t| t.id == id),
            "{id:#x} not among {}",
            all.len()
        );
    }
}
