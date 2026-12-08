//! D5 step 1 inside the process: which thread spends how much CPU a frame,
//! by name (`MANGROVE_THREAD_CENSUS=1`), and names for the title's threads
//! that have none (`MANGROVE_THREAD_NAMES=1`). Both off by default.
//!
//! The plan's step 1 asks for the CPU per thread of a normal bench run, by
//! thread name, in ms per frame. `ps -M` shows the title's threads unnamed
//! (they never call `SetThreadDescription`, so Wine has no name to give the
//! Mach thread), which makes the 33 title threads one blur. Two parts:
//!
//! - **Names.** A title thread that enters one of our vtable calls for the
//!   first time ([`seen`], called where `title_priority::seen` is) and has no
//!   description is given `title-<start address>`: the address its entry
//!   point (the thread's Win32 start address) names the role, the same
//!   address in every run of the build, which is the name `ps -M` and
//!   Instruments then show. Only the threads that call into our code are
//!   named (the recording threads, the presenting thread: the busy ones).
//!   A description the title set is left as it is.
//! - **Census.** At every frame report, one line with the CPU each thread
//!   used since the last report in ms per frame: the title's threads, ours
//!   and the total, the busiest title thread, and the top threads by name.
//!   The step's decision ("one title thread near 27 ms must be on a
//!   performance core, the total is the wall") reads off it. The CPU times
//!   would be `GetThreadTimes`, but this Wine answers with zeroes for every
//!   real thread handle (its `get_thread_times` has no macOS branch), so
//!   they come from mangrovemsc's Mach thread times instead
//!   ([`os::fill_cpu_from_msc`]: joined by name, a Win32 description being
//!   its pthread name), and `ps -M` stays the cross-check.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::time::Instant;

/// Whether `MANGROVE_THREAD_CENSUS=1`: the per-thread CPU line.
pub(crate) fn census_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_THREAD_CENSUS"))
}

/// Whether `MANGROVE_THREAD_NAMES=1`: title threads without a name get one.
pub(crate) fn names_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("MANGROVE_THREAD_NAMES"))
}

/// How many threads the line lists by name.
const TOP: usize = 12;

/// One thread at one moment: its id, its description (empty: none), its
/// start address and the CPU time it has used, user and kernel, in
/// nanoseconds.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Sample {
    pub(crate) tid: u32,
    pub(crate) name: String,
    pub(crate) start: u64,
    pub(crate) cpu_ns: u64,
}

/// The name a title thread without one is given: its start address.
pub(crate) fn role_name(start: u64) -> String {
    format!("title-{start:x}")
}

/// Whether a thread is ours (named by us) and not the title's.
pub(crate) fn is_ours(name: &str) -> bool {
    crate::title_split::ours(Some(name)) || name.starts_with("texture worker")
}

/// How a thread is shown: its name, else its role name.
fn shown(s: &Sample) -> String {
    if s.name.is_empty() {
        role_name(s.start)
    } else {
        s.name.clone()
    }
}

/// The CPU line over `frames` frames and `wall_s` seconds, from the CPU
/// times of the last report (`before`, by thread id) and now. A thread that
/// is new since the last report counts all its time.
pub(crate) fn report(
    before: &HashMap<u32, u64>,
    now: &[Sample],
    frames: f64,
    wall_s: f64,
) -> String {
    let frames = frames.max(f64::MIN_POSITIVE);
    let ms = |s: &Sample| {
        let was = before.get(&s.tid).copied().unwrap_or(0);
        s.cpu_ns.saturating_sub(was) as f64 / 1e6 / frames
    };
    let mut rows: Vec<(f64, String)> = now.iter().map(|s| (ms(s), shown(s))).collect();
    let (mut title, mut title_n, mut ours, mut ours_n) = (0.0, 0, 0.0, 0);
    let mut busiest = (0.0, String::new());
    for (s, (cpu, name)) in now.iter().zip(&rows) {
        if is_ours(&s.name) {
            ours += cpu;
            ours_n += 1;
        } else {
            title += cpu;
            title_n += 1;
            if *cpu > busiest.0 {
                busiest = (*cpu, name.clone());
            }
        }
    }
    let all = title + ours;
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    let top: Vec<String> = rows
        .iter()
        .take(TOP)
        .map(|(cpu, name)| format!("{name} {cpu:.1}"))
        .collect();
    let cores = if wall_s > 0.0 {
        all * frames / 1e3 / wall_s
    } else {
        0.0
    };
    format!(
        "CPU per thread per frame (ms, {frames:.0} frames, {wall_s:.1} s): all {all:.1} \
         in {} threads ({cores:.1} cores busy); title {title:.1} in {title_n} threads, \
         busiest {:.1} ({}); ours {ours:.1} in {ours_n}; top: {}",
        title_n + ours_n,
        busiest.0,
        if busiest.1.is_empty() {
            "-"
        } else {
            &busiest.1
        },
        top.join(", ")
    )
}

/// What the last report saw: the CPU time per thread and when.
struct Last {
    cpu: HashMap<u32, u64>,
    at: Instant,
}

static LAST: Mutex<Option<Last>> = Mutex::new(None);

/// The frame report's line (over `frames` frames): none without the switch.
pub(crate) fn line(frames: f64) -> Option<String> {
    if !census_on() {
        return None;
    }
    let now = snapshot();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let at = Instant::now();
    // The first report only takes the baseline.
    let line = last
        .as_ref()
        .map(|l| report(&l.cpu, &now, frames, at.duration_since(l.at).as_secs_f64()));
    *last = Some(Last {
        cpu: now.iter().map(|s| (s.tid, s.cpu_ns)).collect(),
        at,
    });
    line
}

thread_local! {
    /// Whether this thread entered our code already.
    static SEEN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// A thread enters one of our vtable calls: the first time, a title thread
/// without a description is named by its start address (`MANGROVE_THREAD_NAMES`).
#[inline]
pub(crate) fn seen() {
    if !names_on() {
        return;
    }
    SEEN.with(|seen| {
        if seen.get() {
            return;
        }
        seen.set(true);
        name_current();
    });
}

#[cfg(windows)]
mod os {
    use super::*;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcessId, GetCurrentThread, GetCurrentThreadId, GetThreadDescription,
        GetThreadTimes, OpenThread, SetThreadDescription, THREAD_QUERY_INFORMATION,
        THREAD_QUERY_LIMITED_INFORMATION,
    };

    /// `ThreadQuerySetWin32StartAddress`.
    const START_ADDRESS_CLASS: u32 = 9;

    type QueryThread =
        unsafe extern "system" fn(*mut core::ffi::c_void, u32, *mut u64, u32, *mut u32) -> i32;

    /// The thread's Win32 start address (0: unknown).
    ///
    /// # Safety
    /// `handle` is a thread handle with query access.
    unsafe fn start_address(handle: *mut core::ffi::c_void) -> u64 {
        static QUERY: OnceLock<Option<QueryThread>> = OnceLock::new();
        let query = *QUERY.get_or_init(|| {
            // SAFETY: ntdll is loaded in every process; the symbol's
            // signature is NtQueryInformationThread's.
            unsafe {
                let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
                if ntdll.is_null() {
                    return None;
                }
                GetProcAddress(ntdll, c"NtQueryInformationThread".as_ptr().cast())
                    .map(|f| std::mem::transmute::<_, QueryThread>(f))
            }
        });
        let Some(query) = query else {
            return 0;
        };
        let mut address = 0u64;
        // SAFETY: by the caller; an 8-byte out value for the class.
        let status = unsafe {
            query(
                handle,
                START_ADDRESS_CLASS,
                &mut address,
                8,
                std::ptr::null_mut(),
            )
        };
        if status < 0 { 0 } else { address }
    }

    /// The description of the thread, empty where none.
    ///
    /// # Safety
    /// `handle` is a thread handle with limited query access.
    pub(super) unsafe fn description(handle: *mut core::ffi::c_void) -> String {
        let mut text: *mut u16 = std::ptr::null_mut();
        // SAFETY: by the caller; the system's string is freed with LocalFree.
        unsafe {
            if GetThreadDescription(handle, &mut text) < 0 || text.is_null() {
                return String::new();
            }
            let mut n = 0;
            while *text.add(n) != 0 && n < 256 {
                n += 1;
            }
            let name = String::from_utf16_lossy(std::slice::from_raw_parts(text, n));
            windows_sys::Win32::Foundation::LocalFree(text.cast());
            name
        }
    }

    /// The calling thread's Win32 start address, cached per thread.
    pub(super) fn current_start() -> u64 {
        // SAFETY: a real handle to the calling thread, closed here.
        unsafe {
            let real = OpenThread(THREAD_QUERY_INFORMATION, 0, GetCurrentThreadId());
            if real.is_null() {
                return 0;
            }
            let a = start_address(real);
            CloseHandle(real);
            a
        }
    }

    pub(super) fn name_current() {
        // SAFETY: the calling thread's pseudo-handle, own description.
        unsafe {
            let me = GetCurrentThread();
            if !description(me).is_empty()
                || super::is_ours(std::thread::current().name().unwrap_or(""))
            {
                return;
            }
            let start = {
                // The pseudo-handle has no query-information access here: a
                // real handle to ourselves.
                let real = OpenThread(THREAD_QUERY_INFORMATION, 0, GetCurrentThreadId());
                if real.is_null() {
                    return;
                }
                let a = start_address(real);
                CloseHandle(real);
                a
            };
            if start == 0 {
                return;
            }
            let name: Vec<u16> = role_name(start).encode_utf16().chain(Some(0)).collect();
            SetThreadDescription(me, name.as_ptr());
        }
    }

    pub(super) fn snapshot() -> Vec<Sample> {
        let mut out = Vec::new();
        // SAFETY: a snapshot of this process's threads, handles opened and
        // closed here.
        unsafe {
            let snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
            if snapshot.is_null() || snapshot as isize == -1 {
                return out;
            }
            let pid = GetCurrentProcessId();
            let mut entry: THREADENTRY32 = std::mem::zeroed();
            entry.dwSize = size_of::<THREADENTRY32>() as u32;
            let mut more = Thread32First(snapshot, &mut entry) != 0;
            while more {
                if entry.th32OwnerProcessID == pid {
                    let handle = OpenThread(
                        THREAD_QUERY_LIMITED_INFORMATION | THREAD_QUERY_INFORMATION,
                        0,
                        entry.th32ThreadID,
                    );
                    if !handle.is_null() {
                        let (mut c, mut e, mut k, mut u) = (
                            std::mem::zeroed(),
                            std::mem::zeroed(),
                            std::mem::zeroed(),
                            std::mem::zeroed(),
                        );
                        if GetThreadTimes(handle, &mut c, &mut e, &mut k, &mut u) != 0 {
                            let t = |f: windows_sys::Win32::Foundation::FILETIME| {
                                (u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime))
                                    * 100
                            };
                            out.push(Sample {
                                tid: entry.th32ThreadID,
                                name: description(handle),
                                start: start_address(handle),
                                cpu_ns: t(k) + t(u),
                            });
                        }
                        CloseHandle(handle);
                    }
                }
                more = Thread32Next(snapshot, &mut entry) != 0;
            }
            CloseHandle(snapshot);
        }
        // This Wine gives `GetThreadTimes` zeroes for every real handle:
        // fill them from mangrovemsc's Mach thread times.
        if out.iter().any(|s| s.cpu_ns == 0) {
            fill_cpu_from_msc(&mut out);
        }
        out
    }

    /// The most threads the fill asks mangrovemsc for: the bench runs a few
    /// dozen, and the array is heap, so the cap costs nothing.
    const MSC_THREADS: usize = 1024;

    /// An entry's name up to its NUL.
    fn entry_name(e: &mangrove_metal::ThreadCpu) -> &[u8] {
        &e.name[..e.name.iter().position(|&b| b == 0).unwrap_or(e.name.len())]
    }

    /// Fills the samples' zero CPU times from mangrovemsc's Mach thread
    /// times: a named thread joins by name (a Win32 description is its
    /// pthread name, where Wine set one, truncated to 63 characters and
    /// then matched as a prefix), unnamed ones pair by order.
    /// Threads `GetThreadTimes` gave times for keep them.
    fn fill_cpu_from_msc(out: &mut [Sample]) {
        use mangrove_metal::{Msc, ThreadCpu, ThreadCpuParams};
        let Some(msc) = Msc::get() else {
            return;
        };
        let mut buf: Vec<ThreadCpu> = vec![ThreadCpu::default(); MSC_THREADS];
        let mut p = ThreadCpuParams {
            op: 0,
            reserved: 0,
            count: MSC_THREADS as u64,
            threads: buf.as_mut_ptr(),
            error: [0; 256],
        };
        // SAFETY: the buffer is live for the call.
        if unsafe { msc.thread_cpu(&mut p) }.is_err() {
            return;
        }
        let entries = &buf[..p.count as usize];
        let mut taken = vec![false; entries.len()];
        for s in out.iter_mut() {
            if s.cpu_ns != 0 {
                continue;
            }
            let found = entries.iter().enumerate().find(|(k, e)| {
                !taken[*k] && {
                    let en = entry_name(e);
                    if s.name.is_empty() {
                        en.is_empty()
                    } else if en.is_empty() {
                        false
                    } else {
                        // Wine truncates a description to 63 characters for
                        // the pthread name, so a longer name matches its
                        // entry as a prefix (either way round).
                        let sn = s.name.as_bytes();
                        en == sn || sn.starts_with(en) || en.starts_with(sn)
                    }
                }
            });
            if let Some((k, e)) = found {
                taken[k] = true;
                s.cpu_ns = e.cpu_ns;
            }
        }
    }
}

#[cfg(windows)]
use os::{name_current, snapshot};

/// The calling thread's name for reports: the one it was started or
/// described with, else `title-<start address>` (the census's role name),
/// else empty.
pub fn current_name() -> String {
    if let Some(name) = std::thread::current().name().filter(|n| !n.is_empty()) {
        return name.to_owned();
    }
    #[cfg(windows)]
    {
        // SAFETY: the calling thread's pseudo-handle.
        let described =
            unsafe { os::description(windows_sys::Win32::System::Threading::GetCurrentThread()) };
        if !described.is_empty() {
            return described;
        }
    }
    match current_start() {
        0 => String::new(),
        start => role_name(start),
    }
}

/// The calling thread's Win32 start address (0: unknown).
pub(crate) fn current_start() -> u64 {
    #[cfg(windows)]
    {
        os::current_start()
    }
    #[cfg(not(windows))]
    {
        0
    }
}

#[cfg(not(windows))]
fn name_current() {}

#[cfg(not(windows))]
fn snapshot() -> Vec<Sample> {
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(tid: u32, name: &str, start: u64, cpu_ms: u64) -> Sample {
        Sample {
            tid,
            name: name.to_owned(),
            start,
            cpu_ns: cpu_ms * 1_000_000,
        }
    }

    #[test]
    fn an_unnamed_thread_is_shown_by_its_start_address() {
        assert_eq!(role_name(0x7ff6_1234), "title-7ff61234");
        assert_eq!(shown(&s(1, "", 0xabc, 0)), "title-abc");
        assert_eq!(shown(&s(1, "render", 0xabc, 0)), "render");
    }

    #[test]
    fn our_threads_are_told_from_the_titles() {
        assert!(is_ours("mangrove-translate-3"));
        assert!(is_ours("dstorage-worker"));
        assert!(is_ours("texture worker 2"));
        assert!(!is_ours(""));
        assert!(!is_ours("title-abc"));
    }

    #[test]
    fn the_report_is_the_cpu_since_the_last_one_per_frame() {
        let before: HashMap<u32, u64> = HashMap::from([(1, 100 * 1_000_000), (2, 50 * 1_000_000)]);
        let now = [
            s(1, "", 0xaaa, 100 + 270), // title: 270 ms over 10 frames = 27.0
            s(2, "mangrove-prep-next", 0, 50 + 187),
            s(3, "", 0xbbb, 30), // new: all of it, 3.0
        ];
        let line = report(&before, &now, 10.0, 1.0);
        assert!(line.contains("all 48.7 in 3 threads"), "{line}");
        assert!(
            line.contains("title 30.0 in 2 threads, busiest 27.0 (title-aaa)"),
            "{line}"
        );
        assert!(line.contains("ours 18.7 in 1"), "{line}");
        // 487 ms of CPU in 1 s of wall time.
        assert!(line.contains("(0.5 cores busy)"), "{line}");
        // The top list is sorted by CPU.
        let top = line.split("top: ").nth(1).expect("a top list");
        assert!(
            top.starts_with("title-aaa 27.0, mangrove-prep-next 18.7, title-bbb 3.0"),
            "{line}"
        );
    }

    #[test]
    fn a_thread_whose_clock_went_back_counts_nothing() {
        let before = HashMap::from([(1, 500 * 1_000_000)]);
        let line = report(&before, &[s(1, "", 1, 100)], 1.0, 1.0);
        assert!(line.contains("all 0.0"), "{line}");
    }

    #[test]
    fn no_line_without_the_switch() {
        assert!(line(1.0).is_none());
    }

    #[cfg(windows)]
    #[test]
    fn the_snapshot_sees_this_thread_and_its_times() {
        // SAFETY: the calling thread's own id.
        let me = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        let now = snapshot();
        let mine = now
            .iter()
            .find(|s| s.tid == me)
            .expect("this thread in the snapshot");
        assert_ne!(mine.start, 0, "a start address");
        // `GetThreadTimes` gives zeroes under this Wine; the fill brings
        // this thread's time where mangrovemsc has the call.
        assert!(
            mine.cpu_ns > 0 || !mangrove_metal::Msc::get().is_some_and(|m| m.has_thread_cpu()),
            "this thread's CPU time"
        );
    }
}
