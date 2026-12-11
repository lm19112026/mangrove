//! Per-thread CPU times for the thread census (`MANGROVE_THREAD_CENSUS` in
//! `mangrove-gpu`'s `thread_census`).
//!
//! This Wine's `GetThreadTimes` answers with zeroes for every real thread
//! handle: its `get_thread_times` has no macOS branch (`NtQueryInformationThread`'s
//! `ThreadTimes` returns zero `KERNEL_USER_TIMES`, and the process `times()`
//! fallback only fires for the calling thread's pseudo-handle), so the
//! census's CPU column is a column of zeroes and `ps -M` stays the source.
//! Apple's side has the numbers: every thread of the task is a Mach thread
//! whose `THREAD_BASIC_INFO` carries `user_time` and `system_time`, and a
//! Win32 thread's description is its pthread name (Wine's
//! `set_native_thread_name` calls `pthread_setname_np`, which truncates the
//! description to 63 characters, the pthread name's limit), so the PE side
//! joins this list with its toolhelp samples by name, a truncated name
//! matching as a prefix, and pairs the unnamed ones by order.

use std::ffi::c_void;
use std::mem::size_of;

/// `THREAD_BASIC_INFO`, the thread times' flavour.
const THREAD_BASIC_INFO: i32 = 3;

/// A `time_value_t`: seconds and microseconds.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TimeValue {
    seconds: i32,
    microseconds: i32,
}

/// Mach's `thread_basic_info`: the first fields read, the rest (run state,
/// flags, ...) left unread — but the buffer must still be as large as
/// Mach's struct, or `thread_info` refuses it.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ThreadBasicInfo {
    user_time: TimeValue,
    system_time: TimeValue,
    rest: [u8; 24],
}

const _: () = assert!(size_of::<ThreadBasicInfo>() == 40);

/// The bytes of a pthread name: Wine puts the Win32 description in under
/// 63 characters plus the NUL (the pthread name's limit), and the title's
/// role names are shorter.
pub const NAME_LEN: usize = 64;

/// One thread: its pthread name (a Win32 description; empty and NUL-padded
/// where none) and the user plus system CPU time it has used, in
/// nanoseconds.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ThreadCpu {
    pub name: [u8; NAME_LEN],
    pub cpu_ns: u64,
}

impl Default for ThreadCpu {
    fn default() -> ThreadCpu {
        ThreadCpu {
            name: [0u8; NAME_LEN],
            cpu_ns: 0,
        }
    }
}

/// A request to the thread CPU call: fill `threads` (room for `count`
/// entries) with the task's threads' names and CPU times; `count` comes
/// back as how many were filled.
#[repr(C)]
pub struct ThreadCpuParams {
    pub op: u32,
    pub reserved: u32,
    /// In: the array's capacity. Out: the threads filled.
    pub count: u64,
    pub threads: *mut ThreadCpu,
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<ThreadCpuParams>() == 8 + 16 + 256);

/// Fills `p`'s thread array with the task's threads, up to its capacity:
/// each with its pthread name and its user plus system CPU time.
///
/// # Safety
/// `p.threads` points at room for `p.count` entries, live for the call.
pub unsafe fn run(p: &mut ThreadCpuParams) -> Result<(), String> {
    unsafe extern "C" {
        static mach_task_self_: u32;
        fn task_threads(task: u32, list: *mut *mut u32, count: *mut u32) -> i32;
        fn thread_info(thread: u32, flavor: i32, info: *mut c_void, count: *mut u32) -> i32;
        fn pthread_from_mach_thread_np(port: u32) -> u64;
        fn pthread_getname_np(pthread: u64, name: *mut i8, len: usize) -> i32;
        fn vm_deallocate(task: u32, address: *mut c_void, size: u64) -> i32;
    }
    let cap = p.count as usize;
    let out: &mut [ThreadCpu] = if cap == 0 {
        &mut []
    } else {
        // SAFETY: by the caller.
        unsafe { std::slice::from_raw_parts_mut(p.threads, cap) }
    };
    // SAFETY: the task's own thread list, deallocated below.
    let mut ports: *mut u32 = std::ptr::null_mut();
    let mut n_ports: u32 = 0;
    // SAFETY: this task's thread list, written below and deallocated.
    let kr = unsafe { task_threads(mach_task_self_, &raw mut ports, &raw mut n_ports) };
    if kr != 0 {
        return Err(format!("task_threads failed with {kr}"));
    }
    // SAFETY: the list `task_threads` filled.
    let ports: &[u32] = unsafe { std::slice::from_raw_parts(ports, n_ports as usize) };
    let mut filled = 0usize;
    for &port in ports {
        if filled == cap {
            break;
        }
        let mut info = ThreadBasicInfo::default();
        let mut n = (size_of::<ThreadBasicInfo>() / 4) as u32;
        // SAFETY: the port and the info buffer, live for the call.
        let kr =
            unsafe { thread_info(port, THREAD_BASIC_INFO, (&raw mut info).cast(), &raw mut n) };
        let cpu_ns = if kr == 0 {
            (i64::from(info.user_time.seconds) + i64::from(info.system_time.seconds))
                .saturating_mul(1_000_000_000)
                + (i64::from(info.user_time.microseconds)
                    + i64::from(info.system_time.microseconds))
                .saturating_mul(1_000)
        } else {
            0
        };
        let mut name = [0u8; NAME_LEN];
        // SAFETY: the port maps to this process's pthread, and the name
        // buffer has room for `NAME_LEN` bytes.
        let pthread = unsafe { pthread_from_mach_thread_np(port) };
        if pthread != 0 {
            let mut buf = [0i8; NAME_LEN];
            // SAFETY: the pthread and the name buffer are live.
            if unsafe { pthread_getname_np(pthread, buf.as_mut_ptr(), buf.len()) } == 0 {
                let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                // SAFETY: the name's bytes up to its NUL.
                name[..end].copy_from_slice(unsafe {
                    std::slice::from_raw_parts(buf.as_ptr().cast::<u8>(), end)
                });
            }
        }
        out[filled] = ThreadCpu {
            name,
            cpu_ns: cpu_ns.max(0) as u64,
        };
        filled += 1;
    }
    p.count = filled as u64;
    // SAFETY: the list `task_threads` allocated.
    unsafe {
        vm_deallocate(
            mach_task_self_,
            ports.as_ptr().cast::<c_void>() as *mut c_void,
            n_ports as u64 * 4,
        );
    }
    Ok(())
}
