//! The blocking calls of `kernel32` and the `synch` API sets, bound only with
//! `MANGROVE_WAIT_SITES` set (see [`crate::wait_sites`]): each calls the
//! host's own function, times it, and notes a wait of at least
//! `wait_sites::min_wait()` with its caller in the title, the kind of object
//! and the thread. The host's result, and its last error, are returned
//! unchanged.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::time::Instant;

use windows_sys::Win32::Foundation::{GetLastError, SetLastError, WAIT_OBJECT_0};
use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;

use crate::modules::files::host;
use crate::wait_sites::{self, Kind};
use crate::{HleModule, hle_export};

type Handle = *mut c_void;

/// How a hooked call times itself: the start, or `None` when the switch is
/// off (the hooks are not bound then, so this is a guard only).
#[inline]
fn start() -> Option<Instant> {
    wait_sites::enabled().then(Instant::now)
}

/// The title frames above this call: the caller and the two above it
/// (0 where there are none).
#[inline(never)]
fn title_frames() -> [u64; 3] {
    let mut frames = [std::ptr::null_mut::<c_void>(); 24];
    // SAFETY: the system fills at most `frames.len()` return addresses.
    let n = unsafe {
        RtlCaptureStackBackTrace(
            0,
            frames.len() as u32,
            frames.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    let mut out = [0u64; 3];
    let mut found = 0;
    for &frame in &frames[..usize::from(n)] {
        if mangrove_loader::in_title_image(frame as usize) {
            out[found] = frame as u64;
            found += 1;
            if found == out.len() {
                break;
            }
        }
    }
    out
}

/// The type name of a kernel object (`Event`, `Semaphore`, ...).
fn object_type(handle: Handle) -> String {
    // OBJECT_TYPE_INFORMATION starts with the type's name, a UNICODE_STRING.
    #[repr(C)]
    struct Info {
        length: u16,
        maximum: u16,
        buffer: *const u16,
        rest: [u8; 480],
    }
    // SAFETY: zeroed is a valid Info (integers and a null pointer).
    let mut info: Info = unsafe { std::mem::zeroed() };
    let mut written = 0u32;
    let status = host!("ntdll.dll", "NtQueryObject": extern "system" fn(Handle, u32, *mut c_void, u32, *mut u32) -> i32)(
        handle,
        2,
        (&raw mut info).cast(),
        size_of::<Info>() as u32,
        &mut written,
    );
    if status < 0 || info.buffer.is_null() {
        return String::new();
    }
    let len = usize::from(info.length) / 2;
    // SAFETY: the system wrote the name after the structure, inside `rest`.
    String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(info.buffer, len.min(64)) })
}

/// Whether our D3D12 gave `handle` to a fence: the DLL's own table, or the
/// one in `mangrove-gpu`'s fences.
fn fence_event(handle: Handle) -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    if mangrove_gpu::fence::is_fence_event(handle as usize) {
        return true;
    }
    let name: Vec<u16> = "d3d12.dll\0".encode_utf16().collect();
    // SAFETY: a lookup in a loaded module; the export's signature is ours.
    unsafe {
        let module = GetModuleHandleW(name.as_ptr());
        if module.is_null() {
            return false;
        }
        match GetProcAddress(module, c"MangroveFenceEvent".as_ptr().cast()) {
            Some(f) => {
                std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    extern "system" fn(isize) -> u32,
                >(f)(handle as isize)
                    != 0
            }
            None => false,
        }
    }
}

fn kind_of(handle: Handle) -> Kind {
    let name = object_type(handle);
    Kind::of_object(&name, name == "Event" && fence_event(handle))
}

/// Notes a wait that took `since.elapsed()` if it was long enough. The last
/// error of the calling thread is kept.
#[cold]
#[inline(never)]
fn slow(since: Instant, kind: impl FnOnce() -> Kind) {
    let wait = since.elapsed();
    if wait < wait_sites::min_wait() {
        return;
    }
    // SAFETY: plain thread-local reads and writes.
    let error = unsafe { GetLastError() };
    let [site, up0, up1] = title_frames();
    if site != 0 {
        let thread = mangrove_gpu::current_thread_name();
        wait_sites::note(site, [up0, up1], kind(), &thread, wait);
    }
    // SAFETY: as above.
    unsafe { SetLastError(error) };
}

#[inline]
fn finish(since: Option<Instant>, kind: impl FnOnce() -> Kind) {
    if let Some(since) = since {
        // The cheap test first: most waits are short.
        if since.elapsed() >= wait_sites::min_wait() {
            slow(since, kind);
        }
    }
}

pub extern "system" fn WaitForSingleObject(handle: Handle, ms: u32) -> u32 {
    let t = start();
    let r = host!("kernel32.dll", "WaitForSingleObject": extern "system" fn(Handle, u32) -> u32)(
        handle, ms,
    );
    finish(t, || kind_of(handle));
    r
}

pub extern "system" fn WaitForSingleObjectEx(handle: Handle, ms: u32, alertable: i32) -> u32 {
    let t = start();
    let r = host!("kernel32.dll", "WaitForSingleObjectEx": extern "system" fn(Handle, u32, i32) -> u32)(
        handle, ms, alertable,
    );
    finish(t, || kind_of(handle));
    r
}

/// The kind for a wait on `count` handles that ended with `result`: the
/// handle that ended a wait for any, else `Multiple`.
fn multiple_kind(handles: *const Handle, count: u32, all: i32, result: u32) -> Kind {
    let index = result.wrapping_sub(WAIT_OBJECT_0);
    if all == 0 && index < count && !handles.is_null() {
        // SAFETY: the title passed `count` handles and the wait named one.
        return kind_of(unsafe { *handles.add(index as usize) });
    }
    Kind::Multiple
}

pub extern "system" fn WaitForMultipleObjects(
    count: u32,
    handles: *const Handle,
    all: i32,
    ms: u32,
) -> u32 {
    let t = start();
    let r = host!("kernel32.dll", "WaitForMultipleObjects": extern "system" fn(u32, *const Handle, i32, u32) -> u32)(
        count, handles, all, ms,
    );
    finish(t, || multiple_kind(handles, count, all, r));
    r
}

pub extern "system" fn WaitForMultipleObjectsEx(
    count: u32,
    handles: *const Handle,
    all: i32,
    ms: u32,
    alertable: i32,
) -> u32 {
    let t = start();
    let r = host!("kernel32.dll", "WaitForMultipleObjectsEx": extern "system" fn(u32, *const Handle, i32, u32, i32) -> u32)(
        count, handles, all, ms, alertable,
    );
    finish(t, || multiple_kind(handles, count, all, r));
    r
}

pub extern "system" fn SignalObjectAndWait(
    signal: Handle,
    wait: Handle,
    ms: u32,
    alertable: i32,
) -> u32 {
    let t = start();
    let r = host!("kernel32.dll", "SignalObjectAndWait": extern "system" fn(Handle, Handle, u32, i32) -> u32)(
        signal, wait, ms, alertable,
    );
    finish(t, || kind_of(wait));
    r
}

pub extern "system" fn Sleep(ms: u32) {
    let t = start();
    host!("kernel32.dll", "Sleep": extern "system" fn(u32))(ms);
    finish(t, || Kind::Sleep);
}

pub extern "system" fn SleepEx(ms: u32, alertable: i32) -> u32 {
    let t = start();
    let r = host!("kernel32.dll", "SleepEx": extern "system" fn(u32, i32) -> u32)(ms, alertable);
    finish(t, || Kind::Sleep);
    r
}

pub extern "system" fn WaitOnAddress(
    address: *const c_void,
    compare: *const c_void,
    size: usize,
    ms: u32,
) -> i32 {
    let t = start();
    let r = host!("kernelbase.dll", "WaitOnAddress": extern "system" fn(*const c_void, *const c_void, usize, u32) -> i32)(
        address, compare, size, ms,
    );
    finish(t, || Kind::Address);
    r
}

pub extern "system" fn SleepConditionVariableCS(
    condition: *mut c_void,
    section: *mut c_void,
    ms: u32,
) -> i32 {
    let t = start();
    let r = host!("kernel32.dll", "SleepConditionVariableCS": extern "system" fn(*mut c_void, *mut c_void, u32) -> i32)(
        condition, section, ms,
    );
    finish(t, || Kind::Condition);
    r
}

pub extern "system" fn SleepConditionVariableSRW(
    condition: *mut c_void,
    lock: *mut c_void,
    ms: u32,
    flags: u32,
) -> i32 {
    let t = start();
    let r = host!("kernel32.dll", "SleepConditionVariableSRW": extern "system" fn(*mut c_void, *mut c_void, u32, u32) -> i32)(
        condition, lock, ms, flags,
    );
    finish(t, || Kind::Condition);
    r
}

pub extern "system" fn EnterCriticalSection(section: *mut c_void) {
    // Only a section somebody holds is a wait.
    if host!("kernel32.dll", "TryEnterCriticalSection": extern "system" fn(*mut c_void) -> i32)(
        section,
    ) != 0
    {
        return;
    }
    let t = start();
    host!("kernel32.dll", "EnterCriticalSection": extern "system" fn(*mut c_void))(section);
    finish(t, || Kind::CriticalSection);
}

pub extern "system" fn AcquireSRWLockExclusive(lock: *mut c_void) {
    if host!("kernel32.dll", "TryAcquireSRWLockExclusive": extern "system" fn(*mut c_void) -> u8)(
        lock,
    ) != 0
    {
        return;
    }
    let t = start();
    host!("kernel32.dll", "AcquireSRWLockExclusive": extern "system" fn(*mut c_void))(lock);
    finish(t, || Kind::Srw);
}

pub extern "system" fn AcquireSRWLockShared(lock: *mut c_void) {
    if host!("kernel32.dll", "TryAcquireSRWLockShared": extern "system" fn(*mut c_void) -> u8)(lock)
        != 0
    {
        return;
    }
    let t = start();
    host!("kernel32.dll", "AcquireSRWLockShared": extern "system" fn(*mut c_void))(lock);
    finish(t, || Kind::Srw);
}

/// The hooks, bound only when `MANGROVE_WAIT_SITES` is set.
pub(crate) fn module() -> HleModule {
    HleModule {
        name: "wait-sites",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports: vec![
            hle_export!(WaitForSingleObject),
            hle_export!(WaitForSingleObjectEx),
            hle_export!(WaitForMultipleObjects),
            hle_export!(WaitForMultipleObjectsEx),
            hle_export!(SignalObjectAndWait),
            hle_export!(Sleep),
            hle_export!(SleepEx),
            hle_export!(WaitOnAddress),
            hle_export!(SleepConditionVariableCS),
            hle_export!(SleepConditionVariableSRW),
            hle_export!(EnterCriticalSection),
            hle_export!(AcquireSRWLockExclusive),
            hle_export!(AcquireSRWLockShared),
        ],
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use windows_sys::Win32::System::Threading::{CreateEventW, CreateSemaphoreW, SetEvent};

    #[test]
    fn a_sleep_returns_and_an_event_wait_gives_the_hosts_result() {
        let started = Instant::now();
        Sleep(5);
        assert!(started.elapsed() >= Duration::from_millis(4));
        // SAFETY: a fresh unnamed event, closed by the process end.
        let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
        assert_eq!(WaitForSingleObject(event, 1), 0x102, "timeout");
        // SAFETY: our event.
        unsafe { SetEvent(event) };
        assert_eq!(WaitForSingleObject(event, 1000), 0);
        assert_eq!(WaitForSingleObjectEx(event, 1000, 0), 0);
        let handles = [event];
        assert_eq!(WaitForMultipleObjects(1, handles.as_ptr(), 0, 1000), 0);
        assert_eq!(WaitForMultipleObjectsEx(1, handles.as_ptr(), 1, 1000, 0), 0);
    }

    #[test]
    fn object_types_are_read_from_the_handle() {
        // SAFETY: fresh unnamed objects.
        let (event, semaphore) = unsafe {
            (
                CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()),
                CreateSemaphoreW(std::ptr::null(), 0, 1, std::ptr::null()),
            )
        };
        assert_eq!(object_type(event), "Event");
        assert_eq!(object_type(semaphore), "Semaphore");
        assert_eq!(kind_of(event), Kind::TitleEvent);
        assert_eq!(kind_of(semaphore), Kind::Semaphore);
        assert_eq!(
            multiple_kind([event].as_ptr(), 1, 0, WAIT_OBJECT_0),
            Kind::TitleEvent
        );
        assert_eq!(
            multiple_kind([event].as_ptr(), 1, 1, WAIT_OBJECT_0),
            Kind::Multiple
        );
        assert_eq!(multiple_kind([event].as_ptr(), 1, 0, 0x102), Kind::Multiple);
    }

    #[test]
    fn the_hooks_are_listed_for_the_dlls_titles_import_them_from() {
        let m = module();
        for dll in [
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-synch-l1-2-0.dll",
        ] {
            assert!(m.serves(dll), "{dll}");
        }
        assert!(m.exports.iter().any(|e| e.name == "WaitForSingleObject"));
    }
}
