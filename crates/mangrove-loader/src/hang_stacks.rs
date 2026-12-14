//! `MANGROVE_HANG_STACKS=1` (off by default): when our hang watchdog
//! (`MANGROVE_HANG_DUMP=1`) fires, every thread's stack is unwound and
//! logged as `module+rva` frames, threads with the same stack together.
//!
//! Why: in the freeze of 13 Dec (play-20261213-1749, a boat start) every
//! title thread sat in a kernel wait (`NtWaitForSingleObject`,
//! `NtWaitForAlertByThreadId`) while our side was idle. `MANGROVE_HANG_SPIN`
//! names only threads whose instruction pointer is in title code (the audio
//! engine, busy as always), and macOS's `sample` stops at Wine's syscall
//! dispatcher under Rosetta, so nothing named the title code that waited.
//! A thread in a system call has its user context (the PE side) saved by
//! Wine, so `GetThreadContext` and the images' unwind data give the title
//! frames above the wait: the call site of the wait and its callers.
//!
//! Each thread is suspended only while its context is read and unwound into
//! a buffer made before (it may hold the heap's lock); names and modules are
//! looked up after it runs again. The watchdog dumps at most a few times
//! ([`MAX_REPORTS`]).
// The summary is used by the Windows reader only (and the tests).
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::BTreeMap;
use std::fmt::Write as _;

/// How many hang dumps unwind the threads (the watchdog dumps once after
/// 10 s and again later while the freeze lasts).
pub const MAX_REPORTS: u32 = 2;

/// `MANGROVE_HANG_STACKS=1`.
pub fn wanted() -> bool {
    std::env::var_os("MANGROVE_HANG_STACKS").is_some_and(|v| v == "1")
}

/// One thread as read: its id, its name and its frames, innermost first,
/// each already placed (`module+rva`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ThreadStack {
    pub(crate) tid: u32,
    pub(crate) name: String,
    pub(crate) frames: Vec<String>,
}

/// The report's text: threads with the same frames in one entry (ids and
/// names listed), the entries with frames in `title` (a module name, such as
/// the title image's) first, then by how many threads share them.
pub(crate) fn summarize(threads: &[ThreadStack], title: &str) -> String {
    let mut groups: BTreeMap<&[String], Vec<&ThreadStack>> = BTreeMap::new();
    for t in threads {
        groups.entry(t.frames.as_slice()).or_default().push(t);
    }
    let in_title =
        |frames: &[String]| !title.is_empty() && frames.iter().any(|f| f.starts_with(title));
    let mut groups: Vec<_> = groups.into_iter().collect();
    groups.sort_by(|(fa, ta), (fb, tb)| {
        in_title(fb)
            .cmp(&in_title(fa))
            .then(tb.len().cmp(&ta.len()))
            .then(fa.cmp(fb))
    });
    let mut text = format!(
        "hang stacks (MANGROVE_HANG_STACKS): {} threads, {} different stacks{}",
        threads.len(),
        groups.len(),
        if title.is_empty() {
            String::new()
        } else {
            format!("; those with frames in {title} first")
        }
    );
    for (frames, members) in groups {
        let who: Vec<String> = members
            .iter()
            .map(|t| {
                if t.name.is_empty() {
                    format!("{:#x}", t.tid)
                } else {
                    format!("{:#x} \"{}\"", t.tid, t.name)
                }
            })
            .collect();
        let _ = write!(
            text,
            "\n  {} thread{}: {}",
            members.len(),
            if members.len() == 1 { "" } else { "s" },
            who.join(", ")
        );
        if frames.is_empty() {
            text += "\n    (no frames: the context could not be read)";
        }
        for (i, f) in frames.iter().enumerate() {
            let _ = write!(text, "\n    #{i:<2} {f}");
        }
    }
    text
}

#[cfg(windows)]
mod read {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, Ordering};

    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        OpenThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
    };

    use super::{MAX_REPORTS, ThreadStack, summarize};

    static REPORTS: AtomicU32 = AtomicU32::new(0);
    /// The title image's module name (`locate`'s prefix for its frames).
    static TITLE: OnceLock<String> = OnceLock::new();

    /// Notes the title image (mapped at `base`) so its frames sort first.
    pub fn arm(base: usize) {
        let name = crate::crash::locate(base);
        // `module+0x0`: the module part.
        let module = name.split('+').next().unwrap_or_default().to_owned();
        let _ = TITLE.set(module);
    }

    /// For the hang watchdog's reporters (`mangrove_gpu::add_hang_reporter`).
    pub fn report() {
        if REPORTS.fetch_add(1, Ordering::Relaxed) >= MAX_REPORTS {
            return;
        }
        // Room for every thread id and every thread's frames, made before
        // any thread is suspended.
        let mut ids: Vec<u32> = Vec::with_capacity(8192);
        let limit = ids.capacity();
        if !crate::stacks::other_threads(&mut ids, limit) {
            tracing::error!("hang stacks (MANGROVE_HANG_STACKS): no thread snapshot");
            return;
        }
        let mut raw: Vec<(u32, Vec<u64>)> = ids
            .iter()
            .map(|&id| (id, Vec::with_capacity(crate::crash::MAX_FRAMES)))
            .collect();
        for (id, frames) in &mut raw {
            // SAFETY: opens a thread of our own process.
            let thread = unsafe {
                OpenThread(
                    THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                    0,
                    *id,
                )
            };
            if thread.is_null() {
                continue;
            }
            crate::stacks::frames_into(thread, frames);
            // SAFETY: we opened it.
            unsafe { CloseHandle(thread) };
        }
        // Every thread runs again: names and modules now.
        let threads: Vec<ThreadStack> = raw
            .into_iter()
            .map(|(tid, frames)| ThreadStack {
                tid,
                name: crate::title_spin::thread_name(tid),
                frames: frames
                    .into_iter()
                    .map(|pc| crate::crash::locate(pc as usize))
                    .collect(),
            })
            .collect();
        let text = summarize(&threads, TITLE.get().map_or("", |s| s.as_str()));
        tracing::error!("{text}");
        eprintln!("{text}");
    }
}

#[cfg(windows)]
pub use read::{arm, report};

#[cfg(test)]
mod tests {
    use super::*;

    fn t(tid: u32, name: &str, frames: &[&str]) -> ThreadStack {
        ThreadStack {
            tid,
            name: name.into(),
            frames: frames.iter().map(|s| s.to_string()).collect(),
        }
    }

    #[test]
    fn the_same_stacks_are_one_entry_and_title_ones_come_first() {
        let wait = ["ntdll.dll+0x10", "kernelbase.dll+0x20"];
        let title = [
            "ntdll.dll+0x10",
            "kernelbase.dll+0x20",
            "game.dll+0x4fb0ad0",
            "game.dll+0x2474740",
        ];
        let threads = [
            t(0x10, "mangrove-submit", &wait),
            t(0x11, "", &wait),
            t(0x12, "", &wait),
            t(0x170, "", &title),
        ];
        let text = summarize(&threads, "game.dll");
        let lines: Vec<&str> = text.lines().collect();
        assert!(lines[0].contains("4 threads, 2 different stacks"), "{text}");
        // The one title stack first, though fewer threads share it.
        assert_eq!(lines[1], "  1 thread: 0x170");
        assert_eq!(lines[4], "    #2  game.dll+0x4fb0ad0");
        assert_eq!(
            lines[6],
            "  3 threads: 0x10 \"mangrove-submit\", 0x11, 0x12"
        );
        assert_eq!(lines.len(), 9, "{text}");
    }

    #[test]
    fn without_a_title_module_larger_groups_come_first() {
        let threads = [
            t(1, "", &["a+0x1"]),
            t(2, "", &["b+0x1"]),
            t(3, "", &["b+0x1"]),
        ];
        let text = summarize(&threads, "");
        let lines: Vec<&str> = text.lines().collect();
        assert!(!lines[0].contains("first"), "{text}");
        assert_eq!(lines[1], "  2 threads: 0x2, 0x3");
        assert_eq!(lines[3], "  1 thread: 0x1");
    }

    #[test]
    fn a_thread_without_frames_says_so() {
        let text = summarize(&[t(7, "x", &[])], "game.dll");
        assert!(text.contains("no frames"), "{text}");
    }
}
