//! `MANGROVE_HANG_SPIN=1` (off by default; it needs the hang watchdog,
//! `MANGROVE_HANG_DUMP=1`): when the watchdog fires, the title threads that
//! spin in Series 1.0.2.1's hash probe are read and logged, from inside the
//! process (a debugger attached from outside took the game down).
//!
//! In the freezes at world entry of 3 December (sessions 2117 and 2218),
//! two title threads ran for good in a short loop returning to the title's
//! image +0x31962: a call of +0x50eb750, which looks a pooled object's
//! handle up in a global open-addressed table (groups of 16 control bytes
//! and 16 slots of a 32-bit key and a 32-bit value) and loops until it
//! finds it. Every other thread waited. The probe keeps its state in
//! registers: the key in `ecx`, the groups it loaded in `rdx`, their count
//! less one in `r10d`, the object in `r8`, its probe position in `eax`.
//!
//! [`report`] lists the threads, suspends each just long enough to read its
//! context, resumes it, and for each one in the probe reads the table, the
//! groups the probe walks and the object, and says which of these it is:
//!
//! - **stale groups**: the probe walks an array the table no longer uses
//!   (the table grew or was moved after the probe loaded it);
//! - **cleared**: the array it walks holds no key;
//! - **generation**: the object's pool slot is in the table under another
//!   generation (the object was replaced between the table's fill and the
//!   lookup);
//! - **absent**: the slot is not in the table at all.
//!
//! `MANGROVE_HANG_SPIN_DIR=<folder>` also writes the arrays and the report
//! there. Each report is logged at most [`MAX_REPORTS`] times a run.

/// Where one build keeps the probe and what it reads, as image offsets.
/// Offsets add to the base with wrapping, so a test can lay out its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    /// The probe function, `[start, end)`.
    pub probe: (u64, u64),
    /// The probe's one call: `call rel32` (5 bytes).
    pub call_site: u64,
    /// The probe's load of the table's capacity: `mov r10d, [rip+disp32]`.
    pub capacity_load: u64,
    /// The table: capacity in groups at +0x48, keys at +0x4c, groups at +0x50.
    pub table: u64,
    /// The pools, eight bytes a pool type (the object's byte at +0x30): a
    /// pool has its base at +0, its element size at +8, generation words
    /// at +0x28.
    pub pools: u64,
    /// The lookups' outstanding count, which the table's clear waits on,
    /// and its event's handle at +8.
    pub counter: u64,
    /// The fill's list: end at +0, begin at +0x10, 32-byte records with the
    /// object at +0.
    pub fill: u64,
}

/// Series 1.0.2.1 (b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93).
pub const SERIES_1_0_2_1: Layout = Layout {
    probe: (0x50e_b750, 0x50e_bac1),
    call_site: 0x3_195d,
    capacity_load: 0x50e_b7b1,
    table: 0x876_fc00,
    pools: 0xabb_e7c0,
    counter: 0x8d7_a9b0,
    fill: 0x957_f170,
};

/// Reports a run at most.
pub const MAX_REPORTS: u32 = 2;

/// A group: 16 control bytes, then 16 slots of a key and a value.
pub const GROUP: usize = 144;

/// The arrays read at most (bytes).
#[cfg_attr(not(windows), allow(dead_code))]
const MAX_ARRAY: usize = 32 << 20;

/// Whether `code` (read at `layout.call_site` and `layout.capacity_load`)
/// is the build's: the call of the probe, and the probe's load of the
/// table's capacity.
pub fn layout_matches(layout: &Layout, call: &[u8], load: &[u8]) -> bool {
    let (Some(&[0xe8, a, b, c, d]), Some(&[0x44, 0x8b, 0x15, e, f, g, h])) =
        (call.get(..5), load.get(..7))
    else {
        return false;
    };
    let call_to = layout
        .call_site
        .wrapping_add(5)
        .wrapping_add(i32::from_le_bytes([a, b, c, d]) as i64 as u64);
    let load_from = layout
        .capacity_load
        .wrapping_add(7)
        .wrapping_add(i32::from_le_bytes([e, f, g, h]) as i64 as u64);
    call_to == layout.probe.0 && load_from == layout.table.wrapping_add(0x48)
}

/// The key the title makes for an object: its pool type, its slot in the
/// pool and the slot's generation word.
pub fn key_of(pool: u8, slot: u64, generation_word: u32) -> u32 {
    (u32::from(pool & 0x1f) << 17)
        | (slot as u32 & 0x1_ffff)
        | ((generation_word << 5) & 0xffc0_0000)
}

/// The key's hash (murmur3's finalizer): its low seven bits are the control
/// byte, the rest its first group.
pub fn hash(key: u32) -> u32 {
    let mut x = key;
    x ^= x >> 16;
    x = x.wrapping_mul(0x85eb_ca6b);
    x ^= x >> 13;
    x = x.wrapping_mul(0xc2b2_ae35);
    x ^ (x >> 16)
}

/// A slot of the table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found {
    pub group: usize,
    pub slot: usize,
    pub key: u32,
    pub value: u32,
}

/// What an array of groups holds for a key.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Scan {
    /// Full slots.
    pub full: usize,
    /// The key itself.
    pub exact: Vec<Found>,
    /// The key's pool type and slot under another generation.
    pub same_slot: Vec<Found>,
}

/// Looks through `groups` (whole groups) for `key`.
pub fn scan(groups: &[u8], key: u32) -> Scan {
    let mut out = Scan::default();
    for (g, group) in groups.as_chunks::<GROUP>().0.iter().enumerate() {
        for i in 0..16 {
            if group[i] & 0x80 != 0 {
                continue;
            }
            out.full += 1;
            let at = 16 + 8 * i;
            let k = u32::from_le_bytes(group[at..at + 4].try_into().unwrap_or_default());
            let value = u32::from_le_bytes(group[at + 4..at + 8].try_into().unwrap_or_default());
            let found = Found {
                group: g,
                slot: i,
                key: k,
                value,
            };
            if k == key {
                out.exact.push(found);
            } else if k & 0x3f_ffff == key & 0x3f_ffff {
                out.same_slot.push(found);
            }
        }
    }
    out
}

/// The table's own fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Table {
    pub capacity: u32,
    pub count: u32,
    pub groups: u64,
}

impl Table {
    /// From the table's bytes at +0x48.
    pub fn from_bytes(at_48: &[u8]) -> Option<Table> {
        Some(Table {
            capacity: u32::from_le_bytes(at_48.get(0..4)?.try_into().ok()?),
            count: u32::from_le_bytes(at_48.get(4..8)?.try_into().ok()?),
            groups: u64::from_le_bytes(at_48.get(8..16)?.try_into().ok()?),
        })
    }
}

/// Why a probe does not end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// It walks an array the table no longer uses.
    Stale {
        walked: u64,
        groups: u32,
        now: u64,
        now_groups: u32,
    },
    /// The array it walks holds no key.
    Cleared,
    /// The slot is there under other generations.
    Generation(Vec<u32>),
    /// The slot is not there.
    Absent,
    /// The key is there: the probe should end (read again).
    Present,
    /// The array it walks could not be read.
    Unreadable,
}

impl std::fmt::Display for Verdict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Verdict::Stale {
                walked,
                groups,
                now,
                now_groups,
            } => write!(
                f,
                "stale groups: the probe walks {walked:#x} ({groups} groups), the table now {now:#x} ({now_groups} groups)"
            ),
            Verdict::Cleared => f.write_str("cleared: the array it walks holds no key"),
            Verdict::Generation(g) => write!(
                f,
                "generation: the slot is in the table under generation {g:?}"
            ),
            Verdict::Absent => f.write_str("absent: the slot is not in the table"),
            Verdict::Present => {
                f.write_str("the key is in the array it walks (the probe should end)")
            }
            Verdict::Unreadable => f.write_str("the array it walks could not be read"),
        }
    }
}

/// The verdict for a probe of `key` walking `walked_at` (`groups` of them),
/// given the table now and what the walked array holds.
pub fn verdict(
    walked_at: u64,
    groups: u32,
    table: Option<Table>,
    walked: Option<&Scan>,
) -> Verdict {
    if let Some(t) = table
        && (t.groups != walked_at || t.capacity != groups)
    {
        return Verdict::Stale {
            walked: walked_at,
            groups,
            now: t.groups,
            now_groups: t.capacity,
        };
    }
    let Some(s) = walked else {
        return Verdict::Unreadable;
    };
    if !s.exact.is_empty() {
        Verdict::Present
    } else if s.full == 0 {
        Verdict::Cleared
    } else if !s.same_slot.is_empty() {
        Verdict::Generation(s.same_slot.iter().map(|f| f.key >> 22).collect())
    } else {
        Verdict::Absent
    }
}

#[cfg(windows)]
pub use capture::{arm, report, sample_threads, thread_name};

#[cfg(windows)]
mod capture {
    use std::fmt::Write as _;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, Ordering};

    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        CONTEXT, CONTEXT_FULL_AMD64, GetThreadContext, ReadProcessMemory,
    };
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, TH32CS_SNAPTHREAD, THREADENTRY32, Thread32First, Thread32Next,
    };
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, GetThreadDescription,
        OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION,
        THREAD_SUSPEND_RESUME,
    };

    use super::{
        GROUP, Layout, MAX_ARRAY, MAX_REPORTS, Table, hash, key_of, layout_matches, scan, verdict,
    };

    static ARMED: OnceLock<(usize, Layout)> = OnceLock::new();
    static REPORTS: AtomicU32 = AtomicU32::new(0);

    /// Arms [`report`] for the image at `base` if its code is the
    /// layout's build; false (and nothing armed) if not.
    pub fn arm(base: usize, layout: Layout) -> bool {
        let call = read(base as u64 + layout.call_site, 5);
        let load = read(base as u64 + layout.capacity_load, 7);
        let ok = match (call, load) {
            (Some(c), Some(l)) => layout_matches(&layout, &c, &l),
            _ => false,
        };
        ok && arm_unchecked(base, layout)
    }

    /// Arms without looking at the code (tests).
    pub(crate) fn arm_unchecked(base: usize, layout: Layout) -> bool {
        ARMED.set((base, layout)).is_ok() || ARMED.get() == Some(&(base, layout))
    }

    /// Reads our own memory, `None` where it cannot be read.
    pub(crate) fn read(at: u64, len: usize) -> Option<Vec<u8>> {
        if at == 0 || len == 0 {
            return None;
        }
        let mut buf = vec![0u8; len];
        let mut done = 0usize;
        // SAFETY: the system copies into our buffer of `len` bytes and fails
        // on memory it cannot read.
        let ok = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                at as *const _,
                buf.as_mut_ptr().cast(),
                len,
                &mut done,
            )
        };
        (ok != 0 && done == len).then_some(buf)
    }

    #[repr(C, align(16))]
    struct Aligned(CONTEXT);

    /// A thread's registers as the capture reads them.
    #[derive(Clone, Copy, Debug, Default)]
    pub(crate) struct Regs {
        pub(crate) tid: u32,
        pub(crate) rip: u64,
        pub(crate) rax: u64,
        pub(crate) rbx: u64,
        pub(crate) rcx: u64,
        pub(crate) rdx: u64,
        pub(crate) rsi: u64,
        pub(crate) rdi: u64,
        pub(crate) rbp: u64,
        pub(crate) rsp: u64,
        pub(crate) r8: u64,
        pub(crate) r9: u64,
        pub(crate) r10: u64,
        pub(crate) r11: u64,
        pub(crate) r12: u64,
        pub(crate) r13: u64,
        pub(crate) r14: u64,
        pub(crate) r15: u64,
        pub(crate) xmm0_low: u64,
    }

    /// Every other thread's registers. Each thread is suspended only to
    /// read its context: nothing allocates or takes a lock meanwhile (it
    /// may hold the heap's).
    pub(crate) fn threads() -> Vec<Regs> {
        let mut ids: Vec<u32> = Vec::with_capacity(4096);
        // SAFETY: plain queries and a snapshot of this process's threads.
        let (me, process, snapshot) = unsafe {
            (
                GetCurrentThreadId(),
                GetCurrentProcessId(),
                CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0),
            )
        };
        if snapshot == INVALID_HANDLE_VALUE {
            return Vec::new();
        }
        // SAFETY: zeroed is a valid THREADENTRY32; its size is set before use.
        let mut entry: THREADENTRY32 = unsafe { std::mem::zeroed() };
        entry.dwSize = size_of::<THREADENTRY32>() as u32;
        // SAFETY: `snapshot` is open; `entry` is sized.
        let mut more = unsafe { Thread32First(snapshot, &mut entry) } != 0;
        while more && ids.len() < ids.capacity() {
            if entry.th32OwnerProcessID == process && entry.th32ThreadID != me {
                ids.push(entry.th32ThreadID);
            }
            // SAFETY: as above.
            more = unsafe { Thread32Next(snapshot, &mut entry) } != 0;
        }
        // SAFETY: we opened it.
        unsafe { CloseHandle(snapshot) };
        let mut out: Vec<Regs> = Vec::with_capacity(ids.len());
        // SAFETY: zeroed is a valid CONTEXT.
        let mut context = Box::new(Aligned(unsafe { std::mem::zeroed() }));
        for id in ids {
            // SAFETY: opens a thread of our own process.
            let thread = unsafe {
                OpenThread(
                    THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION,
                    0,
                    id,
                )
            };
            if thread.is_null() {
                continue;
            }
            context.0.ContextFlags = CONTEXT_FULL_AMD64;
            // SAFETY: a thread of this process that is not this one; it is
            // resumed right after its context is read, with nothing in
            // between that allocates or locks.
            let got = unsafe {
                if SuspendThread(thread) == u32::MAX {
                    false
                } else {
                    let ok = GetThreadContext(thread, &mut context.0) != 0;
                    ResumeThread(thread);
                    ok
                }
            };
            // SAFETY: we opened it.
            unsafe { CloseHandle(thread) };
            if !got {
                continue;
            }
            let c = &context.0;
            // SAFETY: the XMM registers of a full context (CONTEXT_FULL has
            // the floating point part).
            let xmm0_low = unsafe { c.Anonymous.Anonymous.Xmm0.Low };
            if out.len() < out.capacity() {
                out.push(Regs {
                    tid: id,
                    rip: c.Rip,
                    rax: c.Rax,
                    rbx: c.Rbx,
                    rcx: c.Rcx,
                    rdx: c.Rdx,
                    rsi: c.Rsi,
                    rdi: c.Rdi,
                    rbp: c.Rbp,
                    rsp: c.Rsp,
                    r8: c.R8,
                    r9: c.R9,
                    r10: c.R10,
                    r11: c.R11,
                    r12: c.R12,
                    r13: c.R13,
                    r14: c.R14,
                    r15: c.R15,
                    xmm0_low,
                });
            }
        }
        out
    }

    /// Every other thread's id and instruction pointer, each thread
    /// stopped just long enough to read it (`MANGROVE_WAIT_SITES=spin`).
    pub fn sample_threads() -> Vec<(u32, u64)> {
        threads().into_iter().map(|r| (r.tid, r.rip)).collect()
    }

    /// The description of thread `tid`, empty where it has none.
    pub fn thread_name(tid: u32) -> String {
        name_of(tid)
    }

    fn name_of(tid: u32) -> String {
        // SAFETY: opens and closes a thread of ours; the description is
        // freed with LocalFree as the call asks.
        unsafe {
            let handle = OpenThread(THREAD_QUERY_INFORMATION, 0, tid);
            if handle.is_null() {
                return String::new();
            }
            let mut name: *mut u16 = std::ptr::null_mut();
            let hr = GetThreadDescription(handle, &mut name);
            CloseHandle(handle);
            if hr < 0 || name.is_null() {
                return String::new();
            }
            let len = (0..256).take_while(|&i| *name.add(i) != 0).count();
            let out = String::from_utf16_lossy(std::slice::from_raw_parts(name, len));
            windows_sys::Win32::Foundation::LocalFree(name.cast());
            out
        }
    }

    fn u32_at(b: &[u8], o: usize) -> Option<u32> {
        Some(u32::from_le_bytes(b.get(o..o + 4)?.try_into().ok()?))
    }

    fn u64_at(b: &[u8], o: usize) -> Option<u64> {
        Some(u64::from_le_bytes(b.get(o..o + 8)?.try_into().ok()?))
    }

    /// One probe thread's report; the arrays read, for the dump folder.
    pub(crate) fn probe_report(
        base: u64,
        layout: &Layout,
        r: &Regs,
        fill: Option<&[u8]>,
    ) -> (String, Option<Vec<u8>>) {
        let mut s = String::new();
        let key = r.rcx as u32;
        let groups_at = r.rdx;
        let ngroups = (r.r10 as u32).wrapping_add(1);
        let h = hash(key);
        let _ = write!(
            s,
            "  thread {:#x} ({}) at +{:#x}: key {key:#x} (pool {} slot {} generation {}; control byte {:#04x}, first group {}), \
             probe at group {}, h2 in xmm0 {:#04x}\n    registers: rax {:#x} rbx {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x} rbp {:#x} \
             rsp {:#x} r8 {:#x} r9 {:#x} r10 {:#x} r11 {:#x} r12 {:#x} r13 {:#x} r14 {:#x} r15 {:#x}",
            r.tid,
            name_of(r.tid),
            r.rip.wrapping_sub(base),
            (key >> 17) & 0x1f,
            key & 0x1_ffff,
            key >> 22,
            h & 0x7f,
            (h >> 7) & ngroups.wrapping_sub(1),
            r.rax as u32,
            r.xmm0_low & 0xff,
            r.rax,
            r.rbx,
            r.rcx,
            r.rdx,
            r.rsi,
            r.rdi,
            r.rbp,
            r.rsp,
            r.r8,
            r.r9,
            r.r10,
            r.r11,
            r.r12,
            r.r13,
            r.r14,
            r.r15
        );
        // The object the key was made from, and its key made again now.
        if let Some(object) = read(r.r8, 0x120) {
            let pool_type = object[0x30];
            let _ = write!(s, "\n    object {:#x}: pool type {pool_type}", r.r8);
            let pool = read(
                base.wrapping_add(layout.pools)
                    .wrapping_add(8 * u64::from(pool_type)),
                8,
            )
            .and_then(|b| u64_at(&b, 0))
            .unwrap_or(0);
            if let Some(p) = read(pool, 0x30) {
                let (pbase, size, gens) = (
                    u64_at(&p, 0).unwrap_or(0),
                    u32_at(&p, 8).unwrap_or(0),
                    u64_at(&p, 0x28).unwrap_or(0),
                );
                if size != 0 && r.r8 >= pbase {
                    let slot = (r.r8 - pbase) / u64::from(size);
                    if let Some(word) =
                        read(gens.wrapping_add(4 * slot), 4).and_then(|b| u32_at(&b, 0))
                    {
                        let now = key_of(pool_type, slot, word);
                        let _ = write!(
                            s,
                            ", pool {pool:#x} (base {pbase:#x}, {size} bytes an element), slot {slot}, generation word {word:#x}: \
                             its key now {now:#x}{}",
                            if now == key {
                                " (the probe's)"
                            } else {
                                " (not the probe's)"
                            }
                        );
                    }
                }
            }
            let _ = write!(s, "\n    object bytes: {}", hex(&object));
        } else {
            let _ = write!(s, "\n    object {:#x}: unreadable", r.r8);
        }
        if let Some(fill) = fill {
            let listed = fill
                .as_chunks::<0x20>()
                .0
                .iter()
                .any(|rec| u64_at(rec, 0) == Some(r.r8));
            let _ = write!(
                s,
                "\n    object {} the fill list",
                if listed { "in" } else { "not in" }
            );
        }
        if let Some(stack) = read(r.rsp, 0x100) {
            let _ = write!(s, "\n    stack at rsp: {}", hex(&stack));
        }
        let table = read(base.wrapping_add(layout.table).wrapping_add(0x48), 16)
            .and_then(|b| Table::from_bytes(&b));
        let walked = (ngroups as usize)
            .checked_mul(GROUP)
            .filter(|&n| n > 0 && n <= MAX_ARRAY)
            .and_then(|n| read(groups_at, n));
        let found = walked.as_deref().map(|w| scan(w, key));
        if let Some(f) = &found {
            let _ = write!(
                s,
                "\n    walked array {groups_at:#x}: {ngroups} groups, {} keys",
                f.full
            );
            for x in f.exact.iter().chain(&f.same_slot).take(8) {
                let _ = write!(
                    s,
                    "; group {} slot {}: key {:#x} value {:#x}",
                    x.group, x.slot, x.key, x.value
                );
            }
        }
        if let Some(t) = table
            && (t.groups != groups_at || t.capacity != ngroups)
            && let Some(now) = (t.capacity as usize)
                .checked_mul(GROUP)
                .filter(|&n| n > 0 && n <= MAX_ARRAY)
                .and_then(|n| read(t.groups, n))
        {
            let f = scan(&now, key);
            let _ = write!(
                s,
                "\n    the table's array now {:#x}: {} groups, {} keys",
                t.groups, t.capacity, f.full
            );
            for x in f.exact.iter().chain(&f.same_slot).take(8) {
                let _ = write!(
                    s,
                    "; group {} slot {}: key {:#x} value {:#x}",
                    x.group, x.slot, x.key, x.value
                );
            }
        }
        let v = verdict(groups_at, ngroups, table, found.as_ref());
        let _ = write!(s, "\n    verdict: {v}");
        (s, walked)
    }

    fn hex(b: &[u8]) -> String {
        b.iter()
            .fold(String::with_capacity(b.len() * 2), |mut s, x| {
                let _ = write!(s, "{x:02x}");
                s
            })
    }

    /// The capture: logs the probe threads and the table (see the module).
    /// For the hang watchdog's reporters (`mangrove_gpu::add_hang_reporter`).
    pub fn report() {
        let Some(&(base, layout)) = ARMED.get() else {
            return;
        };
        let n = REPORTS.fetch_add(1, Ordering::Relaxed);
        if n >= MAX_REPORTS {
            return;
        }
        let (text, arrays) = capture(base as u64, &layout);
        tracing::error!("{text}");
        eprintln!("{text}");
        if let Some(dir) = std::env::var_os("MANGROVE_HANG_SPIN_DIR") {
            let dir = std::path::PathBuf::from(dir);
            let _ = std::fs::create_dir_all(&dir);
            let _ = std::fs::write(dir.join(format!("hang-spin-{n}.txt")), &text);
            for (name, bytes) in arrays {
                let _ = std::fs::write(dir.join(format!("hang-spin-{n}-{name}.bin")), bytes);
            }
        }
    }

    /// The report's text and the arrays it read (name, bytes).
    pub(crate) fn capture(base: u64, layout: &Layout) -> (String, Vec<(String, Vec<u8>)>) {
        let regs = threads();
        let (lo, hi) = (
            base.wrapping_add(layout.probe.0),
            base.wrapping_add(layout.probe.1),
        );
        let caller = base.wrapping_add(layout.call_site).wrapping_add(5);
        let mut text = format!(
            "hang spin (MANGROVE_HANG_SPIN): {} threads read; the probe at {lo:#x}-{hi:#x}, its caller returns to {caller:#x}",
            regs.len()
        );
        let mut arrays = Vec::new();
        if let Some(t) = read(base.wrapping_add(layout.table), 0xd0) {
            let tb = Table::from_bytes(&t[0x48..]);
            if let Some(tb) = tb {
                let _ = write!(
                    text,
                    "\n  table: {} groups, {} keys, groups at {:#x}",
                    tb.capacity, tb.count, tb.groups
                );
            }
            let _ = write!(text, "\n  table bytes: {}", hex(&t));
        }
        if let Some(c) = read(base.wrapping_add(layout.counter), 16) {
            let _ = write!(
                text,
                "\n  lookups outstanding (the clear waits for them): {:#x}, their event {:#x}",
                u32_at(&c, 0).unwrap_or(0),
                u64_at(&c, 8).unwrap_or(0)
            );
        }
        let fill = read(base.wrapping_add(layout.fill), 0x18).and_then(|f| {
            let (end, begin) = (u64_at(&f, 0)?, u64_at(&f, 0x10)?);
            let len = end.checked_sub(begin)? as usize;
            let _ = write!(
                text,
                "\n  fill list {begin:#x}-{end:#x}: {} records",
                len / 0x20
            );
            (len > 0 && len <= MAX_ARRAY)
                .then(|| read(begin, len))
                .flatten()
        });
        let mut probing = 0;
        let mut title = Vec::new();
        for r in &regs {
            let in_probe = (lo..hi).contains(&r.rip);
            // A thread whose stack holds the probe's caller is in the probe
            // or in something it calls.
            let called = !in_probe
                && read(r.rsp, 0x400).is_some_and(|st| {
                    st.as_chunks::<8>()
                        .0
                        .iter()
                        .any(|q| u64::from_le_bytes(*q) == caller)
                });
            if in_probe || called {
                probing += 1;
                let (s, walked) = probe_report(base, layout, r, fill.as_deref());
                text.push('\n');
                text += &s;
                if called {
                    text += "\n    (its rip is outside the probe, with the probe's caller on its stack: the registers may not be the probe's)";
                }
                if let Some(w) = walked {
                    arrays.push((format!("walked-{:x}", r.tid), w));
                }
            } else if crate::threads::in_title_image(r.rip as usize) {
                title.push(r);
            }
        }
        if probing == 0 {
            let _ = write!(text, "\n  no thread in the probe");
        }
        // Where the other threads in title code are.
        for r in title {
            let _ = write!(
                text,
                "\n  thread {:#x} ({}) in title code at +{:#x}",
                r.tid,
                name_of(r.tid),
                r.rip.wrapping_sub(base)
            );
        }
        (text, arrays)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_series_layout_is_told_by_its_call_and_load() {
        let l = SERIES_1_0_2_1;
        // call +0x50eb750 from +0x3195d; mov r10d, [rip + 0x3684490] at +0x50eb7b1.
        let call = [0xe8, 0xee, 0x9d, 0x0b, 0x05];
        let load = [0x44, 0x8b, 0x15, 0x90, 0x44, 0x68, 0x03];
        assert!(layout_matches(&l, &call, &load));
        assert!(!layout_matches(&l, &[0xe8, 0, 0, 0, 0], &load));
        assert!(!layout_matches(&l, &call, &[0x44, 0x8b, 0x15, 0, 0, 0, 0]));
        assert!(!layout_matches(&l, &call[..4], &load));
    }

    #[test]
    fn keys_are_made_as_the_title_makes_them() {
        // pool 12, slot 3, generation word 7 << 17: generation 7 in the top ten bits.
        assert_eq!(key_of(12, 3, 7 << 17), (12 << 17) | 3 | (7 << 22));
        assert_eq!(key_of(0x2c, 0x2_0003, 0), (12 << 17) | 3);
        // The hash's known value: 0 stays 0, and it mixes.
        assert_eq!(hash(0), 0);
        assert_ne!(hash(1), 1);
    }

    fn groups(entries: &[(usize, usize, u32, u32)], n: usize) -> Vec<u8> {
        let mut g = vec![0u8; n * GROUP];
        for k in 0..n {
            g[k * GROUP..k * GROUP + 16].fill(0x80);
        }
        for &(group, slot, key, value) in entries {
            g[group * GROUP + slot] = (hash(key) & 0x7f) as u8;
            let at = group * GROUP + 16 + 8 * slot;
            g[at..at + 4].copy_from_slice(&key.to_le_bytes());
            g[at + 4..at + 8].copy_from_slice(&value.to_le_bytes());
        }
        g
    }

    #[test]
    fn verdicts_tell_the_four_cases() {
        let key = key_of(12, 3, 7 << 17);
        let older = key_of(12, 3, 6 << 17);
        let other = key_of(12, 4, 7 << 17);
        let t = Table {
            capacity: 4,
            count: 1,
            groups: 0x1000,
        };
        let s = scan(&groups(&[(1, 5, older, 42)], 4), key);
        assert_eq!(s.full, 1);
        assert_eq!(
            verdict(0x1000, 4, Some(t), Some(&s)),
            Verdict::Generation(vec![6])
        );
        let s = scan(&groups(&[(2, 0, other, 1)], 4), key);
        assert_eq!(verdict(0x1000, 4, Some(t), Some(&s)), Verdict::Absent);
        let s = scan(&groups(&[], 4), key);
        assert_eq!(verdict(0x1000, 4, Some(t), Some(&s)), Verdict::Cleared);
        let s = scan(&groups(&[(0, 9, key, 5)], 4), key);
        assert_eq!(verdict(0x1000, 4, Some(t), Some(&s)), Verdict::Present);
        let grown = Table {
            capacity: 8,
            count: 1,
            groups: 0x2000,
        };
        assert!(matches!(
            verdict(0x1000, 4, Some(grown), Some(&s)),
            Verdict::Stale { now_groups: 8, .. }
        ));
        assert_eq!(verdict(0x1000, 4, Some(t), None), Verdict::Unreadable);
    }

    #[test]
    fn the_table_reads_its_fields() {
        let mut b = [0u8; 16];
        b[0..4].copy_from_slice(&64u32.to_le_bytes());
        b[4..8].copy_from_slice(&9u32.to_le_bytes());
        b[8..16].copy_from_slice(&0x7000_1234u64.to_le_bytes());
        assert_eq!(
            Table::from_bytes(&b),
            Some(Table {
                capacity: 64,
                count: 9,
                groups: 0x7000_1234
            })
        );
        assert_eq!(Table::from_bytes(&b[..12]), None);
    }

    // A probe loop laid out like the title's (key in ecx, groups in rdx,
    // groups less one in r10d, control byte broadcast in xmm0), ending when
    // it finds the key.
    #[cfg(windows)]
    core::arch::global_asm!(
        ".globl mangrove_test_spin_probe",
        ".globl mangrove_test_spin_probe_end",
        "mangrove_test_spin_probe:",
        "push rbx",
        "mov r10d, 3",
        "movd xmm0, r9d",
        "punpcklbw xmm0, xmm0",
        "punpcklwd xmm0, xmm0",
        "pshufd xmm0, xmm0, 0",
        "xor eax, eax",
        "2:",
        "and eax, r10d",
        "lea rbx, [rax + 8*rax]",
        "shl rbx, 4",
        "movdqu xmm1, xmmword ptr [rdx + rbx]",
        "pcmpeqb xmm1, xmm0",
        "pmovmskb r11d, xmm1",
        "test r11d, r11d",
        "jne 3f",
        "inc eax",
        "jmp 2b",
        "3:",
        "bsf r9d, r11d",
        "add rbx, rdx",
        "cmp dword ptr [rbx + 8*r9 + 0x10], ecx",
        "je 4f",
        "inc eax",
        "jmp 2b",
        "4:",
        "pop rbx",
        "ret",
        "mangrove_test_spin_probe_end:",
        "ret",
    );
    #[cfg(windows)]
    unsafe extern "C" {
        fn mangrove_test_spin_probe(key: u32, groups: *const u8, object: *const u8, h2: u32);
        fn mangrove_test_spin_probe_end();
    }

    /// A thread spinning in a probe laid out like the title's is found,
    /// read and resumed: it ends once the key is put in its table.
    #[cfg(windows)]
    #[test]
    fn a_spinning_probe_is_read_and_left_running() {
        use std::sync::atomic::{AtomicBool, Ordering};

        #[repr(C, align(16))]
        struct Fake {
            table: [u8; 0xd0],
            pools: [u64; 32],
            counter: [u64; 2],
            fill: [u64; 3],
            gens: [u32; 8],
            pool: [u64; 6],
            objects: [u8; 8 * 0x200],
            groups: [u8; 4 * GROUP],
        }
        let key = key_of(12, 3, 7 << 17);
        let h2 = hash(key) & 0x7f;
        let mut fake: Box<Fake> = Box::new(Fake {
            table: [0; 0xd0],
            pools: [0; 32],
            counter: [3, 0],
            fill: [0; 3],
            gens: [0; 8],
            pool: [0; 6],
            objects: [0; 8 * 0x200],
            groups: [0; 4 * GROUP],
        });
        for g in 0..4 {
            fake.groups[g * GROUP..g * GROUP + 16].fill(0x80);
        }
        // The slot under generation 6.
        let older = key_of(12, 3, 6 << 17);
        fake.groups[GROUP + 5] = (hash(older) & 0x7f) as u8;
        fake.groups[GROUP + 16 + 40..GROUP + 16 + 44].copy_from_slice(&older.to_le_bytes());
        fake.gens[3] = 7 << 17;
        fake.objects[3 * 0x200 + 0x30] = 12;
        let base = std::ptr::from_ref::<Fake>(&fake) as u64;
        let groups_at = fake.groups.as_ptr() as u64;
        fake.table[0x48..0x4c].copy_from_slice(&4u32.to_le_bytes());
        fake.table[0x4c..0x50].copy_from_slice(&1u32.to_le_bytes());
        fake.table[0x50..0x58].copy_from_slice(&groups_at.to_le_bytes());
        let objects = fake.objects.as_ptr() as u64;
        fake.pool[0] = objects;
        fake.pool[1] = 0x200;
        fake.pool[5] = fake.gens.as_ptr() as u64;
        fake.pools[12] = fake.pool.as_ptr() as u64;
        let object = objects + 3 * 0x200;
        let at = |p: u64| p.wrapping_sub(base);
        let layout = Layout {
            probe: (
                at(mangrove_test_spin_probe as *const () as u64),
                at(mangrove_test_spin_probe_end as *const () as u64),
            ),
            call_site: 0,
            capacity_load: 0,
            table: 0,
            pools: at(fake.pools.as_ptr() as u64),
            counter: at(fake.counter.as_ptr() as u64),
            fill: at(fake.fill.as_ptr() as u64),
        };
        let done = std::sync::Arc::new(AtomicBool::new(false));
        let d = done.clone();
        let (g, o) = (groups_at as usize, object as usize);
        let spinner = std::thread::spawn(move || {
            // SAFETY: the probe reads the groups and the object, which
            // outlive the thread (joined below).
            unsafe { mangrove_test_spin_probe(key, g as *const u8, o as *const u8, h2) };
            d.store(true, Ordering::SeqCst);
        });
        std::thread::sleep(std::time::Duration::from_millis(300));
        let (text, arrays) = capture::capture(base, &layout);
        eprintln!("{text}");
        assert!(text.contains(&format!("key {key:#x}")), "{text}");
        assert!(text.contains("verdict: generation"), "{text}");
        assert!(text.contains("its key now"), "{text}");
        assert!(text.contains("(the probe's)"), "{text}");
        assert_eq!(arrays.len(), 1, "{text}");
        assert!(!done.load(Ordering::SeqCst));
        // Put the key in: the probe, resumed, finds it and ends.
        let slot = 2;
        let at = 2 * GROUP + 16 + 8 * slot;
        // SAFETY: the spinning thread only reads these bytes.
        unsafe {
            let p = fake.groups.as_mut_ptr();
            std::ptr::write_volatile(p.add(at).cast::<u32>(), key);
            std::ptr::write_volatile(p.add(2 * GROUP + slot), h2 as u8);
        }
        spinner.join().unwrap();
        assert!(done.load(Ordering::SeqCst));
        drop(fake);
    }
}
