//! The console CPU's instructions Rosetta lacks, made code it runs (Mac
//! port; `TARPON_PATCH_AMD`, off unless asked for).
//!
//! The title was built for Zen 2. `crash.rs` emulates what other CPUs lack
//! in an exception handler, about a microsecond each on Windows. Under
//! Rosetta and Wine an exception costs the thread tens of microseconds, and
//! more with several threads taking them at once: Rosetta has one thread
//! for all of them, on which every guard fault of the process waits too.
//! In Grand Theft Auto VI's world that was some 970 a frame: 436 `monitorx`
//! and 436 `mwaitx` of its fence waits, 55 `clzero` loops and 39 `insertq`.
//!
//! [`patch`] looks through the executable sections of the mapped image for
//! them and puts other code in their place:
//!
//! - `clzero` loops of a line a pass (`clzero; add rax, 0x40; cmp rax,
//!   limit; jb`, a command list's state reset): a jump to the same loop
//!   with four 128-bit stores of zero to the line `rax` is in. Every
//!   register and the flags end as the loop's last pass leaves them.
//! - The fence wait's `monitorx`: a NOP. Its `mwaitx` (on the console: sleep
//!   until the fence's line is written or the timeout in `ebx` has passed;
//!   it may always return early, and the loop looks at the value again and
//!   steps its own back-off): a jump to a call of [`wait`], which returns
//!   once the fence's value is another, or after `TARPON_MWAITX_US`
//!   microseconds (50: about what the two exceptions took, so the loop
//!   keeps the pace its back-off had). The instructions around it that set
//!   `ecx` and `eax` run again after the call, every other register the
//!   call may change is saved around it, and the next instruction loads
//!   `rdx` and compares: the state is the original's.
//! - SSE4a's `insertq` with immediate fields: a jump to the field masked,
//!   shifted and put in with SSE2, in a register saved around it.
//!
//! The bytes are looked for, not decoded instructions, so a match inside
//! another instruction's bytes is possible: nothing of a kind is patched
//! unless the number found is the one counted in the supported build. The
//! image is looked through as it is mapped, after the patches that copy
//! code into trampolines of their own (`masked`, `wide`: a site one of them
//! rewrote no longer has the bytes, the count is short and the kind is left
//! to the exception handler, which also takes what they copied).
//!
//! After ZebeastSantaCruz83142069's 976fd787c (#831), whose
//! wait slept without looking at the fence and saved no registers.

// What finds the sites and builds the trampolines is tested on every host;
// only a Windows build patches with it.
#![cfg_attr(not(windows), allow(dead_code))]

/// A `clzero` loop: its 12 bytes, and the register it compares `rax` with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ZeroLoop {
    /// `cmp rax, limit`.
    compare: [u8; 3],
}

/// The loops of the supported build ([`ZeroLoop`]).
const ZERO_LOOPS: usize = 6;

const ZERO_LOOP: usize = 12;

const CLZERO: [u8; 3] = [0x0f, 0x01, 0xfc];

fn zero_loop(code: &[u8]) -> Option<ZeroLoop> {
    let &[
        0x0f,
        0x01,
        0xfc,
        0x48,
        0x83,
        0xc0,
        0x40,
        rex @ (0x48 | 0x4c),
        0x39,
        modrm,
        0x72,
        0xf4,
    ] = code.get(..ZERO_LOOP)?
    else {
        return None;
    };
    // `cmp rax, limit`, the limit no register the trampoline uses (rax, rcx,
    // rsp).
    let limit = (modrm >> 3) & 7 | (rex & 4) << 1;
    (modrm & 0xc7 == 0xc0 && !matches!(limit, 0 | 1 | 4)).then_some(ZeroLoop {
        compare: [rex, 0x39, modrm],
    })
}

/// What stands for the loop at `site`, its first byte at `at`.
fn zero_trampoline(s: &ZeroLoop, site: u64, at: u64) -> Option<Vec<u8>> {
    let mut c: Vec<u8> = Vec::new();
    // lea rsp, [rsp - 32]; mov [rsp + 16], rcx; movups [rsp], xmm0; xorps xmm0, xmm0
    c.extend([0x48, 0x8d, 0x64, 0x24, 0xe0]);
    c.extend([0x48, 0x89, 0x4c, 0x24, 0x10]);
    c.extend([0x0f, 0x11, 0x04, 0x24]);
    c.extend([0x0f, 0x57, 0xc0]);
    let top = c.len();
    // mov rcx, rax; and rcx, -64; movaps [rcx], xmm0; ... + 16, 32, 48
    c.extend([0x48, 0x89, 0xc1]);
    c.extend([0x48, 0x83, 0xe1, 0xc0]);
    c.extend([0x0f, 0x29, 0x01]);
    for d in [0x10, 0x20, 0x30] {
        c.extend([0x0f, 0x29, 0x41, d]);
    }
    // add rax, 0x40; cmp rax, limit; jb top
    c.extend([0x48, 0x83, 0xc0, 0x40]);
    c.extend(s.compare);
    let rel = top as i64 - (c.len() as i64 + 2);
    c.extend([0x72, i8::try_from(rel).ok()? as u8]);
    // movups xmm0, [rsp]; mov rcx, [rsp + 16]; lea rsp, [rsp + 32] (no flags)
    c.extend([0x0f, 0x10, 0x04, 0x24]);
    c.extend([0x48, 0x8b, 0x4c, 0x24, 0x10]);
    c.extend([0x48, 0x8d, 0x64, 0x24, 0x20]);
    jump_back(&mut c, site + ZERO_LOOP as u64, at)?;
    Some(c)
}

/// `jmp to`, at the end of `c`, whose first byte is at `at`.
fn jump_back(c: &mut Vec<u8>, to: u64, at: u64) -> Option<()> {
    let rel = to as i64 - (at as i64 + c.len() as i64 + 5);
    c.push(0xe9);
    c.extend(i32::try_from(rel).ok()?.to_le_bytes());
    Some(())
}

/// The title's fence waits: `mov ecx, 2; xor eax, eax; mwaitx; mov rdx,
/// [rdi]; cmp rdx, -1`. The first [`WAIT_LEN`] bytes are replaced; the two
/// instructions behind them are what makes `rdx` and the flags the
/// trampoline's to change.
const WAIT: [u8; 17] = [
    0xb9, 2, 0, 0, 0, 0x31, 0xc0, 0x0f, 0x01, 0xfb, 0x48, 0x8b, 0x17, 0x48, 0x83, 0xfa, 0xff,
];
/// `mov ecx, 2; xor eax, eax; mwaitx`.
const WAIT_LEN: usize = 10;
/// The waits of the supported build, each with a `monitorx` before it:
/// `xor ecx, ecx; xor edx, edx; monitorx; mov rdx, [rdi]`.
const WAITS: usize = 2;
const MONITOR: [u8; 10] = [0x31, 0xc9, 0x31, 0xd2, 0x0f, 0x01, 0xfa, 0x48, 0x8b, 0x17];
const MONITOR_AT: usize = 4;

/// What stands for `mov ecx, 2; xor eax, eax; mwaitx` at `site`: a call of
/// `wait` with the fence's address (`rdi`), the two instructions, and a
/// jump back to the load behind them. `r8` to `r11` and `xmm0` to `xmm5`,
/// which the call may change, are saved around it, on a stack aligned for
/// it; `rax` and `rcx` are set by the two instructions, which also leave
/// the flags as they did before the `mwaitx` (it changes none).
fn wait_trampoline(wait: u64, site: u64, at: u64) -> Option<Vec<u8>> {
    let mut c: Vec<u8> = Vec::new();
    // push r8; push r9; push r10; push r11; push rbp; mov rbp, rsp
    c.extend([0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53, 0x55]);
    c.extend([0x48, 0x89, 0xe5]);
    // and rsp, -16; sub rsp, 0x80
    c.extend([0x48, 0x83, 0xe4, 0xf0]);
    c.extend([0x48, 0x81, 0xec, 0x80, 0, 0, 0]);
    // movups [rsp + 0x20 + 16 n], xmm n
    for n in 0..6u8 {
        c.extend([0x0f, 0x11, 0x44 | n << 3, 0x24, 0x20 + 0x10 * n]);
    }
    // mov rcx, rdi; mov rax, wait; call rax
    c.extend([0x48, 0x89, 0xf9]);
    c.extend([0x48, 0xb8]);
    c.extend(wait.to_le_bytes());
    c.extend([0xff, 0xd0]);
    for n in 0..6u8 {
        c.extend([0x0f, 0x10, 0x44 | n << 3, 0x24, 0x20 + 0x10 * n]);
    }
    // mov rsp, rbp; pop rbp; pop r11; pop r10; pop r9; pop r8
    c.extend([0x48, 0x89, 0xec]);
    c.extend([0x5d, 0x41, 0x5b, 0x41, 0x5a, 0x41, 0x59, 0x41, 0x58]);
    // mov ecx, 2; xor eax, eax
    c.extend(&WAIT[..7]);
    jump_back(&mut c, site + WAIT_LEN as u64, at)?;
    Some(c)
}

/// The patched fence waits of each title thread, for the hang watchdog
/// (`TARPON_HANG_DUMP=1`; nothing is noted otherwise): which fence word a
/// thread waits on, for what value, since when and when it last asked. A
/// wait for a fence value nothing signals shows here as one thread asking
/// for the same value for seconds (the freeze of 13 Dec: every title thread
/// in a kernel wait, one of them in this wait's `RtlWaitOnAddress`).
pub struct WaitBook {
    slots: [WaitSlot; WAIT_SLOTS],
}

const WAIT_SLOTS: usize = 64;

struct WaitSlot {
    tid: std::sync::atomic::AtomicU32,
    line: std::sync::atomic::AtomicU64,
    target: std::sync::atomic::AtomicU64,
    first_ms: std::sync::atomic::AtomicU64,
    last_ms: std::sync::atomic::AtomicU64,
}

/// A wait the book holds: the thread, the fence word and the value it
/// waits for, and for how long it has asked for that value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FenceWait {
    pub tid: u32,
    pub line: u64,
    pub target: u64,
    pub waited_ms: u64,
}

impl Default for WaitBook {
    fn default() -> Self {
        Self::new()
    }
}

impl WaitBook {
    pub const fn new() -> WaitBook {
        use std::sync::atomic::{AtomicU32, AtomicU64};
        WaitBook {
            slots: [const {
                WaitSlot {
                    tid: AtomicU32::new(0),
                    line: AtomicU64::new(0),
                    target: AtomicU64::new(0),
                    first_ms: AtomicU64::new(0),
                    last_ms: AtomicU64::new(0),
                }
            }; WAIT_SLOTS],
        }
    }

    /// Thread `tid` (not 0) waits on `line` for `target` at `now_ms`: the
    /// same wait as its last keeps its start. Lock-free; a thread finds its
    /// slot, or takes a free one (none left: not noted).
    pub fn note(&self, tid: u32, line: u64, target: u64, now_ms: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed, Release};
        let slot = self
            .slots
            .iter()
            .find(|s| s.tid.load(Acquire) == tid)
            .or_else(|| {
                self.slots
                    .iter()
                    .find(|s| s.tid.compare_exchange(0, tid, AcqRel, Acquire).is_ok())
            });
        let Some(slot) = slot else {
            return;
        };
        // Only `tid` writes its slot from here on.
        if slot.line.load(Relaxed) != line || slot.target.load(Relaxed) != target {
            slot.line.store(line, Relaxed);
            slot.target.store(target, Relaxed);
            slot.first_ms.store(now_ms, Relaxed);
        }
        slot.last_ms.store(now_ms, Release);
    }

    /// The waits asked for within `recent_ms` of `now_ms`, longest first.
    pub fn waiting(&self, now_ms: u64, recent_ms: u64) -> Vec<FenceWait> {
        use std::sync::atomic::Ordering::{Acquire, Relaxed};
        let mut out: Vec<FenceWait> = self
            .slots
            .iter()
            .filter_map(|s| {
                let tid = s.tid.load(Acquire);
                let last = s.last_ms.load(Acquire);
                (tid != 0 && now_ms.saturating_sub(last) <= recent_ms).then(|| FenceWait {
                    tid,
                    line: s.line.load(Relaxed),
                    target: s.target.load(Relaxed),
                    waited_ms: now_ms.saturating_sub(s.first_ms.load(Relaxed)),
                })
            })
            .collect();
        out.sort_by(|a, b| b.waited_ms.cmp(&a.waited_ms).then(a.tid.cmp(&b.tid)));
        out
    }
}

/// The process's book of patched fence waits ([`WaitBook`]).
static WAIT_BOOK: WaitBook = WaitBook::new();

/// Whether the waits are noted (`TARPON_HANG_DUMP=1`).
#[cfg(windows)]
fn book_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_HANG_DUMP").is_some_and(|v| v == "1"))
}

/// Milliseconds since the first call (the book's clock).
fn book_ms() -> u64 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_millis() as u64
}

/// The patched fence waits asked for in the last half second, longest
/// first (`TARPON_HANG_DUMP=1`; else none). Without
/// `TARPON_MWAITX_WAKE=1` the title's target is not known: what is noted
/// is the value the thread saw, which it waits to change.
pub fn fence_waits_now() -> Vec<FenceWait> {
    WAIT_BOOK.waiting(book_ms(), 500)
}

/// Waits made, nanoseconds in them, and those the fence's value ended.
#[cfg(windows)]
static WAITED: [std::sync::atomic::AtomicU64; 3] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Since the last call: fence waits made in place of `mwaitx`, the
/// nanoseconds they took, and how many the fence's value ended (the rest
/// ran out their time); for a report line of whoever reports frames.
#[cfg(windows)]
pub fn take_waits() -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        WAITED[0].swap(0, Relaxed),
        WAITED[1].swap(0, Relaxed),
        WAITED[2].swap(0, Relaxed),
    )
}

/// `TARPON_TITLE_WAITS=1` (off by default, counting only): every patched
/// wait is kept with its times for the frame report (tarpon-gpu's
/// `title_waits`), which tells who wrote the value the title waited for and
/// when, relative to the wait.
pub fn title_waits_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_TITLE_WAITS").is_some_and(|v| v == "1"))
}

/// One patched wait of a title thread (one `mwaitx` replacement, or one
/// `Sleep` of the title's poll that a fence write ends early).
#[derive(Clone, Copy, Debug)]
pub struct WaitEvent {
    pub tid: u32,
    /// The word the title polls (0 for a poll's sleep, which names none).
    pub line: u64,
    /// The value it waits for (0 where unknown).
    pub target: u64,
    pub start: std::time::Instant,
    pub end: std::time::Instant,
    /// The wait ended because the value was written (not by its time limit).
    pub woken: bool,
    /// 0: a patched `mwaitx` wait; 1: the poll's sleep.
    pub kind: u8,
}

/// Events kept since the last [`take_wait_events`], and how many were let go
/// of past the cap.
static EVENTS: std::sync::Mutex<(Vec<WaitEvent>, u64)> = std::sync::Mutex::new((Vec::new(), 0));
const EVENTS_MAX: usize = 1 << 16;

fn note_event(e: WaitEvent) {
    let mut g = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    if g.0.len() < EVENTS_MAX {
        g.0.push(e);
    } else {
        g.1 += 1;
    }
}

/// The events since the last call, in the order they ended, and the number
/// dropped past the cap.
pub fn take_wait_events() -> (Vec<WaitEvent>, u64) {
    let mut g = EVENTS.lock().unwrap_or_else(|e| e.into_inner());
    (std::mem::take(&mut g.0), std::mem::take(&mut g.1))
}

#[cfg(windows)]
fn this_thread() -> u32 {
    // SAFETY: plain query of this thread's id.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

/// What a `mwaitx` of the title's fence waits does instead: yields until
/// the value at `line` (the fence's, which the loop tests) is no longer
/// what it is now, or `TARPON_MWAITX_US` microseconds (50; 0: one yield)
/// have passed. The value is first read here, not where the title's
/// `monitorx` was: a write in the few instructions between the title's
/// test and this is waited out to the time limit, as the title's own
/// timeout would end the wait. `TARPON_MWAITX_SLEEP=1` sleeps that long
/// instead, without looking (the wait the patch was ported from).
#[cfg(windows)]
extern "system" fn wait(line: *const u64) {
    use std::sync::OnceLock;
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    type Delay = unsafe extern "system" fn(u8, *const i64) -> i32;
    static HOW: OnceLock<(std::time::Duration, Option<(Delay, i64)>)> = OnceLock::new();
    let (limit, sleep) = HOW.get_or_init(|| {
        let us: u64 = std::env::var("TARPON_MWAITX_US")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(50);
        let sleeps = std::env::var("TARPON_MWAITX_SLEEP").is_ok_and(|v| v == "1");
        // SAFETY: ntdll is always loaded; both names end with a NUL; the
        // export has that signature.
        let delay = unsafe {
            GetProcAddress(
                GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
                c"NtDelayExecution".as_ptr().cast(),
            )
            .map(|f| std::mem::transmute::<unsafe extern "system" fn() -> isize, Delay>(f))
        };
        (
            std::time::Duration::from_micros(us),
            delay
                .filter(|_| sleeps && us > 0)
                .map(|f| (f, -10 * us as i64)),
        )
    });
    let started = std::time::Instant::now();
    if book_on() {
        // SAFETY: plain query of this thread's id.
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        // SAFETY: the title's fence, which it reads right before and after.
        let seen = unsafe { line.read_volatile() };
        WAIT_BOOK.note(tid, line as u64, seen, book_ms());
    }
    let mut woken = 0;
    if let Some((delay, hundred_ns)) = sleep {
        // SAFETY: a relative timeout of ours.
        unsafe { delay(0, hundred_ns) };
    } else {
        // SAFETY: the title's fence, which it reads right before and after.
        let before = unsafe { line.read_volatile() };
        loop {
            std::thread::yield_now();
            // SAFETY: as above.
            if unsafe { line.read_volatile() } != before {
                woken = 1;
                break;
            }
            if started.elapsed() >= *limit {
                break;
            }
        }
    }
    WAITED[0].fetch_add(1, Relaxed);
    WAITED[1].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    WAITED[2].fetch_add(woken, Relaxed);
    if title_waits_on() {
        note_event(WaitEvent {
            tid: this_thread(),
            line: line as u64,
            target: 0,
            start: started,
            end: std::time::Instant::now(),
            woken: woken == 1,
            kind: 0,
        });
    }
}

/// What a patched site calls: [`wait`], or with `TARPON_MWAITX_WAKE=1`
/// [`wake_wait`], which also gets the wait's target from `rsi` (the title's
/// fence wait keeps it there, and the trampoline leaves it as it is: `rdx`
/// is free, the instruction behind the site loads it).
#[cfg(windows)]
#[unsafe(naked)]
extern "system" fn wait_from_site(_line: *const u64) {
    core::arch::naked_asm!("mov rdx, rsi", "jmp {f}", f = sym wait_for)
}

#[cfg(windows)]
extern "system" fn wait_for(line: *const u64, target: u64) {
    if wake_mode() {
        wake_wait(line, target)
    } else {
        wait(line)
    }
}

/// `TARPON_MWAITX_WAKE=1`: the patched fence waits sleep until a fence value
/// is written ([`fence_moved`], which tarpon-gpu's fence writes call) or
/// `TARPON_MWAITX_US` (here 1000 by default) has passed, instead of
/// yielding in a loop; and return at once if the value is at the target.
#[cfg(windows)]
pub fn wake_mode() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_MWAITX_WAKE").is_ok_and(|v| v.trim() == "1"))
}

/// Bumped by every write of a title fence's value; what [`wake_wait`] waits
/// on, and how many wait there.
static FENCE_EPOCH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
static FENCE_WAITERS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

#[cfg(windows)]
type WaitOnAddress = unsafe extern "system" fn(*const u32, *const u32, usize, *const i64) -> i32;
#[cfg(windows)]
type WakeAll = unsafe extern "system" fn(*const u32);

#[cfg(windows)]
fn ntdll_waits() -> Option<(WaitOnAddress, WakeAll)> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    static FNS: std::sync::OnceLock<Option<(WaitOnAddress, WakeAll)>> = std::sync::OnceLock::new();
    *FNS.get_or_init(|| {
        // SAFETY: ntdll's exports by name, with these signatures.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            let wait = GetProcAddress(ntdll, c"RtlWaitOnAddress".as_ptr().cast())?;
            let wake = GetProcAddress(ntdll, c"RtlWakeAddressAll".as_ptr().cast())?;
            Some((
                std::mem::transmute::<unsafe extern "system" fn() -> isize, WaitOnAddress>(wait),
                std::mem::transmute::<unsafe extern "system" fn() -> isize, WakeAll>(wake),
            ))
        }
    })
}

/// A title fence's value was written: the patched waits wake
/// (`TARPON_MWAITX_WAKE=1`).
#[cfg(windows)]
pub fn fence_moved() {
    use std::sync::atomic::Ordering::SeqCst;
    FENCE_EPOCH.fetch_add(1, SeqCst);
    if FENCE_WAITERS.load(SeqCst) > 0
        && let Some((_, wake)) = ntdll_waits()
    {
        // SAFETY: our own word.
        unsafe { wake(FENCE_EPOCH.as_ptr()) };
    }
}

/// [`wait`] by sleeping: returns at once if the value at `line` is at
/// `target` (the title's test: the difference's bit 55 clear), else once a
/// fence value is written or the time is up. The title's loop tests the
/// value again after it, as after any return of `mwaitx`.
#[cfg(windows)]
fn wake_wait(line: *const u64, target: u64) {
    use std::sync::atomic::Ordering::{Relaxed, SeqCst};
    static LIMIT: std::sync::OnceLock<i64> = std::sync::OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        let us: i64 = std::env::var("TARPON_MWAITX_US")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(1000);
        -10 * us.max(1)
    });
    let started = std::time::Instant::now();
    let reached = |v: u64| v.wrapping_sub(target) & (1 << 55) == 0;
    if book_on() {
        // SAFETY: plain query of this thread's id.
        let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        WAIT_BOOK.note(tid, line as u64, target, book_ms());
    }
    FENCE_WAITERS.fetch_add(1, SeqCst);
    let epoch = FENCE_EPOCH.load(SeqCst);
    // SAFETY: the title's fence, which it reads right before and after.
    let woken = if reached(unsafe { line.read_volatile() }) {
        1
    } else if let Some((wait_on, _)) = ntdll_waits() {
        // SAFETY: our own word and a relative timeout of ours.
        unsafe { wait_on(FENCE_EPOCH.as_ptr(), &epoch, 4, &limit) };
        // SAFETY: as above.
        u64::from(
            unsafe { line.read_volatile() } != target && reached(unsafe { line.read_volatile() }),
        )
    } else {
        std::thread::yield_now();
        0
    };
    FENCE_WAITERS.fetch_sub(1, SeqCst);
    WAITED[0].fetch_add(1, Relaxed);
    WAITED[1].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
    WAITED[2].fetch_add(woken, Relaxed);
    if title_waits_on() {
        note_event(WaitEvent {
            tid: this_thread(),
            line: line as u64,
            target,
            start: started,
            end: std::time::Instant::now(),
            woken: woken == 1,
            kind: 0,
        });
    }
}

/// Sleeps until a fence value was written or `ms` have passed, whichever is
/// first (`title_patches`' `sleep-to-event`): on `word`, an epoch another
/// module of the process bumps and wakes (our D3D12's), else on this
/// module's own, which tarpon-gpu's fences bump through [`fence_moved`]
/// (that hook must be set: `tarpon_gpu::fence::on_moved`). Spurious wake-ups
/// are fine: the title's poll tests its condition again.
#[cfg(windows)]
pub fn sleep_until_fence_moves(word: Option<*const u32>, ms: u32) {
    use std::sync::atomic::Ordering::SeqCst;
    let Some((wait_on, _)) = ntdll_waits() else {
        // SAFETY: a plain sleep.
        unsafe { windows_sys::Win32::System::Threading::Sleep(ms) };
        return;
    };
    let started = std::time::Instant::now();
    let ours = word.is_none();
    let word = word.unwrap_or(FENCE_EPOCH.as_ptr());
    // SAFETY: a word of the process that stays mapped.
    let word_before = unsafe { word.read_volatile() };
    if ours {
        FENCE_WAITERS.fetch_add(1, SeqCst);
    }
    // SAFETY: a word of the process that stays mapped.
    let seen = unsafe { word.read_volatile() };
    let timeout = -10_000 * i64::from(ms.max(1));
    // SAFETY: as above, and a relative timeout of ours.
    unsafe { wait_on(word, &seen, 4, &timeout) };
    if ours {
        FENCE_WAITERS.fetch_sub(1, SeqCst);
    }
    if title_waits_on() {
        note_event(WaitEvent {
            tid: this_thread(),
            line: 0,
            target: 0,
            start: started,
            end: std::time::Instant::now(),
            // SAFETY: as above.
            woken: unsafe { word.read_volatile() } != word_before,
            kind: 1,
        });
    }
}

/// `insertq dst, src, length, index` (`f2 [rex] 0f 78 /r ib ib`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Insert {
    dst: u8,
    src: u8,
    /// The field's bits (0: 64) and where it goes.
    bits: u8,
    at: u8,
    /// The instruction's bytes.
    len: usize,
}

/// The `insertq` sites of the supported build.
const INSERTS: usize = 19;

fn decode(code: &[u8]) -> Option<Insert> {
    let (rex, n) = match *code.get(1)? {
        r @ 0x40..=0x4f => (r, 2),
        _ => (0, 1),
    };
    if *code.first()? != 0xf2 || code.get(n..n + 2)? != [0x0f, 0x78] {
        return None;
    }
    let &[modrm, bits, at] = code.get(n + 2..n + 5)? else {
        return None;
    };
    (modrm >> 6 == 3 && bits < 64 && at < 64).then_some(Insert {
        dst: (modrm >> 3) & 7 | (rex & 4) << 1,
        src: modrm & 7 | (rex & 1) << 3,
        bits,
        at,
        len: n + 5,
    })
}

/// What stands for the `insertq` at `site`, its first byte at `at` (16-byte
/// aligned): the code, then its two masks.
fn insert_trampoline(s: &Insert, site: u64, at: u64) -> Option<Vec<u8>> {
    let mask = match s.bits {
        0 => u64::MAX,
        n => (1u64 << n) - 1,
    };
    // A register of the first eight the instruction does not name.
    let t = (0..8u8).find(|t| *t != s.dst && *t != s.src)?;
    let mut c: Vec<u8> = Vec::new();
    // lea rsp, [rsp - 32]; movups [rsp], t
    c.extend([0x48, 0x8d, 0x64, 0x24, 0xe0]);
    c.extend([0x0f, 0x11, 0x04 | t << 3, 0x24]);
    // movaps t, src
    if s.src >= 8 {
        c.push(0x41);
    }
    c.extend([0x0f, 0x28, 0xc0 | t << 3 | s.src & 7]);
    // pand t, [field's bits]
    c.extend([0x66, 0x0f, 0xdb, 0x05 | t << 3]);
    let field = c.len();
    c.extend([0; 4]);
    if s.at != 0 {
        // psllq t, at
        c.extend([0x66, 0x0f, 0x73, 0xf0 | t, s.at]);
    }
    // pand dst, [all but the field]
    c.push(0x66);
    if s.dst >= 8 {
        c.push(0x44);
    }
    c.extend([0x0f, 0xdb, 0x05 | (s.dst & 7) << 3]);
    let rest = c.len();
    c.extend([0; 4]);
    // por dst, t
    c.push(0x66);
    if s.dst >= 8 {
        c.push(0x44);
    }
    c.extend([0x0f, 0xeb, 0xc0 | (s.dst & 7) << 3 | t]);
    // movups t, [rsp]; lea rsp, [rsp + 32]
    c.extend([0x0f, 0x10, 0x04 | t << 3, 0x24]);
    c.extend([0x48, 0x8d, 0x64, 0x24, 0x20]);
    jump_back(&mut c, site + s.len as u64, at)?;
    c.resize(c.len().next_multiple_of(16), 0xcc);
    // The field's bits where they go wrap as the shift does: a field that
    // reaches past bit 63 loses what does.
    for (place, low, high) in [(field, mask, 0), (rest, !(mask << s.at), u64::MAX)] {
        let rel = (c.len() - (place + 4)) as u32;
        c[place..place + 4].copy_from_slice(&rel.to_le_bytes());
        c.extend(low.to_le_bytes());
        c.extend(high.to_le_bytes());
    }
    Some(c)
}

/// Where `code` has `insertq`s.
fn inserts(code: &[u8]) -> Vec<(usize, Insert)> {
    (0..code.len())
        .filter(|&at| code[at] == 0xf2)
        .filter_map(|at| Some((at, decode(&code[at..(at + 8).min(code.len())])?)))
        .collect()
}

/// Where `code` has `pattern`.
fn places(code: &[u8], pattern: &[u8]) -> Vec<usize> {
    code.windows(pattern.len())
        .enumerate()
        .filter(|(_, w)| *w == pattern)
        .map(|(at, _)| at)
        .collect()
}

/// What to put in place of a kind's instruction at an address.
enum Kind {
    Insert(Insert),
    Zero(ZeroLoop),
    Wait,
}

/// What `code`, mapped at `start`, has of each kind, and its `monitorx`s.
fn find(code: &[u8], start: u64, found: &mut Vec<(u64, Kind)>, monitors: &mut Vec<u64>) {
    found.extend(
        inserts(code)
            .into_iter()
            .map(|(at, s)| (start + at as u64, Kind::Insert(s))),
    );
    found.extend(
        places(code, &CLZERO)
            .into_iter()
            .filter_map(|at| Some((start + at as u64, Kind::Zero(zero_loop(&code[at..])?)))),
    );
    found.extend(
        places(code, &WAIT)
            .into_iter()
            .map(|at| (start + at as u64, Kind::Wait)),
    );
    monitors.extend(
        places(code, &MONITOR)
            .into_iter()
            .map(|at| start + (at + MONITOR_AT) as u64),
    );
}

/// How many of `found` are of each kind: `insertq`s, `clzero` loops, waits.
fn counts(found: &[(u64, Kind)]) -> [usize; 3] {
    let mut n = [0; 3];
    for (_, kind) in found {
        n[match kind {
            Kind::Insert(_) => 0,
            Kind::Zero(_) => 1,
            Kind::Wait => 2,
        }] += 1;
    }
    n
}

/// The kinds `TARPON_PATCH_AMD` asks for (`insertq`s, `clzero` loops,
/// fence waits): `1` all of them, or names of `insertq`, `clzero` and
/// `wait` between commas; anything else, or unset, none.
pub fn wanted(value: Option<&str>) -> [bool; 3] {
    match value.map(str::trim) {
        Some("1") => [true; 3],
        Some(names) => {
            ["insertq", "clzero", "wait"].map(|k| names.split(',').any(|n| n.trim() == k))
        }
        None => [false; 3],
    }
}

/// What was patched: `insertq`s, `clzero` loops, fence waits.
pub type Patched = [usize; 3];

/// Patches the image mapped at `base` (see the module's notes), the kinds
/// `wanted` names. A kind is left alone unless as many places are found as
/// the supported build has. Before any title thread runs, and after every
/// patch that copies the image's code elsewhere.
#[cfg(windows)]
pub fn patch(base: u64, info: &tarpon_pe::ImageInfo, wanted: [bool; 3]) -> Patched {
    use tarpon_pe::layout::section_flags::MEM_EXECUTE;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
        VirtualAlloc, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut found: Vec<(u64, Kind)> = Vec::new();
    let mut monitors: Vec<u64> = Vec::new();
    for s in info
        .sections
        .iter()
        .filter(|s| s.characteristics & MEM_EXECUTE != 0)
    {
        let start = base + u64::from(s.rva);
        let len = s.virtual_size.min(s.file_size) as usize;
        // SAFETY: the mapped section, readable code.
        let code = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
        find(code, start, &mut found, &mut monitors);
    }
    let counts = counts(&found);
    let right = [
        counts[0] == INSERTS,
        counts[1] == ZERO_LOOPS,
        counts[2] == WAITS && monitors.len() == WAITS,
    ];
    let take = [0, 1, 2].map(|k| wanted[k] && right[k]);
    if take != wanted {
        tracing::warn!(
            ?counts,
            monitors = monitors.len(),
            expected = ?[INSERTS, ZERO_LOOPS, WAITS],
            ?wanted,
            "AMD-only instructions not all patched: this is not the build they were counted in, or another \
             patch rewrote one"
        );
    }
    let mut patched = [0; 3];
    if take == [false; 3] {
        return patched;
    }
    const SIZE: usize = 1 << 16;
    let mut pool = std::ptr::null_mut();
    // Within reach of a rel32 jump, below the image as the other patches' are.
    for step in 1..32000u64 {
        let Some(want) = base.checked_sub(step << 16) else {
            break;
        };
        // SAFETY: a plain reservation at a hint; failure returns null.
        pool = unsafe {
            VirtualAlloc(
                want as *const _,
                SIZE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        };
        if !pool.is_null() {
            break;
        }
    }
    if pool.is_null() {
        tracing::warn!("no memory near the image for trampolines of AMD-only instructions");
        return patched;
    }
    let write = |site: u64, bytes: &[u8]| {
        let mut old = 0;
        // SAFETY: the title's code, writable for the moment of the write,
        // before any title thread runs.
        unsafe {
            if VirtualProtect(
                site as *const _,
                bytes.len(),
                PAGE_EXECUTE_READWRITE,
                &mut old,
            ) == 0
            {
                return false;
            }
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), site as *mut u8, bytes.len());
            VirtualProtect(site as *const _, bytes.len(), old, &mut old);
        }
        true
    };
    let mut used = 0usize;
    for (site, kind) in &found {
        let at = pool as u64 + used as u64;
        let (n, len, code) = match kind {
            Kind::Insert(s) => (0, s.len, insert_trampoline(s, *site, at)),
            Kind::Zero(s) => (1, ZERO_LOOP, zero_trampoline(s, *site, at)),
            Kind::Wait => (
                2,
                WAIT_LEN,
                wait_trampoline(wait_from_site as *const () as u64, *site, at),
            ),
        };
        let (Some(code), Some(jump)) = (code, crate::masked::jump(*site, len, at)) else {
            continue;
        };
        if !take[n] || used + code.len() > SIZE {
            continue;
        }
        // SAFETY: our pool has room for the code.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len()) };
        if write(*site, &jump) {
            patched[n] += 1;
        }
        used = (used + code.len() + 15) & !15;
    }
    if take[2] {
        for &site in &monitors {
            // nop dword [rax]
            write(site, &[0x0f, 0x1f, 0x00]);
        }
    }
    let mut old = 0;
    // SAFETY: our pool; the whole process for the cache flush.
    unsafe {
        VirtualProtect(pool, SIZE, PAGE_EXECUTE_READ, &mut old);
        FlushInstructionCache(GetCurrentProcess(), std::ptr::null(), 0);
    }
    tracing::info!(
        ?patched,
        pool = format_args!("{:#x}", pool as u64),
        "AMD-only instructions made plain code (TARPON_PATCH_AMD): insertq, clzero loops, fence waits"
    );
    patched
}

#[cfg(test)]
mod tests {
    use super::*;

    const LOOP_R10: [u8; 12] = [
        0x0f, 0x01, 0xfc, 0x48, 0x83, 0xc0, 0x40, 0x4c, 0x39, 0xd0, 0x72, 0xf4,
    ];

    #[test]
    fn the_switch_names_kinds() {
        assert_eq!(wanted(None), [false; 3]);
        assert_eq!(wanted(Some("0")), [false; 3]);
        assert_eq!(wanted(Some("1")), [true; 3]);
        assert_eq!(wanted(Some("clzero")), [false, true, false]);
        assert_eq!(wanted(Some("wait, insertq")), [true, false, true]);
    }

    #[test]
    fn clzero_loops_are_told_by_their_twelve_bytes() {
        // clzero; add rax, 0x40; cmp rax, r10; jb
        assert_eq!(
            zero_loop(&LOOP_R10),
            Some(ZeroLoop {
                compare: [0x4c, 0x39, 0xd0]
            })
        );
        // cmp rax, rdx
        let mut rdx = LOOP_R10;
        rdx[7..10].copy_from_slice(&[0x48, 0x39, 0xd0]);
        assert!(zero_loop(&rdx).is_some());
        // The limit in a register the trampoline uses: rcx, rax, rsp.
        for modrm in [0xc8, 0xc0, 0xe0] {
            let mut own = LOOP_R10;
            own[7..10].copy_from_slice(&[0x48, 0x39, modrm]);
            assert_eq!(zero_loop(&own), None, "{modrm:#x}");
        }
        // Another step, another jump, a memory operand, too few bytes.
        for (at, byte) in [(6, 0x20), (11, 0xf1), (9, 0x10)] {
            let mut other = LOOP_R10;
            other[at] = byte;
            assert_eq!(zero_loop(&other), None, "byte {at}");
        }
        assert_eq!(zero_loop(&LOOP_R10[..11]), None);
    }

    #[test]
    fn a_clzero_trampoline_keeps_the_loop_and_returns_behind_it() {
        let s = zero_loop(&LOOP_R10).unwrap();
        let (site, at) = (0x1_4000_1000u64, 0x1_3fff_0000u64);
        let c = zero_trampoline(&s, site, at).unwrap();
        #[rustfmt::skip]
        let expected: Vec<u8> = [
            &[0x48, 0x8d, 0x64, 0x24, 0xe0][..],    // lea rsp, [rsp - 32]
            &[0x48, 0x89, 0x4c, 0x24, 0x10],        // mov [rsp + 16], rcx
            &[0x0f, 0x11, 0x04, 0x24],              // movups [rsp], xmm0
            &[0x0f, 0x57, 0xc0],                    // xorps xmm0, xmm0
            &[0x48, 0x89, 0xc1],                    // top: mov rcx, rax
            &[0x48, 0x83, 0xe1, 0xc0],              // and rcx, -64
            &[0x0f, 0x29, 0x01],                    // movaps [rcx], xmm0
            &[0x0f, 0x29, 0x41, 0x10],
            &[0x0f, 0x29, 0x41, 0x20],
            &[0x0f, 0x29, 0x41, 0x30],
            &[0x48, 0x83, 0xc0, 0x40],              // add rax, 0x40
            &[0x4c, 0x39, 0xd0],                    // cmp rax, r10
            &[0x72, 0xe1],                          // jb top
            &[0x0f, 0x10, 0x04, 0x24],              // movups xmm0, [rsp]
            &[0x48, 0x8b, 0x4c, 0x24, 0x10],        // mov rcx, [rsp + 16]
            &[0x48, 0x8d, 0x64, 0x24, 0x20],        // lea rsp, [rsp + 32]
        ]
        .concat();
        assert_eq!(c[..expected.len()], expected);
        // jb top: back to the `mov rcx, rax`.
        let jb = expected.len() - 14 - 2;
        assert_eq!(jb as i64 + 2 + i64::from(c[jb + 1] as i8), 17);
        // The jump back lands behind the loop.
        let jump = &c[expected.len()..];
        assert_eq!((jump[0], jump.len()), (0xe9, 5));
        let rel = i64::from(i32::from_le_bytes(jump[1..].try_into().unwrap()));
        assert_eq!(at as i64 + c.len() as i64 + rel, site as i64 + 12);
        // Out of a rel32's reach: no trampoline.
        assert!(zero_trampoline(&s, site, site + (3 << 30)).is_none());
    }

    #[test]
    fn a_wait_trampoline_calls_with_the_fence_and_sets_what_the_site_set() {
        let (site, at, wait) = (0x1_4000_2000u64, 0x1_3fff_0100u64, 0x7fff_1234_5678u64);
        let c = wait_trampoline(wait, site, at).unwrap();
        // mov rcx, rdi; mov rax, wait; call rax
        let call: Vec<u8> = [
            &[0x48, 0x89, 0xf9, 0x48, 0xb8][..],
            &wait.to_le_bytes(),
            &[0xff, 0xd0],
        ]
        .concat();
        let at_call = places(&c, &call);
        assert_eq!(at_call.len(), 1);
        // Six registers saved before it and loaded after it, at the same places.
        for n in 0..6u8 {
            let save = [0x0f, 0x11, 0x44 | n << 3, 0x24, 0x20 + 0x10 * n];
            let load = [0x0f, 0x10, 0x44 | n << 3, 0x24, 0x20 + 0x10 * n];
            let (s, l) = (places(&c, &save), places(&c, &load));
            assert!(s.len() == 1 && s[0] < at_call[0], "xmm{n} saved");
            assert!(l.len() == 1 && l[0] > at_call[0], "xmm{n} loaded");
        }
        // The site's own two instructions, then the jump to the load behind
        // the mwaitx.
        let end = &c[c.len() - 12..];
        assert_eq!(end[..7], WAIT[..7]);
        assert_eq!(end[7], 0xe9);
        let rel = i64::from(i32::from_le_bytes(end[8..].try_into().unwrap()));
        assert_eq!(at as i64 + c.len() as i64 + rel, site as i64 + 10);
        assert_eq!(WAIT[WAIT_LEN..], [0x48, 0x8b, 0x17, 0x48, 0x83, 0xfa, 0xff]);
    }

    #[test]
    fn insertq_is_decoded_with_and_without_a_rex() {
        // insertq xmm0, xmm1, 16, 16
        assert_eq!(
            decode(&[0xf2, 0x0f, 0x78, 0xc1, 16, 16]),
            Some(Insert {
                dst: 0,
                src: 1,
                bits: 16,
                at: 16,
                len: 6
            })
        );
        // insertq xmm9, xmm12, 8, 40
        assert_eq!(
            decode(&[0xf2, 0x45, 0x0f, 0x78, 0xcc, 8, 40]),
            Some(Insert {
                dst: 9,
                src: 12,
                bits: 8,
                at: 40,
                len: 7
            })
        );
        // extrq, a memory operand, a field out of range, too few bytes.
        assert_eq!(decode(&[0x66, 0x0f, 0x78, 0xc1, 16, 16]), None);
        assert_eq!(decode(&[0xf2, 0x0f, 0x78, 0x01, 16, 16]), None);
        assert_eq!(decode(&[0xf2, 0x0f, 0x78, 0xc1, 64, 16]), None);
        assert_eq!(decode(&[0xf2, 0x0f, 0x78, 0xc1, 16]), None);
    }

    #[test]
    fn kinds_are_found_where_their_bytes_are() {
        let mut code = vec![0x90u8; 256];
        code[8..20].copy_from_slice(&LOOP_R10);
        // A clzero that is no loop.
        code[40..43].copy_from_slice(&CLZERO);
        code[64..74].copy_from_slice(&MONITOR);
        code[80..97].copy_from_slice(&WAIT);
        // A mwaitx with other instructions around it.
        code[120..123].copy_from_slice(&[0x0f, 0x01, 0xfb]);
        code[130..136].copy_from_slice(&[0xf2, 0x0f, 0x78, 0xc1, 16, 16]);
        let (mut found, mut monitors) = (Vec::new(), Vec::new());
        find(&code, 0x1000, &mut found, &mut monitors);
        assert_eq!(counts(&found), [1, 1, 1]);
        let at: Vec<u64> = found.iter().map(|(at, _)| *at).collect();
        assert_eq!(at, [0x1000 + 130, 0x1000 + 8, 0x1000 + 80]);
        assert_eq!(monitors, [0x1000 + 68]);
    }

    /// The trampolines run, on an x86-64 Windows (or Wine): from a site
    /// patched as [`patch`] patches it.
    #[cfg(all(windows, target_arch = "x86_64"))]
    mod run {
        use super::super::*;
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };

        /// A page of code: `site` bytes at its start, the trampoline `make`
        /// builds for them at 0x800, and the site's first `len` bytes made
        /// the jump to it. Never freed.
        fn page(site: &[u8], len: usize, make: impl Fn(u64, u64) -> Vec<u8>) -> *mut u8 {
            // SAFETY: a new page of ours.
            let p = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    0x1000,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_EXECUTE_READWRITE,
                )
            }
            .cast::<u8>();
            assert!(!p.is_null());
            let (at_site, at) = (p as u64, p as u64 + 0x800);
            let t = make(at_site, at);
            let jump = crate::masked::jump(at_site, len, at).unwrap();
            assert!(site.len() <= 0x800 && t.len() <= 0x800 && jump.len() == len);
            // SAFETY: inside the page.
            unsafe {
                std::ptr::copy_nonoverlapping(site.as_ptr(), p, site.len());
                std::ptr::copy_nonoverlapping(jump.as_ptr(), p, jump.len());
                std::ptr::copy_nonoverlapping(t.as_ptr(), p.add(0x800), t.len());
            }
            p
        }

        const CF: u64 = 1;
        const ZF: u64 = 1 << 6;

        /// Runs the patched loop over `[start, limit)` of a buffer of 0xff:
        /// (bytes zeroed from the buffer's start, `rax` and the flags after).
        fn zero(start: usize, limit: usize) -> (Vec<bool>, usize, u64) {
            #[repr(align(64))]
            struct Lines([u8; 1024]);
            let mut lines = Lines([0xff; 1024]);
            // The loop with r10 as its limit, then `pushfq; pop r11; ret`.
            let mut site = super::LOOP_R10.to_vec();
            site.extend([0x9c, 0x41, 0x5b, 0xc3]);
            let s = zero_loop(&site).unwrap();
            let code = page(&site, ZERO_LOOP, |site, at| {
                zero_trampoline(&s, site, at).unwrap()
            });
            let base = lines.0.as_mut_ptr() as usize;
            let (mut rax, flags): (usize, u64);
            let rcx_after: u64;
            let xmm0_after: f64;
            // SAFETY: the code above, which writes whole lines of `lines`
            // between `start` and `limit`, and returns.
            unsafe {
                rax = base + start;
                std::arch::asm!(
                    "call {code}",
                    code = in(reg) code,
                    inout("rax") rax,
                    in("r10") base + limit,
                    lateout("r11") flags,
                    inout("rcx") 0x1122_3344_5566_7788u64 => rcx_after,
                    inout("xmm0") 1.5f64 => xmm0_after,
                );
            }
            assert_eq!(rcx_after, 0x1122_3344_5566_7788, "rcx kept");
            assert_eq!(xmm0_after, 1.5, "xmm0 kept");
            (lines.0.iter().map(|&b| b == 0).collect(), rax - base, flags)
        }

        #[test]
        fn a_patched_clzero_loop_zeroes_its_lines_and_ends_like_the_loop() {
            // Three lines from a line's start: rax ends on the limit.
            let (zeroed, rax, flags) = zero(128, 320);
            assert!(
                zeroed
                    .iter()
                    .enumerate()
                    .all(|(i, &z)| z == (128..320).contains(&i))
            );
            assert_eq!(rax, 320);
            assert_eq!(flags & (CF | ZF), ZF);
            // From inside a line, the limit inside another: whole lines, and
            // rax past the limit.
            let (zeroed, rax, flags) = zero(128 + 5, 256 + 9);
            assert!(
                zeroed
                    .iter()
                    .enumerate()
                    .all(|(i, &z)| z == (128..320).contains(&i))
            );
            assert_eq!(rax, 128 + 5 + 192);
            assert_eq!(flags & (CF | ZF), 0);
            // The limit not above the start: one pass all the same.
            let (zeroed, rax, _) = zero(512, 512);
            assert!(
                zeroed
                    .iter()
                    .enumerate()
                    .all(|(i, &z)| z == (512..576).contains(&i))
            );
            assert_eq!(rax, 576);
        }

        static SEEN: AtomicU64 = AtomicU64::new(0);

        // A wait that changes every register a call may: the fence's
        // address kept for the test.
        std::arch::global_asm!(
            ".globl tarpon_amd_test_wait",
            "tarpon_amd_test_wait:",
            "mov [rip + {seen}], rcx",
            "mov rax, -1",
            "mov rcx, -1",
            "mov rdx, -1",
            "mov r8, -1",
            "mov r9, -1",
            "mov r10, -1",
            "mov r11, -1",
            "pcmpeqd xmm0, xmm0",
            "pcmpeqd xmm1, xmm1",
            "pcmpeqd xmm2, xmm2",
            "pcmpeqd xmm3, xmm3",
            "pcmpeqd xmm4, xmm4",
            "pcmpeqd xmm5, xmm5",
            "test rsp, 15",
            "jz 2f",
            "ret",
            "2:",
            "ud2",
            seen = sym SEEN,
        );

        unsafe extern "C" {
            fn tarpon_amd_test_wait();
        }

        #[test]
        fn a_patched_wait_leaves_the_state_the_site_left() {
            // The wait's bytes, then `pushfq; pop rsi; ret`.
            let mut site = WAIT.to_vec();
            site.extend([0x9c, 0x5e, 0xc3]);
            let wait = tarpon_amd_test_wait as *const () as u64;
            let code = page(&site, WAIT_LEN, |site, at| {
                wait_trampoline(wait, site, at).unwrap()
            });
            for (value, pad) in [(7u64, 0usize), (u64::MAX, 8)] {
                let fence = value;
                let (rax, rcx, rdx, flags): (u64, u64, u64, u64);
                let mut r = [8u64, 9, 10, 11];
                let mut x = [0.5f64, 1.5, 2.5, 3.5, 4.5, 5.5];
                SEEN.store(0, Relaxed);
                // SAFETY: the code above, which calls the test's wait and
                // returns; the stack moved by `pad` around it, to meet the
                // call with either alignment.
                unsafe {
                    std::arch::asm!(
                        "sub rsp, r12",
                        "call {code}",
                        "add rsp, r12",
                        code = in(reg) code,
                        // In a register the call keeps, and none of the
                        // outputs': those may share an input's.
                        in("r12") pad,
                        in("rdi") &raw const fence,
                        lateout("rax") rax,
                        lateout("rcx") rcx,
                        lateout("rdx") rdx,
                        lateout("rsi") flags,
                        inout("r8") r[0],
                        inout("r9") r[1],
                        inout("r10") r[2],
                        inout("r11") r[3],
                        inout("xmm0") x[0],
                        inout("xmm1") x[1],
                        inout("xmm2") x[2],
                        inout("xmm3") x[3],
                        inout("xmm4") x[4],
                        inout("xmm5") x[5],
                    );
                }
                assert_eq!(
                    SEEN.load(Relaxed),
                    (&raw const fence) as u64,
                    "the fence's address"
                );
                assert_eq!((rax, rcx, rdx), (0, 2, value));
                assert_eq!(r, [8, 9, 10, 11]);
                assert_eq!(x, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]);
                // cmp rdx, -1
                assert_eq!(flags & ZF != 0, value == u64::MAX);
            }
        }

        #[test]
        fn the_wait_ends_when_the_fence_changes_or_its_time_is_up() {
            // Unchanged: the time limit ends it.
            let fence = AtomicU64::new(1);
            let _ = take_waits();
            let started = std::time::Instant::now();
            wait(fence.as_ptr());
            assert!(started.elapsed() < std::time::Duration::from_millis(500));
            // Changed by another thread: seen (or, on a machine too busy
            // to run it in time, timed out: both return).
            std::thread::scope(|s| {
                s.spawn(|| fence.store(2, Relaxed));
                wait(fence.as_ptr());
            });
            let (n, ns, woken) = take_waits();
            assert!(n >= 2 && ns > 0 && woken <= n, "{n} {ns} {woken}");
        }

        #[test]
        fn a_waking_wait_returns_at_its_target_or_when_a_fence_moves() {
            // At the target: at once.
            let fence = AtomicU64::new(5);
            let started = std::time::Instant::now();
            wake_wait(fence.as_ptr(), 5);
            assert!(started.elapsed() < std::time::Duration::from_millis(100));
            // Exercise the below-target wait before allowing the writer
            // to advance the fence, regardless of thread scheduling.
            std::thread::scope(|s| {
                let (allow_write, ready) = std::sync::mpsc::channel();
                let fence = &fence;
                s.spawn(move || {
                    if ready.recv().is_err() {
                        return;
                    }
                    fence.store(6, Relaxed);
                    fence_moved();
                });
                wake_wait(fence.as_ptr(), 6);
                allow_write.send(()).unwrap();
                while fence.load(Relaxed) < 6 {
                    wake_wait(fence.as_ptr(), 6);
                }
            });
            // The trampoline's way in: the target from rsi.
            let fence = AtomicU64::new(9);
            let started = std::time::Instant::now();
            // SAFETY: sets rsi to the target and calls the shim as a
            // patched site does (rsi is callee-saved: restored around it).
            unsafe {
                core::arch::asm!(
                    "push rsi", "mov rsi, {t}", "sub rsp, 0x28", "call {f}", "add rsp, 0x28", "pop rsi",
                    t = in(reg) 9u64, f = sym wait_from_site, inout("rcx") fence.as_ptr() => _,
                    clobber_abi("system"),
                );
            }
            if wake_mode() {
                assert!(started.elapsed() < std::time::Duration::from_millis(100));
            }
        }

        /// `insertq` as the exception handler emulates it (`crash::sse4a`).
        fn inserted(dst: u64, src: u64, bits: u8, at: u8) -> u64 {
            let mask = if bits == 0 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            };
            dst & !(mask << at) | (src & mask) << at
        }

        #[test]
        fn a_patched_insertq_puts_the_field_in() {
            for (bits, at) in [(16u8, 16u8), (8, 0), (0, 0), (1, 63), (12, 40), (32, 48)] {
                // insertq xmm2, xmm3, bits, at; ret
                let site = [0xf2, 0x0f, 0x78, 0xd3, bits, at, 0xc3];
                let s = decode(&site).unwrap();
                let code = page(&site, s.len, |site, at| {
                    insert_trampoline(&s, site, at).unwrap()
                });
                let (dst, src) = (0x0123_4567_89ab_cdefu64, 0xfedc_ba98_7654_3210u64);
                let (mut d, mut t) = (f64::from_bits(dst), f64::from_bits(0x5555_aaaa_5555_aaaa));
                let mut source = f64::from_bits(src);
                // SAFETY: the code above, which changes xmm2 and returns.
                unsafe {
                    std::arch::asm!(
                        "call {code}",
                        code = in(reg) code,
                        inout("xmm2") d,
                        inout("xmm3") source,
                        // The register the trampoline borrows.
                        inout("xmm0") t,
                    );
                }
                assert_eq!(
                    d.to_bits(),
                    inserted(dst, src, bits, at),
                    "{bits} bits at {at}"
                );
                assert_eq!(source.to_bits(), src);
                assert_eq!(t.to_bits(), 0x5555_aaaa_5555_aaaa);
            }
        }
    }

    #[test]
    fn the_wait_book_keeps_a_waits_start_while_it_asks_for_the_same_value() {
        let book = WaitBook::new();
        book.note(7, 0x1000, 5, 100);
        book.note(7, 0x1000, 5, 900);
        book.note(9, 0x2000, 3, 950);
        assert_eq!(
            book.waiting(1000, 500),
            vec![
                FenceWait {
                    tid: 7,
                    line: 0x1000,
                    target: 5,
                    waited_ms: 900
                },
                FenceWait {
                    tid: 9,
                    line: 0x2000,
                    target: 3,
                    waited_ms: 50
                },
            ]
        );
        // Another value starts a new wait in the thread's own slot.
        book.note(7, 0x1000, 6, 1000);
        let w = book.waiting(1000, 500);
        assert_eq!(w.len(), 2);
        assert!(w.contains(&FenceWait {
            tid: 7,
            line: 0x1000,
            target: 6,
            waited_ms: 0
        }));
        // A thread that stopped asking drops out of the recent ones.
        assert_eq!(
            book.waiting(1600, 500),
            Vec::<FenceWait>::new(),
            "nothing asked within 500 ms of 1600"
        );
    }

    #[test]
    fn the_wait_book_notes_no_more_threads_than_it_has_slots() {
        let book = WaitBook::new();
        for tid in 1..=(WAIT_SLOTS as u32 + 5) {
            book.note(tid, 0x10, 1, 10);
        }
        assert_eq!(book.waiting(10, 0).len(), WAIT_SLOTS);
    }
}
