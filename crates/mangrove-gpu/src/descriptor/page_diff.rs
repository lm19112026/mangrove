//! A heap sync's pages compared with what the last sync read of them
//! (`MANGROVE_HEAP_PAGE_DIFF=1`, off by default).
//!
//! A heap sync reads each page of a shader-visible heap that its tracker
//! says was written since the last sync, and checks every slot on it
//! against what the slot holds (`HostHeap::sync_slots_bytes`, ~5 ns a slot,
//! 2,048 slots a 64 KiB page). With `MANGROVE_HOT_HEAP_PAGES=1` the pages
//! the title writes every frame stay open and count as written at every
//! sync: GTA VI's world (mt226) checked 9,000 pages and 18.5 million slots
//! a frame that way, 105 ms of slot checks and 45 ms of reads, for the
//! 53,000 slots a frame whose records had changed.
//!
//! With the switch each heap keeps the bytes the last sync read of each of
//! its pages ([`Snapshots`]). A page read again is compared with them, 8
//! bytes at a time and in 512-byte blocks first; only the slots whose bytes
//! differ are checked, and their bytes are kept for the next sync. A page
//! whose bytes are all as the last sync read them is not checked at all,
//! as a page no write reached is not under the guards: its slots hold what
//! its bytes say since that sync. With `MANGROVE_DIRECT_READS=1` the pages
//! are read in place (a fault on an unmapped page falls back to the kernel).

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Whether the switch is on.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MANGROVE_HEAP_PAGE_DIFF");
        if on {
            tracing::info!(
                "heap syncs check only the slots whose bytes differ from what the last sync read (MANGROVE_HEAP_PAGE_DIFF=1)"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// Tests: the switch on or off on this thread, else as the variable.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// A page's snapshot: the length it was checked at, and its bytes.
type Snapshot = (usize, Box<[u8]>);

/// What the last sync checked of each 64 KiB page of a heap: by the page's
/// start, where in it the bytes read start (the page's start or the
/// heap's) and the bytes. One a page, always of its last check: a check of
/// it from elsewhere or of another length replaces it, and a check made
/// without it (a page read in parts, the switch off) drops it
/// ([`Snapshots::forget`]), so a snapshot never holds bytes older than what
/// the page's slots were last made from. Kept with the heap.
#[derive(Default)]
pub(crate) struct Snapshots {
    pages: Mutex<std::collections::HashMap<usize, Snapshot>>,
    /// Whether any page has one (read with no lock where the switch is off).
    any: std::sync::atomic::AtomicBool,
}

/// The 64 KiB page bytes read at `at` lie in, and where in it they start.
fn key(at: usize) -> (usize, usize) {
    let base = at & !(crate::watch::PAGE - 1);
    (base, at - base)
}

/// Pages compared, of them found as the last sync read them, slots checked
/// for differing bytes, bytes kept anew, microseconds comparing and keeping.
static STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

impl Snapshots {
    /// The page whose bytes are `now`, read at `page`, whose records lie at
    /// `step`-byte strides from `phase` bytes before it (0: one starts at
    /// it): calls `check(from, to)` for each run of records whose bytes
    /// differ from the last sync's read of them (offsets into `now`), or once
    /// for the whole page if there is none of it (or one of another length).
    /// The bytes checked are kept for the next sync.
    pub(crate) fn sync_page(
        &self,
        page: usize,
        now: &[u8],
        phase: usize,
        step: usize,
        mut check: impl FnMut(usize, usize),
    ) {
        let started = std::time::Instant::now();
        let (base, offset) = key(page);
        let mut snaps = self.pages.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_, before)) = snaps
            .get_mut(&base)
            .filter(|(o, b)| *o == offset && b.len() == now.len())
        else {
            // Checked whole, then kept: dropped first, so a check that
            // panics leaves none behind.
            snaps.remove(&base);
            drop(snaps);
            check(0, now.len());
            self.pages
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(base, (offset, now.into()));
            self.any.store(true, Relaxed);
            STATS[3].fetch_add(now.len() as u64, Relaxed);
            STATS[4].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
            return;
        };
        let mut runs: smallvec::SmallVec<[(usize, usize); 8]> = smallvec::SmallVec::new();
        differing_runs(now, before, phase, step, &mut runs);
        let mut kept = 0u64;
        for &(from, to) in &runs {
            before[from..to].copy_from_slice(&now[from..to]);
            kept += (to - from) as u64;
        }
        drop(snaps);
        STATS[0].fetch_add(1, Relaxed);
        if runs.is_empty() {
            STATS[1].fetch_add(1, Relaxed);
        }
        STATS[2].fetch_add(
            runs.iter()
                .map(|&(a, b)| (b - a).div_ceil(step) as u64)
                .sum(),
            Relaxed,
        );
        STATS[3].fetch_add(kept, Relaxed);
        STATS[4].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        for (from, to) in runs {
            check(from, to);
        }
    }
}

// Compared in place: title memory against a page's snapshot, the blocks
// that differ copied into it, with no copy of the page first.
#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    r#"
    .text
    .globl mangrove_heap_page_diff
    .def mangrove_heap_page_diff; .scl 2; .type 32; .endef
    .p2align 4
# Win64 leaf function. RCX: the snapshot, RDX: title memory, R8: bytes (a
# multiple of 64), R9: a bit per 64-byte block, set where they differed.
# Each block of title memory is compared with the snapshot's and, where it
# differs, copied into it. Returns 1, or 0 through the failure label when a
# read of title memory faulted (the fault handler redirects there; the stack
# pointer and the nonvolatile registers are left alone, and only xmm0-xmm5
# are used).
mangrove_heap_page_diff:
    xorl %r10d, %r10d
.Lpd_block:
    cmpq $64, %r8
    jb .Lpd_done
    movdqu 0(%rdx), %xmm0
    movdqu 16(%rdx), %xmm1
    movdqu 32(%rdx), %xmm2
    movdqu 48(%rdx), %xmm3
    movdqu 0(%rcx), %xmm4
    pcmpeqb %xmm0, %xmm4
    movdqu 16(%rcx), %xmm5
    pcmpeqb %xmm1, %xmm5
    pand %xmm5, %xmm4
    movdqu 32(%rcx), %xmm5
    pcmpeqb %xmm2, %xmm5
    pand %xmm5, %xmm4
    movdqu 48(%rcx), %xmm5
    pcmpeqb %xmm3, %xmm5
    pand %xmm5, %xmm4
    pmovmskb %xmm4, %eax
    cmpl $0xffff, %eax
    je .Lpd_next
    movdqu %xmm0, 0(%rcx)
    movdqu %xmm1, 16(%rcx)
    movdqu %xmm2, 32(%rcx)
    movdqu %xmm3, 48(%rcx)
    movq %r10, %rax
    shrq $6, %rax
    leaq (%r9,%rax,8), %rax
    movq (%rax), %r11
    btsq %r10, %r11
    movq %r11, (%rax)
.Lpd_next:
    addq $64, %rdx
    addq $64, %rcx
    subq $64, %r8
    incq %r10
    jmp .Lpd_block
.Lpd_done:
    movl $1, %eax
    retq
    .globl mangrove_heap_page_diff_failed
mangrove_heap_page_diff_failed:
    xorl %eax, %eax
    retq
"#,
    options(att_syntax)
);

#[cfg(target_arch = "x86_64")]
unsafe extern "system" {
    fn mangrove_heap_page_diff(
        snap: *mut u8,
        src: *const u8,
        bytes: usize,
        changed: *mut u64,
    ) -> i32;
    // Recovery address in the same leaf function, entered only by the handler.
    fn mangrove_heap_page_diff_failed();
}

/// The handler sending a fault reading title memory in
/// `mangrove_heap_page_diff` to its failure return, installed once.
#[cfg(target_arch = "x86_64")]
fn installed() -> bool {
    use windows_sys::Win32::Foundation::{
        EXCEPTION_ACCESS_VIOLATION, EXCEPTION_GUARD_PAGE, EXCEPTION_IN_PAGE_ERROR,
    };
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_read_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: Windows passes live exception and context records.
        let record = unsafe { &*(*info).ExceptionRecord };
        let at = record.ExceptionAddress as usize;
        let start = mangrove_heap_page_diff as *const () as usize;
        let failed = mangrove_heap_page_diff_failed as *const () as usize;
        if !(start..failed).contains(&at)
            || !matches!(
                record.ExceptionCode,
                EXCEPTION_ACCESS_VIOLATION | EXCEPTION_IN_PAGE_ERROR | EXCEPTION_GUARD_PAGE
            )
            || record.NumberParameters < 2
            || record.ExceptionInformation[0] != 0
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        // SAFETY: the faulting leaf function still has its entry stack pointer.
        unsafe { (*(*info).ContextRecord).Rip = failed as u64 };
        EXCEPTION_CONTINUE_EXECUTION
    }
    static INSTALLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *INSTALLED.get_or_init(|| {
        // SAFETY: the handler only recovers reads that fault in that leaf function.
        !unsafe { AddVectoredExceptionHandler(1, Some(on_read_fault)) }.is_null()
    })
}

impl Snapshots {
    /// [`Snapshots::sync_page`] with no copy of the page first: title memory
    /// at `src` (`len` bytes, read for `page`: `src` is `page` but in tests)
    /// is compared in place with the page's
    /// snapshot, 64 bytes at a time, and the blocks that differ are copied
    /// into it; `check(from, to, bytes)` then gets each run of records over
    /// those blocks, with their bytes (the snapshot's, now title memory's).
    /// False, nothing checked, when there is no snapshot of that length, or a
    /// read of title memory faulted (an unmapped page: the snapshot is
    /// dropped, part of it may hold bytes no check saw): the caller reads
    /// the page as before.
    pub(crate) fn sync_page_in_place(
        &self,
        page: usize,
        src: *const u8,
        len: usize,
        phase: usize,
        step: usize,
        mut check: impl FnMut(usize, usize, &[u8]),
    ) -> bool {
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (page, src, len, phase, step, &mut check);
            false
        }
        #[cfg(target_arch = "x86_64")]
        {
            const MAX: usize = 64 << 10;
            if len == 0 || len > MAX || !installed() {
                return false;
            }
            let started = std::time::Instant::now();
            let (base, offset) = key(page);
            let mut snaps = self.pages.lock().unwrap_or_else(|e| e.into_inner());
            let Some((_, before)) = snaps
                .get_mut(&base)
                .filter(|(o, b)| *o == offset && b.len() == len)
            else {
                return false;
            };
            let body = len / 64 * 64;
            let mut changed = [0u64; MAX / 64 / 64];
            // SAFETY: `before` is `len` bytes of ours, `changed` a bit for
            // each of its blocks; the installed handler recovers faults
            // reading title memory at `src`.
            let mut ok = unsafe {
                mangrove_heap_page_diff(before.as_mut_ptr(), src, body, changed.as_mut_ptr()) != 0
            };
            if ok && body < len {
                let mut tail = [0u8; 64];
                let n = len - body;
                ok = crate::texture::direct_read::read_in_place(
                    &mut tail[..n],
                    src.wrapping_add(body),
                );
                if ok && tail[..n] != before[body..] {
                    before[body..].copy_from_slice(&tail[..n]);
                    changed[body / 64 / 64] |= 1 << (body / 64 % 64);
                }
            }
            if !ok {
                snaps.remove(&base);
                return false;
            }
            let step = step.max(1);
            let mut runs: smallvec::SmallVec<[(usize, usize); 8]> = smallvec::SmallVec::new();
            for (w, &word) in changed.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let block = w * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let (b, e) = (block * 64, ((block + 1) * 64).min(len));
                    // Widened to the records over the block.
                    let lo = ((b + phase) / step * step).saturating_sub(phase);
                    let hi = ((e + phase).div_ceil(step) * step - phase).min(len);
                    match runs.last_mut() {
                        Some((_, end)) if *end >= lo => *end = (*end).max(hi),
                        _ => runs.push((lo, hi)),
                    }
                }
            }
            STATS[0].fetch_add(1, Relaxed);
            if runs.is_empty() {
                STATS[1].fetch_add(1, Relaxed);
            }
            STATS[2].fetch_add(
                runs.iter()
                    .map(|&(a, b)| (b - a).div_ceil(step) as u64)
                    .sum(),
                Relaxed,
            );
            STATS[3].fetch_add(
                changed.iter().map(|w| u64::from(w.count_ones()) * 64).sum(),
                Relaxed,
            );
            STATS[4].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
            for (from, to) in runs {
                check(from, to, &before[from..to]);
            }
            true
        }
    }
}

impl Snapshots {
    /// The 64 KiB page bytes read at `at` lie in was checked with no
    /// snapshot: what one holds of it is older than its slots now.
    pub(crate) fn forget(&self, at: usize) {
        if self.any.load(Relaxed) {
            self.pages
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&key(at).0);
        }
    }

    /// Every page was or will be checked with no snapshot (the switch off).
    pub(crate) fn clear(&self) {
        if self.any.load(Relaxed) && self.any.swap(false, Relaxed) {
            self.pages.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }
}

/// Whether `a` and `b` hold the same bytes (compared 8 at a time, which
/// the compiler does 16 at a time).
#[inline]
fn same(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let (a8, a_rest) = a.as_chunks::<8>();
    let (b8, b_rest) = b.as_chunks::<8>();
    let mut acc = 0u64;
    for (x, y) in a8.iter().zip(b8) {
        acc |= u64::from_ne_bytes(*x) ^ u64::from_ne_bytes(*y);
    }
    acc == 0 && a_rest == b_rest
}

/// Runs `[from, to)` of offsets into `now` (and `before`, as long) covering
/// the `step`-byte records whose bytes differ, records lying at offsets
/// `k * step - phase` (cut to the page), merged where they meet, in order.
pub(crate) fn differing_runs(
    now: &[u8],
    before: &[u8],
    phase: usize,
    step: usize,
    runs: &mut smallvec::SmallVec<[(usize, usize); 8]>,
) {
    const BLOCK: usize = 512;
    let len = now.len().min(before.len());
    let step = step.max(1);
    let mut b = 0;
    while b < len {
        let e = (b + BLOCK).min(len);
        if !same(&now[b..e], &before[b..e]) {
            // The records meeting `[b, e)`.
            for k in (b + phase) / step..(e + phase).div_ceil(step) {
                let (lo, hi) = (
                    (k * step).saturating_sub(phase),
                    (k * step + step - phase).min(len),
                );
                if lo >= hi || same(&now[lo..hi], &before[lo..hi]) {
                    continue;
                }
                match runs.last_mut() {
                    Some((_, end)) if *end >= lo => *end = (*end).max(hi),
                    _ => runs.push((lo, hi)),
                }
            }
        }
        b = e;
    }
}

/// The frame report's line, per frame over `frames` (with the switch).
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let s = STATS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    tracing::info!(
        "heap syncs' pages compared with the last sync's read per frame (MANGROVE_HEAP_PAGE_DIFF=1): {:.0}, {:.0} \
         of them unchanged (not checked), {:.0} slots with bytes changed checked; {:.1} MB kept, {:.1} ms comparing \
         and keeping",
        s[0],
        s[1],
        s[2],
        s[3] / 1e6,
        s[4] / 1e3,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runs(now: &[u8], before: &[u8], phase: usize, step: usize) -> Vec<(usize, usize)> {
        let mut out = smallvec::SmallVec::new();
        differing_runs(now, before, phase, step, &mut out);
        out.into_vec()
    }

    #[test]
    fn differing_records_are_found_and_merged_where_they_meet() {
        let before = vec![7u8; 4096];
        let mut now = before.clone();
        assert!(runs(&now, &before, 0, 32).is_empty());
        now[33] = 1; // record 1
        now[64] = 1; // record 2, next to it
        now[1000] = 1; // record 31
        now[4095] = 1; // the last record
        assert_eq!(
            runs(&now, &before, 0, 32),
            vec![(32, 96), (992, 1024), (4064, 4096)]
        );
        // Records starting 8 bytes before the page: the first is cut to it.
        let mut now = before.clone();
        now[3] = 9;
        now[24] = 9;
        assert_eq!(runs(&now, &before, 8, 32), vec![(0, 56)]);
        now[24] = 7;
        assert_eq!(runs(&now, &before, 8, 32), vec![(0, 24)]);
        // A change across a block's end: the record over it once.
        let mut now = before.clone();
        now[511] = 2;
        now[512] = 2;
        assert_eq!(runs(&now, &before, 0, 32), vec![(480, 544)]);
    }

    #[test]
    fn a_page_is_checked_whole_first_then_only_where_it_changed() {
        let snaps = Snapshots::default();
        let mut page = vec![0u8; 65536];
        let mut seen = Vec::new();
        snaps.sync_page(0x10000, &page, 0, 32, |a, b| seen.push((a, b)));
        assert_eq!(seen, vec![(0, 65536)], "the first read is checked whole");
        seen.clear();
        snaps.sync_page(0x10000, &page, 0, 32, |a, b| seen.push((a, b)));
        assert!(seen.is_empty(), "unchanged: nothing checked");
        page[40] = 1;
        page[40_000] = 1;
        snaps.sync_page(0x10000, &page, 0, 32, |a, b| seen.push((a, b)));
        assert_eq!(seen, vec![(32, 64), (40_000, 40_032)]);
        seen.clear();
        snaps.sync_page(0x10000, &page, 0, 32, |a, b| seen.push((a, b)));
        assert!(seen.is_empty(), "the changed bytes were kept");
        // In place: the same against title memory (here our own).
        page[64] = 3;
        page[65_535] = 3;
        seen.clear();
        assert!(
            !snaps.sync_page_in_place(0x10000 + 32, page.as_ptr(), 65536 - 32, 0, 32, |_, _, _| {}),
            "none of the bytes from there"
        );
        let mut got = Vec::new();
        assert!(
            snaps.sync_page_in_place(0x10000, page.as_ptr(), 65536, 0, 32, |a, b, bytes| {
                assert_eq!(bytes, &page[a..b]);
                got.push((a, b));
            })
        );
        assert_eq!(
            got,
            vec![(64, 128), (65_472, 65_536)],
            "the records over the 64-byte blocks that changed"
        );
        got.clear();
        assert!(
            snaps.sync_page_in_place(0x10000, page.as_ptr(), 65536, 0, 32, |a, b, _| got
                .push((a, b)))
        );
        assert!(got.is_empty(), "kept");
        // A page that faults part way: nothing checked, the snapshot dropped.
        {
            use windows_sys::Win32::System::Memory::{
                MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc,
                VirtualProtect,
            };
            // SAFETY: a fresh allocation of ours, kept.
            let p = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    2 * 65536,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            }
            .cast::<u8>();
            assert!(!p.is_null());
            let mut old = 0;
            // SAFETY: the second half of the 128 KiB just allocated.
            let protected =
                unsafe { VirtualProtect(p.add(65536).cast(), 65536, PAGE_NOACCESS, &mut old) };
            assert_ne!(protected, 0);
            let snaps = Snapshots::default();
            snaps.sync_page(0x40000, &[1u8; 65536], 0, 32, |_, _| {});
            assert!(!snaps.sync_page_in_place(
                0x40000,
                p.wrapping_add(32),
                65536,
                0,
                32,
                |_, _, _| panic!("checked")
            ));
            let mut seen = Vec::new();
            snaps.sync_page(0x40000, &[1u8; 65536], 0, 32, |a, b| seen.push((a, b)));
            assert_eq!(seen, vec![(0, 65536)], "checked whole again");
        }
        // A check from elsewhere in the page replaces the snapshot.
        seen.clear();
        snaps.sync_page(0x10000 + 4096, &page[4096..], 0, 32, |a, b| {
            seen.push((a, b))
        });
        assert_eq!(seen, vec![(0, 65536 - 4096)]);
        seen.clear();
        snaps.sync_page(0x10000, &page, 0, 32, |a, b| seen.push((a, b)));
        assert_eq!(
            seen,
            vec![(0, 65536)],
            "from its start again: checked whole"
        );
        seen.clear();
        snaps.forget(0x10000 + 5);
        snaps.sync_page(0x10000, &page, 0, 32, |a, b| seen.push((a, b)));
        assert_eq!(seen, vec![(0, 65536)], "forgotten: checked whole");
        seen.clear();
        // Another length (a page cut to the heap's end now): whole again.
        snaps.sync_page(0x10000, &page[..4096], 0, 32, |a, b| seen.push((a, b)));
        assert_eq!(seen, vec![(0, 4096)]);
    }
}
