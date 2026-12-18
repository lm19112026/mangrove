//! Conformance and timing tests for Wine's page-protection scan (`get_vprot_range_size`) behind
//! VirtualQuery, NtQueryVirtualMemory(MemoryRegionInformation) and VirtualProtect.
//!
//! The ntdll patch `ntdll-vprot-range-summary.patch` keeps a per-chunk summary of the protection bytes.
//! These tests check that it changes no result:
//!
//! * `random_ops_match_model`: 20,000 seeded random operations on a 64 GiB reservation, a 4 GiB SEC_RESERVE
//!   view, a 4 GiB SEC_COMMIT view and a write-watched allocation. Every 100 operations every region is
//!   walked with VirtualQuery (and MemoryRegionInformation) and compared with a model kept by the test.
//!   The walks are written, relative to each region's base, to the file named by `VQ_OUT`. The same seed
//!   on two Wine builds must give identical files (`cmp`).
//! * `query_timing`: the first and the following queries of a 64 GiB uniform run.
//! * `flip_latency_while_querying`: a 64 KiB VirtualProtect flip while another thread loops queries.
//! * `write_watch_fault_path`: writes to write-watched pages, then queries and GetWriteWatch.
//!
//! All of them are `#[ignore]`d (they need the Wine builds to compare): run with `--ignored --nocapture`,
//! one at a time. Environment: `VQ_SEED` (default 1), `VQ_OPS` (default 20000), `VQ_OUT` (walk file),
//! `VQ_BREAK` (set when the Wine under test is deliberately broken: the test then expects a mismatch).
//! Address space of the 64 GiB reservation is only reserved; the test never commits more than 2 GiB of it
//! and never touches more than a few MiB.

#![cfg(windows)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
use windows_sys::Win32::System::Memory::{
    CreateFileMappingW, FILE_MAP_WRITE, GetWriteWatch, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE,
    MEM_RESERVE, MEMORY_BASIC_INFORMATION, MapViewOfFile, PAGE_GUARD, PAGE_NOACCESS, PAGE_READONLY,
    PAGE_READWRITE, ResetWriteWatch, SEC_COMMIT, SEC_RESERVE, VirtualAlloc, VirtualFree,
    VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const PAGE: u64 = 4096;
const GIB: u64 = 1 << 30;
const MEM_WRITE_WATCH: u32 = 0x20_0000;
const WRITE_WATCH_FLAG_RESET: u32 = 1;
/// Cap of the pages the test keeps committed in the private reservation (2 GiB).
const COMMIT_CAP_PAGES: u64 = 2 * GIB / PAGE;

// ---------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // splitmix64
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `lo..=hi`.
    fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next() % (hi - lo + 1)
    }
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn query(addr: u64) -> MEMORY_BASIC_INFORMATION {
    // SAFETY: a plain query of the address space; the buffer is a valid MEMORY_BASIC_INFORMATION.
    unsafe {
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        let n = VirtualQuery(
            addr as *const _,
            &mut mbi,
            std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
        );
        assert!(n != 0, "VirtualQuery({addr:#x}) failed: {}", io::Error::last_os_error());
        mbi
    }
}

fn protect(addr: u64, len: u64, prot: u32) {
    let mut old = 0u32;
    // SAFETY: a protection change of a range this test owns.
    let ok = unsafe { VirtualProtect(addr as *const _, len as usize, prot, &mut old) };
    assert!(ok != 0, "VirtualProtect({addr:#x}, {len:#x}, {prot:#x}): {}", io::Error::last_os_error());
}

type NtQueryVirtualMemory = unsafe extern "system" fn(
    HANDLE,
    *const core::ffi::c_void,
    u32,
    *mut core::ffi::c_void,
    usize,
    *mut usize,
) -> i32;

#[repr(C)]
#[derive(Default, Clone, Copy)]
struct RegionInformation {
    allocation_base: usize,
    allocation_protect: u32,
    region_type: u32,
    region_size: usize,
    commit_size: usize,
}

fn nt_query() -> NtQueryVirtualMemory {
    // SAFETY: ntdll is always loaded; the signature is that of the documented native call.
    unsafe {
        let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
        let f = GetProcAddress(ntdll, c"NtQueryVirtualMemory".as_ptr().cast()).expect("NtQueryVirtualMemory");
        std::mem::transmute(f)
    }
}

/// MemoryRegionInformation (class 3): size and committed size of the allocation that contains `addr`.
fn region_information(addr: u64) -> RegionInformation {
    let mut info = RegionInformation::default();
    let mut ret = 0usize;
    // SAFETY: the buffer has the size passed.
    let status = unsafe {
        nt_query()(
            GetCurrentProcess(),
            addr as *const _,
            3,
            (&mut info as *mut RegionInformation).cast(),
            std::mem::size_of::<RegionInformation>(),
            &mut ret,
        )
    };
    assert!(status >= 0, "NtQueryVirtualMemory(MemoryRegionInformation, {addr:#x}) = {status:#x}");
    info
}

// ---------------------------------------------------------------------------------------------
// The model: state of every page of a region, as an interval map of change points
// ---------------------------------------------------------------------------------------------

/// What VirtualQuery reports for a page: `(State, Protect)` packed. Free pages do not occur inside a region.
const RESERVED: u32 = 0x2000 << 16; // MEM_RESERVE, protect 0
const fn committed(prot: u32) -> u32 {
    (0x1000 << 16) | prot // MEM_COMMIT
}

#[derive(Clone)]
struct Model {
    /// Start page -> value, up to the next key. The first key is 0.
    map: BTreeMap<u64, u32>,
    pages: u64,
    committed_pages: u64,
}

impl Model {
    fn new(pages: u64, value: u32) -> Self {
        let mut map = BTreeMap::new();
        map.insert(0, value);
        let committed_pages = if value >> 16 == 0x1000 { pages } else { 0 };
        Model { map, pages, committed_pages }
    }

    fn value_at(&self, page: u64) -> u32 {
        *self.map.range(..=page).next_back().expect("first key").1
    }

    /// Whether every page of `[a, b)` satisfies `pred`.
    fn all(&self, a: u64, b: u64, pred: impl Fn(u32) -> bool) -> bool {
        if !pred(self.value_at(a)) {
            return false;
        }
        self.map.range(a + 1..b).all(|(_, v)| pred(*v))
    }

    /// Number of pages of `[a, b)` that are committed.
    fn count_committed(&self, a: u64, b: u64) -> u64 {
        let mut n = 0;
        let mut cur = a;
        let mut val = self.value_at(a);
        for (&k, &v) in self.map.range(a + 1..b) {
            if val >> 16 == 0x1000 {
                n += k - cur;
            }
            cur = k;
            val = v;
        }
        if val >> 16 == 0x1000 {
            n += b - cur;
        }
        n
    }

    fn assign(&mut self, a: u64, b: u64, val: u32) {
        assert!(a < b && b <= self.pages);
        self.committed_pages -= self.count_committed(a, b);
        if val >> 16 == 0x1000 {
            self.committed_pages += b - a;
        }
        let after = if b < self.pages { Some(self.value_at(b)) } else { None };
        let keys: Vec<u64> = self.map.range(a..b).map(|(k, _)| *k).collect();
        for k in keys {
            self.map.remove(&k);
        }
        self.map.insert(a, val);
        if let Some(v) = after {
            self.map.insert(b, v);
        }
    }

    /// A random committed run `[a, b)` of the model (not merged: one change-point interval).
    fn random_committed_run(&self, rng: &mut Rng) -> Option<(u64, u64)> {
        let runs: Vec<(u64, u64)> = self
            .map
            .iter()
            .zip(self.map.keys().skip(1).copied().chain(std::iter::once(self.pages)))
            .filter(|((_, v), _)| **v >> 16 == 0x1000)
            .map(|((k, _), end)| (*k, end))
            .collect();
        if runs.is_empty() {
            None
        } else {
            Some(runs[rng.range(0, runs.len() as u64 - 1) as usize])
        }
    }

    /// The runs of equal value, merged, as `(start page, pages, value)`.
    fn runs(&self) -> Vec<(u64, u64, u32)> {
        let mut out: Vec<(u64, u64, u32)> = Vec::new();
        let mut it = self.map.iter().peekable();
        while let Some((&k, &v)) = it.next() {
            let end = it.peek().map(|(k2, _)| **k2).unwrap_or(self.pages);
            match out.last_mut() {
                Some(last) if last.2 == v => last.1 += end - k,
                _ => out.push((k, end - k, v)),
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// Regions
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Private,
    MappedReserve,
    MappedCommit,
}

struct Region {
    name: &'static str,
    kind: Kind,
    base: u64,
    pages: u64,
    model: Model,
}

fn create_section(bytes: u64, flags: u32) -> HANDLE {
    // SAFETY: a new anonymous paging-file-backed section.
    let h = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            ptr::null(),
            PAGE_READWRITE | flags,
            (bytes >> 32) as u32,
            bytes as u32,
            ptr::null(),
        )
    };
    assert!(!h.is_null(), "CreateFileMapping({bytes:#x}, {flags:#x}): {}", io::Error::last_os_error());
    h
}

fn map_view(section: HANDLE, bytes: u64) -> u64 {
    // SAFETY: the section holds `bytes` bytes.
    let v = unsafe { MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes as usize) };
    assert!(!v.Value.is_null(), "MapViewOfFile({bytes:#x}): {}", io::Error::last_os_error());
    v.Value as u64
}

fn make_regions() -> Vec<Region> {
    // SAFETY: address space only; nothing is committed here.
    let private = unsafe { VirtualAlloc(ptr::null(), (64 * GIB) as usize, MEM_RESERVE, PAGE_NOACCESS) } as u64;
    assert!(private != 0, "reserve 64 GiB: {}", io::Error::last_os_error());
    let sec_r = create_section(4 * GIB, SEC_RESERVE);
    let rv = map_view(sec_r, 4 * GIB);
    let sec_c = create_section(4 * GIB, SEC_COMMIT);
    let cv = map_view(sec_c, 4 * GIB);
    // The section handles stay open for the life of the process.
    vec![
        Region { name: "private64", kind: Kind::Private, base: private, pages: 64 * GIB / PAGE, model: Model::new(64 * GIB / PAGE, RESERVED) },
        Region { name: "reserve4", kind: Kind::MappedReserve, base: rv, pages: 4 * GIB / PAGE, model: Model::new(4 * GIB / PAGE, RESERVED) },
        Region { name: "commit4", kind: Kind::MappedCommit, base: cv, pages: 4 * GIB / PAGE, model: Model::new(4 * GIB / PAGE, committed(PAGE_READWRITE)) },
    ]
}

const PROTECTS: [u32; 4] = [PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_READONLY | PAGE_GUARD];

/// One random operation on a region. Returns a short description for the log.
fn random_op(rng: &mut Rng, r: &mut Region, wins: &mut u32) -> String {
    let max_len = match r.kind {
        Kind::Private => 50_000,
        _ => 20_000,
    };
    let len = if rng.range(0, 3) == 0 { rng.range(1, 16) } else { rng.range(1, max_len) };
    let len = len.min(r.pages);
    // Some operations aim at an edge of the region or at a chunk (4096 pages) boundary.
    let start = match rng.range(0, 5) {
        0 => 0,
        1 => r.pages - len,
        2 => {
            let chunk = rng.range(0, r.pages / 4096 - 1) * 4096;
            chunk.saturating_sub(rng.range(0, len)).min(r.pages - len)
        }
        _ => rng.range(0, r.pages - len),
    };
    let pick = rng.range(0, 99);
    let (mut a, mut b) = (start, start + len);
    // Most operations after the commits aim at a committed run, or they would find nothing to change.
    if pick >= 30 && rng.range(0, 99) < 60
        && let Some((ra, rb)) = r.model.random_committed_run(rng) {
            a = ra + rng.range(0, rb - ra - 1);
            b = (a + len).min(rb);
        }
    let len = b - a;
    let (addr, bytes) = (r.base + a * PAGE, len * PAGE);
    let prot = PROTECTS[rng.range(0, 3) as usize];
    match r.kind {
        Kind::Private => {
            if pick < 30 && r.model.committed_pages + len <= COMMIT_CAP_PAGES {
                // Commit: VirtualAlloc keeps the protection of committed pages and gives a new one to the others.
                // Keep it exact by committing runs that are entirely reserved, or entirely committed.
                let all_reserved = r.model.all(a, b, |v| v == RESERVED);
                let all_committed = r.model.all(a, b, |v| v >> 16 == 0x1000);
                if all_reserved {
                    let p = if prot & PAGE_GUARD != 0 { PAGE_READWRITE } else { prot };
                    // SAFETY: a commit inside our reservation.
                    let got = unsafe { VirtualAlloc(addr as *const _, bytes as usize, MEM_COMMIT, p) };
                    assert_eq!(got as u64, addr, "commit {addr:#x}+{bytes:#x}: {}", io::Error::last_os_error());
                    r.model.assign(a, b, committed(p));
                    return format!("commit {a} {len} {p:#x}");
                }
                if all_committed {
                    return format!("noop {a} {len}");
                }
            }
            if pick < 45 {
                // Decommit. A range with reserved pages is allowed: they stay reserved.
                // SAFETY: a decommit inside our reservation.
                let ok = unsafe { VirtualFree(addr as *mut _, bytes as usize, MEM_DECOMMIT) };
                assert!(ok != 0, "decommit {addr:#x}+{bytes:#x}: {}", io::Error::last_os_error());
                r.model.assign(a, b, RESERVED);
                return format!("decommit {a} {len}");
            }
            if r.model.all(a, b, |v| v >> 16 == 0x1000) {
                let (len2, b2) = if pick < 80 { (len.min(4096), b.min(a + 4096)) } else { (len, b) };
                protect(r.base + a * PAGE, len2 * PAGE, prot);
                r.model.assign(a, b2, committed(prot));
                return format!("protect {a} {len2} {prot:#x}");
            }
            // Title-like guard flip: 16 pages, flipped read-only and back.
            let fa = a & !15;
            let fb = (fa + 16).min(r.pages);
            if r.model.all(fa, fb, |v| v >> 16 == 0x1000) {
                let old = r.model.value_at(fa);
                if r.model.all(fa, fb, |v| v == old) {
                    protect(r.base + fa * PAGE, (fb - fa) * PAGE, PAGE_READONLY);
                    if rng.range(0, 1) == 0 {
                        protect(r.base + fa * PAGE, (fb - fa) * PAGE, old & 0xffff);
                        return format!("flip-back {fa}");
                    }
                    r.model.assign(fa, fb, committed(PAGE_READONLY));
                    return format!("flip {fa}");
                }
            }
            "skip".into()
        }
        Kind::MappedCommit => {
            // Protection changes only; the pages are always committed.
            let (len2, b2) = if pick < 70 { (len.min(4096), b.min(a + 4096)) } else { (len, b) };
            protect(r.base + a * PAGE, len2 * PAGE, prot);
            r.model.assign(a, b2, committed(prot));
            format!("protect {a} {len2} {prot:#x}")
        }
        Kind::MappedReserve => {
            if pick < 45 && r.model.all(a, b, |v| v == RESERVED) {
                // Commit a run of the section's view (commits a whole run on Wine, never decommitted).
                let p = if prot & PAGE_GUARD != 0 { PAGE_READWRITE } else { prot };
                // SAFETY: a commit inside our view.
                let got = unsafe { VirtualAlloc(addr as *const _, bytes as usize, MEM_COMMIT, p) };
                if got as u64 == addr {
                    r.model.assign(a, b, committed(p));
                    *wins += 1;
                    return format!("commit {a} {len} {p:#x}");
                }
                return format!("commit-failed {a} {len}");
            }
            if r.model.all(a, b, |v| v >> 16 == 0x1000) {
                protect(addr, bytes, prot);
                r.model.assign(a, b, committed(prot));
                return format!("protect {a} {len} {prot:#x}");
            }
            "skip".into()
        }
    }
}

/// Walks a region with VirtualQuery from its base to its end and appends the runs (relative to the base).
/// Also compares the walk to the model.
fn walk(r: &Region, out: &mut String, step: u64, model_ok: &mut bool) {
    let end = r.base + r.pages * PAGE;
    let mut cur = r.base;
    let mut walked: Vec<(u64, u64, u32)> = Vec::new();
    while cur < end {
        let m = query(cur);
        assert_eq!(m.BaseAddress as u64, cur, "BaseAddress");
        assert_eq!(m.AllocationBase as u64, r.base, "AllocationBase of {} at +{:#x}", r.name, cur - r.base);
        let _ = writeln!(
            out,
            "{} {step} +{:#x} size {:#x} alloc +{:#x} allocprot {:#x} state {:#x} prot {:#x} type {:#x}",
            r.name,
            cur - r.base,
            m.RegionSize,
            m.AllocationBase as u64 - r.base,
            m.AllocationProtect,
            m.State,
            m.Protect,
            m.Type
        );
        walked.push(((cur - r.base) / PAGE, m.RegionSize as u64 / PAGE, (m.State << 16) | m.Protect));
        if m.RegionSize == 0 || cur + m.RegionSize as u64 > end || walked.len() > 4_000_000 {
            // A wrong answer (a stale summary): stop the walk and let the comparison report it.
            *model_ok = false;
            eprintln!("MODEL MISMATCH {} step {step}: region of size {:#x} at +{:#x}", r.name, m.RegionSize, cur - r.base);
            cur = end;
            break;
        }
        cur += m.RegionSize as u64;
    }
    assert_eq!(cur, end, "{} walk ends at the region end", r.name);
    // Wine may split a run of reserved pages (the old protection bits stay in its table); merge equal neighbours.
    let mut merged: Vec<(u64, u64, u32)> = Vec::new();
    for w in walked {
        match merged.last_mut() {
            Some(l) if l.2 == w.2 => l.1 += w.1,
            _ => merged.push(w),
        }
    }
    let walked = merged;
    let expected = r.model.runs();
    if walked != expected {
        *model_ok = false;
        let n = walked.iter().zip(&expected).position(|(w, e)| w != e).unwrap_or(walked.len().min(expected.len()));
        eprintln!(
            "MODEL MISMATCH {} step {step}: run {n}: walked {:?} expected {:?} ({} vs {} runs)",
            r.name,
            walked.get(n),
            expected.get(n),
            walked.len(),
            expected.len()
        );
    }
    // MemoryRegionInformation: the allocation size and the committed bytes.
    let info = region_information(r.base);
    let _ = writeln!(
        out,
        "{} {step} region-info base +{:#x} prot {:#x} type {:#x} size {:#x} commit {:#x}",
        r.name,
        info.allocation_base as u64 - r.base,
        info.allocation_protect,
        info.region_type,
        info.region_size,
        info.commit_size
    );
    // Wine reports the committed size of a private allocation (0 for views): the model is compared for the
    // private one, the views across Wines only.
    if r.kind == Kind::Private && info.commit_size as u64 != r.model.committed_pages * PAGE {
        *model_ok = false;
        eprintln!(
            "MODEL MISMATCH {} step {step}: region information commit {:#x}, model {:#x}",
            r.name,
            info.commit_size,
            r.model.committed_pages * PAGE
        );
    }
}

fn random_query_points(rng: &mut Rng, r: &Region, out: &mut String, step: u64) {
    for _ in 0..8 {
        let page = rng.range(0, r.pages - 1);
        let m = query(r.base + page * PAGE);
        let _ = writeln!(
            out,
            "{} {step} at +{:#x}: base +{:#x} size {:#x} state {:#x} prot {:#x} type {:#x}",
            r.name,
            page * PAGE,
            m.BaseAddress as u64 - r.base,
            m.RegionSize,
            m.State,
            m.Protect,
            m.Type
        );
    }
}

#[test]
#[ignore = "manual: compare the walk file between two Wine builds"]
fn random_ops_match_model() {
    let seed = env_u64("VQ_SEED", 1);
    let ops = env_u64("VQ_OPS", 20_000);
    let breaking = std::env::var("VQ_BREAK").is_ok();
    let mut rng = Rng(seed);
    let mut regions = make_regions();
    let mut out = String::new();
    let mut model_ok = true;
    let mut log = String::new();
    let mut commits_won = 0u32;
    eprintln!("vquery seed {seed} ops {ops}");
    for step in 0..ops {
        let pick = rng.range(0, 99);
        // The private reservation gets most of the operations.
        let idx = if pick < 60 { 0 } else if pick < 80 { 1 } else { 2 };
        let desc = random_op(&mut rng, &mut regions[idx], &mut commits_won);
        if step % 1000 == 0 {
            eprintln!("step {step}: {} {desc}", regions[idx].name);
        }
        if log.len() < 1 << 20 {
            let _ = writeln!(log, "{step} {} {desc}", regions[idx].name);
        }
        if (step + 1) % 100 == 0 {
            for r in &regions {
                walk(r, &mut out, step + 1, &mut model_ok);
                random_query_points(&mut rng, r, &mut out, step + 1);
            }
        }
    }
    eprintln!("sec_reserve commits {commits_won}, private committed pages {}", regions[0].model.committed_pages);
    if let Ok(path) = std::env::var("VQ_OUT") {
        std::fs::write(&path, &out).expect("write the walk file");
        let log_path = format!("{path}.ops");
        std::fs::write(log_path, &log).expect("write the op log");
    }
    if breaking {
        // The Wine under test has a summary reset removed on purpose: the model must see a difference.
        assert!(!model_ok, "the deliberately broken Wine matched the model");
        eprintln!("NEGATIVE TEST: mismatch against the model found, as required");
    } else {
        assert!(model_ok, "walks differ from the model");
    }
}

// ---------------------------------------------------------------------------------------------
// Timing
// ---------------------------------------------------------------------------------------------

fn micros(d: Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

#[test]
#[ignore = "manual timing"]
fn query_timing() {
    // 64 GiB uniform reserved run.
    // SAFETY: address space only.
    let base = unsafe { VirtualAlloc(ptr::null(), (64 * GIB) as usize, MEM_RESERVE, PAGE_NOACCESS) } as u64;
    assert!(base != 0);
    let mut report = String::new();
    let mut run = |name: &str, base: u64, expect: u64| {
        let t = Instant::now();
        let m = query(base);
        let first = micros(t.elapsed());
        assert_eq!(m.RegionSize as u64, expect, "{name}: region size");
        let mut samples: Vec<f64> = (0..1000)
            .map(|_| {
                let t = Instant::now();
                let m = query(base);
                let d = micros(t.elapsed());
                assert_eq!(m.RegionSize as u64, expect);
                d
            })
            .collect();
        let max = samples.iter().cloned().fold(0.0, f64::max);
        let med = median(&mut samples);
        let _ = writeln!(report, "TIMING {name}: first {first:.1} us, median of next 1000 {med:.1} us, max {max:.1} us");
        med
    };
    let med_reserved = run("64 GiB uniform reserved run", base, 64 * GIB);
    // A committed read-write run: a few GiB only (nothing is touched), scaled by the caller.
    // SAFETY: a 4 GiB commit that is never touched.
    let c = unsafe { VirtualAlloc(ptr::null(), (4 * GIB) as usize, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
    assert!(c != 0, "commit 4 GiB: {}", io::Error::last_os_error());
    let med_committed = run("4 GiB committed read-write run", c, 4 * GIB);
    let sec = create_section(4 * GIB, SEC_COMMIT);
    let v = map_view(sec, 4 * GIB);
    let med_view = run("4 GiB SEC_COMMIT view", v, 4 * GIB);
    eprintln!("{report}");
    // SAFETY: releases what this test created.
    unsafe {
        VirtualFree(c as *mut _, 0, MEM_RELEASE);
        VirtualFree(base as *mut _, 0, MEM_RELEASE);
        CloseHandle(sec);
    }
    if let Ok(limit) = std::env::var("VQ_MAX_MEDIAN_US") {
        let limit: f64 = limit.parse().unwrap();
        for (n, m) in [("reserved", med_reserved), ("committed", med_committed), ("view", med_view)] {
            assert!(m <= limit, "median query of the {n} run is {m:.1} us, above {limit} us");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Contention
// ---------------------------------------------------------------------------------------------

#[test]
#[ignore = "manual timing"]
fn flip_latency_while_querying() {
    // SAFETY: address space only.
    let big = unsafe { VirtualAlloc(ptr::null(), (64 * GIB) as usize, MEM_RESERVE, PAGE_NOACCESS) } as u64;
    assert!(big != 0);
    // SAFETY: a small committed block for the flips.
    let small = unsafe { VirtualAlloc(ptr::null(), 4 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as u64;
    assert!(small != 0);
    let secs = env_u64("VQ_SECS", 2);
    let stop = AtomicBool::new(false);
    let mut lat: Vec<f64> = Vec::new();
    let mut queries = 0u64;
    std::thread::scope(|s| {
        let h = s.spawn(|| {
            let mut n = 0u64;
            let idle = std::env::var("VQ_NOQUERY").is_ok(); // noise floor: no query thread load
            while !stop.load(Ordering::Relaxed) {
                if idle {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                }
                let m = query(big);
                assert_eq!(m.RegionSize as u64, 64 * GIB);
                n += 1;
            }
            n
        });
        let end = Instant::now() + Duration::from_secs(secs);
        let mut i = 0u64;
        while Instant::now() < end {
            let a = small + (i % 64) * 65536;
            let t = Instant::now();
            protect(a, 65536, PAGE_READONLY);
            lat.push(micros(t.elapsed()));
            let t = Instant::now();
            protect(a, 65536, PAGE_READWRITE);
            lat.push(micros(t.elapsed()));
            i += 1;
        }
        stop.store(true, Ordering::Relaxed);
        queries = h.join().unwrap();
    });
    lat.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let max = lat[lat.len() - 1];
    let p99 = lat[lat.len() * 99 / 100];
    let p50 = lat[lat.len() / 2];
    eprintln!(
        "CONTENTION flips {} (64 KiB each), p50 {p50:.1} us, p99 {p99:.1} us, max {max:.1} us; the query thread made {queries} queries of the 64 GiB run",
        lat.len()
    );
    if let Ok(limit) = std::env::var("VQ_MAX_FLIP_US") {
        let limit: f64 = limit.parse().unwrap();
        assert!(max <= limit, "longest flip {max:.1} us above {limit} us");
    }
}

// ---------------------------------------------------------------------------------------------
// Fault path
// ---------------------------------------------------------------------------------------------

#[test]
#[ignore = "manual: compare the output between two Wine builds"]
fn write_watch_fault_path() {
    let seed = env_u64("VQ_SEED", 1);
    let mut rng = Rng(seed ^ 0x5757);
    let size = GIB;
    // SAFETY: committed, write-watched; only a few thousand pages are touched.
    let base = unsafe {
        VirtualAlloc(ptr::null(), size as usize, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
    } as u64;
    assert!(base != 0, "write-watched alloc: {}", io::Error::last_os_error());
    let pages = size / PAGE;
    let mut out = String::new();
    let mut dirty: std::collections::BTreeSet<u64> = Default::default();
    for round in 0..200u64 {
        // Touch some pages, with a few protection flips in between so the vprot bytes are not uniform.
        for _ in 0..rng.range(1, 40) {
            let p = rng.range(0, pages - 1);
            // SAFETY: the page is committed and writable.
            unsafe { ((base + p * PAGE) as *mut u8).write_volatile(1) };
            dirty.insert(p);
        }
        if round % 5 == 0 {
            let p = rng.range(0, pages - 64);
            protect(base + p * PAGE, 16 * PAGE, PAGE_READONLY);
            protect(base + p * PAGE, 16 * PAGE, PAGE_READWRITE);
        }
        let m = query(base + rng.range(0, pages - 1) * PAGE);
        let _ = writeln!(out, "round {round} query size {:#x} prot {:#x}", m.RegionSize, m.Protect);
        let m = query(base);
        let _ = writeln!(out, "round {round} base query size {:#x} state {:#x} prot {:#x}", m.RegionSize, m.State, m.Protect);
        // Read the write watch without reset, then reset it every other round.
        let reset = round % 2 == 1;
        let mut addrs = vec![ptr::null_mut(); 1 << 16];
        let mut count = addrs.len();
        let mut gran = 0u32;
        // SAFETY: the buffers have the sizes passed.
        let rc = unsafe {
            GetWriteWatch(
                if reset { WRITE_WATCH_FLAG_RESET } else { 0 },
                base as *const _,
                size as usize,
                addrs.as_mut_ptr(),
                &mut count,
                &mut gran,
            )
        };
        assert_eq!(rc, 0, "GetWriteWatch");
        assert_eq!(gran as u64, PAGE);
        let got: std::collections::BTreeSet<u64> = addrs[..count].iter().map(|a| (*a as u64 - base) / PAGE).collect();
        assert_eq!(got, dirty, "round {round}: write watch differs from the touched pages");
        let _ = writeln!(out, "round {round} watch {} pages, first {:?}", count, got.iter().next());
        if reset {
            dirty.clear();
        }
        if round % 17 == 16 {
            // SAFETY: a reset of our own allocation.
            assert_eq!(unsafe { ResetWriteWatch(base as *const _, size as usize) }, 0);
            dirty.clear();
        }
        let m = query(base);
        let _ = writeln!(out, "round {round} after base query size {:#x} prot {:#x}", m.RegionSize, m.Protect);
    }
    if let Ok(path) = std::env::var("VQ_OUT") {
        std::fs::write(format!("{path}.ww"), &out).expect("write the write-watch file");
    }
    // SAFETY: releases our allocation.
    unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
}
