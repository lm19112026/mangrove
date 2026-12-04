//! The load's freeze, replayed at the title's scale (six GTA runs of
//! direct memory): while loading, direct memory asks for one
//! batch of about 60,000 tiles (407 runs, the longest 4,043 tiles, 73 calls
//! of at most 1,024) that also maps a heap of 710 MB for the first time.
//! The batch's own calls take 20 to 43 ms; the next mapping, of 3 tiles,
//! then waits 6.7 to 9.3 s (40 s in one run), and residency commits of one
//! allocation take seconds and end with it. The whole Mac froze.
//!
//! What it takes here: many mapped pages and an idle queue.
//! With 180,000 pages loaded (`MANGROVE_TEST_FREEZE_LOAD`, as the title's
//! first batch of 179,597 tiles over its heaps), read on the GPU, and then
//! nothing on our queue for a couple of seconds, every mapping waits 10 to
//! 13 s, of any buffer (120,000 pages: 4 s; 60,000: none), with no batch
//! at all (case `none`). Work on the queue at least once a second keeps it
//! away (`MANGROVE_TEST_FREEZE_KEEP_MS`, or d3d12's `MANGROVE_D3D12_GPU_KEEP`).
//!
//! One case a process (`MANGROVE_TEST_FREEZE`, memory: 4 GiB of old heaps,
//! 710 MiB new), after a load that maps 60,000 fresh pages (or more) of 32
//! GiB of reserved buffers (one, or windows of `MANGROVE_TEST_FREEZE_WINDOW`
//! pages) onto four heaps of 1 GiB and reads them on the GPU:
//!
//! - `none`: no batch;
//! - `first`: only the first mapping of the new heap (1,359 tiles, fresh);
//! - `remap`: only the 59,663 tiles in 407 runs, remapped onto other tiles
//!   of the old heaps (`MANGROVE_TEST_FREEZE_FRESH=1`: onto pages that showed
//!   nothing, `NO_HAZARD`);
//! - `both` (the default): the remap, then the new heap's tiles, in one
//!   batch as the title asks for them (`MANGROVE_TEST_FREEZE_NEW_FIRST=1`:
//!   the new heap's tiles first).
//!
//! Single-tile mappings are timed every 50 ms for
//! `MANGROVE_TEST_FREEZE_BEFORE_SECS` (1) before the batch and, after a
//! submission that reads through the new mappings,
//! `MANGROVE_TEST_FREEZE_SECS` (12) after it: a page of the same buffer onto
//! an old heap (A), a page of a second reserved buffer onto a small heap of
//! its own (B), and, where the new heap was mapped, a page of the same
//! buffer onto it (C). `MANGROVE_TEST_FREEZE_READS=0` leaves the reads out,
//! `MANGROVE_TEST_FREEZE_ALLOCS` puts that many buffers in the residency set
//! and one more each round, `MANGROVE_TEST_FREEZE_HEAP_TILES` makes the
//! heaps smaller, `MANGROVE_TEST_FREEZE_CHUNK` the calls.
//!
//! As in the title, `MANGROVE_TEST_FREEZE_ALIAS=1` (`2`: twice) maps every
//! heap's memory a second time at an address of its own (`mach_vm_remap`,
//! shared, as mangrove-gpu's `alias` puts heap pages at the title's
//! addresses) and the title's writes go there; `MANGROVE_TEST_FREEZE_WRITER=1`
//! adds a thread that writes through those aliases all along, and
//! `MANGROVE_TEST_FREEZE_GUARD=1` one that write-protects and opens pages of
//! them as the write guards do. None of them was needed for the freeze.
//!
//! Ignored in the suite (memory and time): run it alone with `--ignored`,
//! with direct memory's switches (`MANGROVE_D3D12_TILES_CPU_WAIT=2` and
//! the rest), one case at a time; `MANGROVE_TEST_FREEZE_MAX_MS`
//! makes it fail when a probe took longer. Skipped without tiles unless
//! `MANGROVE_TEST_NO_SKIP=1`.

#![cfg(windows)]

#[path = "common/buffers.rs"]
mod common;

use std::time::{Duration, Instant};

use common::*;
use windows::Win32::Graphics::Direct3D12::*;

const TILE: u64 = 64 << 10;
/// Old heaps and their tiles: 4 GiB.
const OLD_HEAPS: usize = 4;
/// (`MANGROVE_TEST_FREEZE_HEAP_TILES`: fewer, each tile then shown at more
/// pages.)
fn old_tiles() -> u32 {
    std::env::var("MANGROVE_TEST_FREEZE_HEAP_TILES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16_384u32)
        .clamp(1_024, 16_384)
}
/// The new heap: 710 MiB, of which the batch maps 1,359 tiles.
const NEW_TILES: u32 = 11_360;
const NEW_MAPPED: u32 = 1_359;
/// The reserved buffer: 32 GiB of pages.
const PAGES: u32 = 524_288;
/// Pages the load maps.
/// (`MANGROVE_TEST_FREEZE_LOAD`: more, up to 280,000, each heap tile then
/// shown at several pages, as the title's first batch of 179,597 tiles
/// does over its heaps.)
fn loaded() -> u32 {
    std::env::var("MANGROVE_TEST_FREEZE_LOAD")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60_000u32)
        .clamp(60_000, 280_000)
}
/// The remap: tiles, runs, the longest run.
const REMAP_TILES: u32 = 59_663;
const REMAP_RUNS: u32 = 407;
const LONGEST: u32 = 4_043;
/// Tiles a call, as direct memory's `map_chunk` (`MANGROVE_TEST_FREEZE_CHUNK`,
/// 1,024 by default).
fn chunk() -> u32 {
    std::env::var("MANGROVE_TEST_FREEZE_CHUNK")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(1_024)
}
/// Pages of the buffer the probes use, and where the new heap's tiles go.
const PROBE_A: u32 = 500_000;
const PROBE_C: u32 = 500_001;
const NEW_AT: u32 = 450_000;
const FRESH_AT: u32 = 300_000;

#[cfg(target_arch = "x86_64")]
mod mach {
    use core::arch::asm;
    use std::sync::{Mutex, OnceLock};

    const MACH: u64 = 0x0100_0000;
    const TRAP_REPLY_PORT: u64 = 26;
    const TRAP_TASK_SELF: u64 = 28;
    /// `mach_msg2_trap` (8 arguments). `mach_msg_trap` (31) is fatal on
    /// macOS 27+ for kernel-object calls (`EXC_GUARD`).
    const TRAP_MSG2: u64 = 47;
    const MACH64_SEND_KOBJECT_CALL: u64 = 0x0000_0002_0000_0000;

    pub const VM_FLAGS_FIXED: i32 = 0;
    pub const VM_FLAGS_OVERWRITE: i32 = 0x4000;

    unsafe fn trap(n: u64, a: [u64; 6]) -> u64 {
        // SAFETY: forwarded to `trap8`.
        unsafe { trap8(n, a, 0, 0) }
    }

    unsafe fn trap8(n: u64, a: [u64; 6], a7: u64, a8: u64) -> u64 {
        let ret: u64;
        // SAFETY: x86-64 XNU Mach trap ABI under Rosetta 2; 7th and 8th args
        // sit at `[rsp + 8]` and `[rsp + 16]`.
        unsafe {
            asm!(
                "sub rsp, 32",
                "mov qword ptr [rsp], 0",
                "mov qword ptr [rsp + 8], {a7}",
                "mov qword ptr [rsp + 16], {a8}",
                "syscall",
                "add rsp, 32",
                inlateout("rax") MACH | n => ret,
                in("rdi") a[0],
                in("rsi") a[1],
                in("rdx") a[2],
                in("r10") a[3],
                in("r8") a[4],
                in("r9") a[5],
                a7 = in(reg) a7,
                a8 = in(reg) a8,
                lateout("rcx") _,
                lateout("r11") _,
            );
        }
        ret
    }

    pub fn task_self() -> u32 {
        // SAFETY: argument-less Mach trap.
        unsafe { trap(TRAP_TASK_SELF, [0; 6]) as u32 }
    }

    fn reply_port() -> u32 {
        static PORT: OnceLock<u32> = OnceLock::new();
        *PORT.get_or_init(|| {
            // SAFETY: argument-less Mach trap.
            unsafe { trap(TRAP_REPLY_PORT, [0; 6]) as u32 }
        })
    }

    #[repr(C, packed(4))]
    #[derive(Default, Clone, Copy)]
    struct Header {
        bits: u32,
        size: u32,
        remote: u32,
        local: u32,
        voucher: u32,
        id: i32,
    }

    /// `mach_vm_remap` MIG request (`msgh_id = 4813`, `#pragma pack(4)`).
    #[repr(C, packed(4))]
    #[derive(Default, Clone, Copy)]
    struct RemapRequest {
        head: Header,
        descriptors: u32,
        src_task: u32,
        pad1: u32,
        disp_type: u32,
        ndr: [u8; 8],
        target_address: u64,
        size: u64,
        mask: u64,
        flags: i32,
        src_address: u64,
        copy: u32,
        inheritance: u32,
    }

    #[repr(C, packed(4))]
    #[derive(Clone, Copy)]
    struct RemapReply {
        head: Header,
        ndr: [u8; 8],
        ret: i32,
        target_address: u64,
        cur_protection: i32,
        max_protection: i32,
        trailer: [u8; 128],
    }

    #[derive(Debug)]
    pub struct Remapped {
        pub msg: u32,
        pub kr: i32,
        pub address: u64,
    }

    static REMAP_LOCK: Mutex<()> = Mutex::new(());

    /// Maps `[src, src + size)` of this task at `target`, sharing physical
    /// pages (`copy = FALSE`).
    ///
    /// # Safety
    /// Replaces whatever is mapped at `target`; both ranges must be page
    /// aligned and owned by the caller.
    #[allow(dead_code)]
    pub unsafe fn remap_shared(target: u64, src: u64, size: u64, flags: i32) -> Remapped {
        let _guard = REMAP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let task = task_self();
        let reply = reply_port();
        let mut msg = [0u8; size_of::<RemapReply>()];
        let req = RemapRequest {
            head: Header {
                // MACH_MSGH_BITS(COPY_SEND=19, MAKE_SEND_ONCE=21) | MACH_MSGH_BITS_COMPLEX
                bits: 19 | (21 << 8) | 0x8000_0000,
                size: size_of::<RemapRequest>() as u32,
                remote: task,
                local: reply,
                voucher: 0,
                id: 4813,
            },
            descriptors: 1,
            src_task: task,
            pad1: 0,
            disp_type: 19 << 16,
            ndr: [0, 0, 0, 0, 1, 0, 0, 0],
            target_address: target,
            size,
            mask: 0,
            flags,
            src_address: src,
            copy: 0,
            inheritance: 1,
        };
        // SAFETY: `req` and `msg` are plain-old-data structs of known size.
        unsafe {
            std::ptr::copy_nonoverlapping(
                (&raw const req).cast::<u8>(),
                msg.as_mut_ptr(),
                size_of::<RemapRequest>(),
            );
        }
        let pack = |lo: u32, hi: u32| (u64::from(hi) << 32) | u64::from(lo);
        let args = [
            msg.as_mut_ptr() as u64,
            3 | MACH64_SEND_KOBJECT_CALL,
            pack(req.head.bits, size_of::<RemapRequest>() as u32),
            pack(task, reply),
            pack(0, 4813),
            pack(1, reply),
        ];
        // SAFETY: `msg` holds the request and space for the reply and trailer.
        let r = unsafe { trap8(TRAP_MSG2, args, pack(msg.len() as u32, 0), 0) } as u32;
        // SAFETY: the kernel wrote at most `msg.len()` bytes into `msg`.
        let rep: RemapReply = unsafe { std::ptr::read_unaligned(msg.as_ptr().cast()) };
        Remapped {
            msg: r,
            kr: rep.ret,
            address: rep.target_address,
        }
    }
}

fn on(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1")
}

/// The heap memory at `cpu` (`len` bytes) mapped again, shared, at an
/// address of its own (`MANGROVE_TEST_FREEZE_ALIAS=1`): that address.
fn alias(cpu: usize, len: usize) -> Option<usize> {
    use windows::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    // SAFETY: a fresh allocation of ours, then replaced by the heap's pages.
    let at = unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
    if at == 0 {
        return None;
    }
    // SAFETY: both ranges page aligned, ours, `len` bytes.
    let r = unsafe {
        mach::remap_shared(
            at as u64,
            cpu as u64,
            len as u64,
            mach::VM_FLAGS_FIXED | mach::VM_FLAGS_OVERWRITE,
        )
    };
    (r.msg == 0 && r.kr == 0 && r.address == at as u64).then_some(at)
}

fn skip(why: &str) {
    assert!(
        std::env::var("MANGROVE_TEST_NO_SKIP").is_err(),
        "not skipped: {why}"
    );
    eprintln!("{why}: skipped");
}

/// A heap of `tiles` CPU-visible tiles, a buffer placed over all of it, and
/// its CPU address; every 16 KiB page written once (title memory is).
fn heap(k: &Kit, tiles: u32) -> Option<(ID3D12Heap, ID3D12Resource, usize)> {
    let len = u64::from(tiles) * TILE;
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: len,
        Properties: D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            CreationNodeMask: 1,
            VisibleNodeMask: 1,
        },
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        ..Default::default()
    };
    let mut heap: Option<ID3D12Heap> = None;
    let mut placed: Option<ID3D12Resource> = None;
    let mut cpu = std::ptr::null_mut();
    // SAFETY: plain D3D12 creation with output slots on this stack; the
    // writes stay inside the heap's memory, which no GPU work reaches yet.
    unsafe {
        k.device.CreateHeap(&desc, &mut heap).ok()?;
        let heap = heap.clone()?;
        k.device
            .CreatePlacedResource(
                &heap,
                0,
                &buffer_desc(len),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut placed,
            )
            .ok()?;
        placed.as_ref()?.Map(0, None, Some(&mut cpu)).ok()?;
        if cpu.is_null() {
            return None;
        }
    }
    // The title's writes go through its own address of the memory where
    // it has one.
    let mut at = cpu as usize;
    let aliases: u32 = std::env::var("MANGROVE_TEST_FREEZE_ALIAS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    for _ in 0..aliases {
        // `2`: a second view of the same memory too (the title maps its
        // physical memory at more than one address).
        let a = alias(cpu as usize, len as usize)?;
        if at == cpu as usize {
            at = a;
        }
    }
    for page in 0..(len >> 14) as usize {
        // SAFETY: inside the heap's memory (or its alias), which no GPU work
        // reaches yet.
        unsafe {
            (at as *mut u32)
                .add(page << 12)
                .write_volatile(page as u32 | 0x5a00_0000)
        };
    }
    Some((heap?, placed?, at))
}

fn reserved(k: &Kit, pages: u32) -> Option<ID3D12Resource> {
    let mut r: Option<ID3D12Resource> = None;
    // SAFETY: plain creation with an output slot on this stack.
    unsafe {
        k.device
            .CreateReservedResource(
                &buffer_desc(u64::from(pages) * TILE),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut r,
            )
            .ok()?;
    }
    r
}

/// A run: `count` pages of a buffer from `page` on onto `heap`'s tiles from
/// `tile` on.
#[derive(Clone, Copy)]
struct Run {
    page: u32,
    heap: usize,
    tile: u32,
    count: u32,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u32) -> u32 {
        (self.next() % u64::from(n.max(1))) as u32
    }
}

/// Asks for `runs` of `buffer` onto `heaps` as direct memory does: a call
/// per heap, at most [`chunk`] tiles a call, a region and a range a run.
/// Returns the calls.
fn map(k: &Kit, buffer: &ID3D12Resource, heaps: &[&ID3D12Heap], runs: &[Run], fresh: bool) -> u32 {
    let chunk = chunk();
    let mut calls = 0;
    for (h, heap) in heaps.iter().enumerate() {
        let mut cut: Vec<(u32, u32, u32)> = Vec::new();
        for r in runs.iter().filter(|r| r.heap == h) {
            let mut done = 0;
            while done < r.count {
                let n = (r.count - done).min(chunk);
                cut.push((r.page + done, r.tile + done, n));
                done += n;
            }
        }
        let mut call: Vec<(u32, u32, u32)> = Vec::new();
        let mut in_call = 0;
        let mut flush = |call: &mut Vec<(u32, u32, u32)>| {
            if call.is_empty() {
                return;
            }
            calls += 1;
            let starts: Vec<D3D12_TILED_RESOURCE_COORDINATE> = call
                .iter()
                .map(|&(x, _, _)| D3D12_TILED_RESOURCE_COORDINATE {
                    X: x,
                    ..Default::default()
                })
                .collect();
            let sizes: Vec<D3D12_TILE_REGION_SIZE> = call
                .iter()
                .map(|&(_, _, n)| D3D12_TILE_REGION_SIZE {
                    NumTiles: n,
                    ..Default::default()
                })
                .collect();
            let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; call.len()];
            let offsets: Vec<u32> = call.iter().map(|&(_, t, _)| t).collect();
            let counts: Vec<u32> = call.iter().map(|&(_, _, n)| n).collect();
            let n = call.len() as u32;
            // SAFETY: regions of a live reserved buffer onto a live heap's
            // tiles, arrays of `n`.
            unsafe {
                k.queue.UpdateTileMappings(
                    buffer,
                    n,
                    Some(starts.as_ptr()),
                    Some(sizes.as_ptr()),
                    *heap,
                    n,
                    Some(flags.as_ptr()),
                    Some(offsets.as_ptr()),
                    Some(counts.as_ptr()),
                    if fresh {
                        D3D12_TILE_MAPPING_FLAG_NO_HAZARD
                    } else {
                        D3D12_TILE_MAPPING_FLAG_NONE
                    },
                );
            }
            call.clear();
        };
        for r in cut {
            if in_call + r.2 > chunk {
                flush(&mut call);
                in_call = 0;
            }
            in_call += r.2;
            call.push(r);
        }
        flush(&mut call);
    }
    calls
}

/// The reserved buffers over [`PAGES`] pages: one, or windows of
/// `MANGROVE_TEST_FREEZE_WINDOW` pages each (the title's direct memory has
/// windows of 2 GiB, 32,768 pages).
struct Spans {
    buffers: Vec<ID3D12Resource>,
    window: u32,
}

impl Spans {
    fn new(k: &Kit) -> Option<Spans> {
        let window = std::env::var("MANGROVE_TEST_FREEZE_WINDOW")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(PAGES)
            .clamp(1_024, PAGES);
        let buffers = (0..PAGES.div_ceil(window))
            .map(|_| reserved(k, window))
            .collect::<Option<Vec<_>>>()?;
        Some(Spans { buffers, window })
    }

    /// `runs` over the spans' pages, as [`map`] asks for them, cut at the
    /// windows; the calls.
    fn map(&self, k: &Kit, heaps: &[&ID3D12Heap], runs: &[Run], fresh: bool) -> u32 {
        let mut per: Vec<Vec<Run>> = vec![Vec::new(); self.buffers.len()];
        for r in runs {
            let mut done = 0;
            while done < r.count {
                let page = r.page + done;
                let w = (page / self.window) as usize;
                let n = (r.count - done).min(self.window - page % self.window);
                per[w].push(Run {
                    page: page % self.window,
                    heap: r.heap,
                    tile: r.tile + done,
                    count: n,
                });
                done += n;
            }
        }
        let mut calls = 0;
        for (w, runs) in per.iter().enumerate() {
            if !runs.is_empty() {
                calls += map(k, &self.buffers[w], heaps, runs, fresh);
            }
        }
        calls
    }

    /// Reads 16 bytes of each of `pages` on the GPU and waits.
    fn read(&self, k: &Kit, out: &ID3D12Resource, pages: &[u32]) {
        k.run(|l| {
            for (i, &p) in pages.iter().enumerate() {
                let (w, at) = ((p / self.window) as usize, p % self.window);
                // SAFETY: an open list and live buffers; the pages are mapped.
                unsafe {
                    l.CopyBufferRegion(
                        out,
                        (i * 16) as u64,
                        &self.buffers[w],
                        u64::from(at) * TILE,
                        16,
                    )
                };
            }
        });
    }
}

/// The 407 runs of the title's batch over pages from `at` on: lengths that
/// sum to [`REMAP_TILES`] with one of [`LONGEST`], each onto the next old
/// heap from a tile that is not where it was.
fn remap_runs(rng: &mut Rng, at: u32) -> Vec<Run> {
    let mut lens = vec![LONGEST];
    let rest = REMAP_TILES - LONGEST;
    let mut left = rest;
    for i in 1..REMAP_RUNS {
        let runs_left = REMAP_RUNS - i;
        let n = if runs_left == 1 {
            left
        } else {
            (1 + rng.below(2 * left / runs_left)).min(left - (runs_left - 1))
        };
        lens.push(n.min(old_tiles() / 2));
        left -= n.min(old_tiles() / 2);
    }
    let mut page = at;
    let mut out = Vec::new();
    for (i, &count) in lens.iter().enumerate() {
        if count == 0 {
            continue;
        }
        let heap = (i + 1) % OLD_HEAPS;
        let tile = rng.below(old_tiles() - count);
        out.push(Run {
            page,
            heap,
            tile,
            count,
        });
        page += count;
    }
    out
}

#[test]
#[ignore = "4.7 GiB of heaps and 15 s or more: run alone, with --ignored, one case a process"]
fn mappings_hold_nothing_up_after_a_big_load_and_an_idle_queue() {
    // SAFETY: set before anything of d3d12 reads it, in this file's own
    // process.
    unsafe { std::env::set_var("MANGROVE_D3D12_TILES", "1") };
    let case = std::env::var("MANGROVE_TEST_FREEZE").unwrap_or_else(|_| "both".into());
    let fresh = std::env::var("MANGROVE_TEST_FREEZE_FRESH").is_ok_and(|v| v == "1");
    let new_first = std::env::var("MANGROVE_TEST_FREEZE_NEW_FIRST").is_ok_and(|v| v == "1");
    let secs: u64 = std::env::var("MANGROVE_TEST_FREEZE_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let max_ms: Option<f64> = std::env::var("MANGROVE_TEST_FREEZE_MAX_MS")
        .ok()
        .and_then(|v| v.parse().ok());
    let Some(k) = Kit::new() else { return };
    let began = Instant::now();
    let at = || began.elapsed().as_secs_f64();

    // The load: four old heaps, the buffer, 60,000 fresh pages onto them,
    // read on the GPU.
    let mut old = Vec::new();
    for _ in 0..OLD_HEAPS {
        let Some(h) = heap(&k, old_tiles()) else {
            skip("no CPU-visible tile heap (CreateHeap with MANGROVE_D3D12_TILES=1)");
            return;
        };
        old.push(h);
    }
    let (Some(spans), Some(other)) = (Spans::new(&k), reserved(&k, 16)) else {
        skip("no reserved buffer (mangrovemsc without tiles?)");
        return;
    };
    let Some(small) = heap(&k, 4) else { return };
    let out = k.buffer(D3D12_HEAP_TYPE_READBACK, 64 * 16);
    let old_heaps: Vec<&ID3D12Heap> = old.iter().map(|h| &h.0).collect();
    let loaded = loaded();
    let heap_tiles = old_tiles();
    let load: Vec<Run> = (0..loaded.div_ceil(heap_tiles))
        .map(|i| Run {
            page: i * heap_tiles,
            heap: i as usize % OLD_HEAPS,
            tile: 0,
            count: (loaded - i * heap_tiles).min(heap_tiles),
        })
        .collect();
    let t = Instant::now();
    let calls = spans.map(&k, &old_heaps, &load, true);
    eprintln!(
        "freeze: the load mapped {loaded} fresh tiles in {calls} calls in {:.1} ms (at {:.2} s)",
        t.elapsed().as_secs_f64() * 1e3,
        at()
    );
    let some: Vec<u32> = (0..64).map(|i| i * (loaded / 64)).collect();
    // Allocations in the residency set beside (`MANGROVE_TEST_FREEZE_ALLOCS`,
    // none by default; the title's has thousands), made resident by a
    // submission.
    let allocs: usize = std::env::var("MANGROVE_TEST_FREEZE_ALLOCS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let kept: Vec<ID3D12Resource> = (0..allocs)
        .map(|_| k.buffer(D3D12_HEAP_TYPE_DEFAULT, TILE))
        .collect();
    let t = Instant::now();
    // `MANGROVE_TEST_FREEZE_READS=0`: no GPU work reads the buffer.
    let reads = std::env::var("MANGROVE_TEST_FREEZE_READS").map_or(true, |v| v != "0");
    if reads {
        spans.read(&k, &out, &some);
    }
    eprintln!(
        "freeze: the load's read took {:.1} ms",
        t.elapsed().as_secs_f64() * 1e3
    );
    // `MANGROVE_TEST_FREEZE_KEEP_MS`: a thread executes a list on the queue
    // that often, so that the GPU is never idle for long (with
    // `MANGROVE_TEST_FREEZE_KEEP_READ=1` it reads a page of the first span),
    // until the test ends.
    let keep_stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let keeper = std::env::var("MANGROVE_TEST_FREEZE_KEEP_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&ms| ms > 0)
        .map(|ms| {
            // What it reads (`MANGROVE_TEST_FREEZE_KEEP_FROM`): `span` (a page of
            // the first span, the default), `other` (the small reserved buffer's
            // page, onto a heap of its own) or `committed` (a buffer of its own,
            // no tiles).
            let from = match std::env::var("MANGROVE_TEST_FREEZE_KEEP_FROM").as_deref() {
                Ok("other") => other.clone(),
                Ok("committed") => k.buffer(D3D12_HEAP_TYPE_DEFAULT, TILE),
                _ => spans.buffers[0].clone(),
            };
            let (device, queue, span) = (k.device.clone(), k.queue.clone(), from);
            let keep_read = on("MANGROVE_TEST_FREEZE_KEEP_READ");
            let stop = keep_stop.clone();
            let out = k.buffer(D3D12_HEAP_TYPE_READBACK, 256);
            std::thread::spawn(move || {
                use windows::core::Interface;
                // SAFETY: plain D3D12 calls on objects this thread holds.
                unsafe {
                    let fence: ID3D12Fence = device
                        .CreateFence(0, D3D12_FENCE_FLAG_NONE)
                        .expect("a fence");
                    let allocator: ID3D12CommandAllocator = device
                        .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                        .expect("an allocator");
                    let list: ID3D12GraphicsCommandList = device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                        .expect("a list");
                    list.Close().expect("closed");
                    let (mut n, mut longest) = (0u64, 0f64);
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        let t = Instant::now();
                        allocator.Reset().expect("reset");
                        list.Reset(&allocator, None).expect("reset");
                        if keep_read {
                            list.CopyBufferRegion(&out, 0, &span, 0, 16);
                        }
                        list.Close().expect("closed");
                        queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
                        n += 1;
                        queue.Signal(&fence, n).expect("signalled");
                        while fence.GetCompletedValue() < n && t.elapsed() < Duration::from_secs(30)
                        {
                            std::thread::sleep(Duration::from_millis(1));
                        }
                        longest = longest.max(t.elapsed().as_secs_f64() * 1e3);
                        std::thread::sleep(Duration::from_millis(ms));
                    }
                    eprintln!("freeze: the keeper executed {n} lists, the longest {longest:.1} ms");
                }
            })
        });
    // Probe pages mapped once before the batch.
    // With windows the same buffer's probe is a page of the first (loaded)
    // window, else one past what is loaded.
    let probe_page = if spans.window < PAGES { 5 } else { PROBE_A };
    spans.map(
        &k,
        &old_heaps[..1],
        &[Run {
            page: probe_page,
            heap: 0,
            tile: 0,
            count: 1,
        }],
        true,
    );
    map(
        &k,
        &other,
        &[&small.0],
        &[Run {
            page: 0,
            heap: 0,
            tile: 0,
            count: 1,
        }],
        true,
    );
    std::thread::sleep(Duration::from_millis(1500));

    // Probes: (kind, the longest, how many of 100 ms or more, all ms).
    let mut probes: Vec<(&str, f64, u32, f64)> = vec![
        ("A same buffer, old heap", 0.0, 0, 0.0),
        ("B other buffer, own heap", 0.0, 0, 0.0),
        ("C same buffer, new heap", 0.0, 0, 0.0),
    ];
    let new: Option<(ID3D12Heap, ID3D12Resource, usize)>;
    let probe = |probes: &mut Vec<(&str, f64, u32, f64)>,
                 kind: usize,
                 f: &dyn Fn(u32),
                 i: u32,
                 label: &str| {
        let t = Instant::now();
        f(i);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let p = &mut probes[kind];
        p.1 = p.1.max(ms);
        p.3 += ms;
        if ms >= 100.0 {
            p.2 += 1;
            eprintln!(
                "freeze: probe {} ({label}) took {ms:.1} ms, ended at {:.2} s",
                p.0,
                at()
            );
        }
    };
    let probe_a = |i: u32| {
        spans.map(
            &k,
            &old_heaps[..1],
            &[Run {
                page: probe_page,
                heap: 0,
                tile: 1 + i % 2,
                count: 1,
            }],
            false,
        );
    };
    let probe_b = |i: u32| {
        map(
            &k,
            &other,
            &[&small.0],
            &[Run {
                page: 0,
                heap: 0,
                tile: 1 + i % 2,
                count: 1,
            }],
            false,
        );
    };
    // `MANGROVE_TEST_FREEZE_BEFORE_SECS` (1) of probes before the batch.
    let before_secs: u64 = std::env::var("MANGROVE_TEST_FREEZE_BEFORE_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let before_until = Instant::now() + Duration::from_secs(before_secs);
    let mut i = 0;
    while Instant::now() < before_until {
        i += 1;
        probe(&mut probes, 0, &probe_a, i, "before");
        probe(&mut probes, 1, &probe_b, i, "before");
        std::thread::sleep(Duration::from_millis(50));
    }
    let before = (probes[0].1, probes[1].1);
    for p in probes.iter_mut() {
        *p = (p.0, 0.0, 0, 0.0);
    }

    // The title's CPU beside it: writes through the old heaps' memory
    // (`MANGROVE_TEST_FREEZE_WRITER=1`, the first half of the heaps) and
    // write guards set and lifted (`MANGROVE_TEST_FREEZE_GUARD=1`, the other
    // half), until the probes end.
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let mut threads = Vec::new();
    let half = OLD_HEAPS / 2;
    let len = (u64::from(heap_tiles) * TILE) as usize;
    if on("MANGROVE_TEST_FREEZE_WRITER") {
        let at: Vec<usize> = old[..half].iter().map(|h| h.2).collect();
        let stop = stop.clone();
        threads.push(std::thread::spawn(move || {
            let mut rng = Rng(0x1234_5678_9abc_def1);
            let mut n = 0u64;
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                let h = rng.below(at.len() as u32) as usize;
                let page = rng.below((len >> 14) as u32) as usize;
                // SAFETY: inside a heap's memory (or its alias), written by
                // nothing else; the GPU only reads it.
                unsafe { (at[h] as *mut u32).add(page << 12).write_volatile(n as u32) };
                n += 1;
                if n.is_multiple_of(64) {
                    std::thread::sleep(Duration::from_micros(50));
                }
            }
            eprintln!("freeze: the writer wrote {n} pages");
        }));
    }
    if on("MANGROVE_TEST_FREEZE_GUARD") {
        let at: Vec<usize> = old[half..].iter().map(|h| h.2).collect();
        let stop = stop.clone();
        threads.push(std::thread::spawn(move || {
            use windows::Win32::System::Memory::{
                PAGE_PROTECTION_FLAGS, PAGE_READONLY, PAGE_READWRITE, VirtualProtect,
            };
            let mut rng = Rng(0x0fed_cba9_8765_4321);
            let (mut n, mut longest) = (0u64, 0f64);
            while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                let h = rng.below(at.len() as u32) as usize;
                let tile = rng.below(heap_tiles) as usize;
                let p = (at[h] + tile * TILE as usize) as *const std::ffi::c_void;
                let mut was = PAGE_PROTECTION_FLAGS(0);
                let t = Instant::now();
                // SAFETY: a tile of a heap's memory (or its alias) nothing
                // on the CPU touches meanwhile.
                unsafe {
                    let _ = VirtualProtect(p, TILE as usize, PAGE_READONLY, &mut was);
                    let _ = VirtualProtect(p, TILE as usize, PAGE_READWRITE, &mut was);
                }
                longest = longest.max(t.elapsed().as_secs_f64() * 1e3);
                n += 1;
                std::thread::sleep(Duration::from_micros(200));
            }
            eprintln!("freeze: the guards set and lifted {n} tiles, the longest {longest:.1} ms");
        }));
    }

    // The batch.
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let remap = matches!(case.as_str(), "remap" | "both");
    let first = matches!(case.as_str(), "first" | "both");
    new = if first || case == "remap" {
        // Made in every case but `none` (the title made it before the batch),
        // mapped only where `first`.
        heap(&k, NEW_TILES)
    } else {
        None
    };
    std::thread::sleep(Duration::from_millis(500));
    let runs = if remap {
        remap_runs(&mut rng, if fresh { FRESH_AT } else { 0 })
    } else {
        Vec::new()
    };
    let t = Instant::now();
    let mut calls = 0;
    let mut tiles = 0;
    let do_new = |calls: &mut u32, tiles: &mut u32| {
        if let (true, Some(n)) = (first, &new) {
            *calls += spans.map(
                &k,
                &[&n.0],
                &[Run {
                    page: NEW_AT,
                    heap: 0,
                    tile: 0,
                    count: NEW_MAPPED,
                }],
                true,
            );
            *tiles += NEW_MAPPED;
        }
    };
    if new_first {
        do_new(&mut calls, &mut tiles);
    }
    if remap {
        calls += spans.map(&k, &old_heaps, &runs, fresh);
        tiles += runs.iter().map(|r| r.count).sum::<u32>();
    }
    if !new_first {
        do_new(&mut calls, &mut tiles);
    }
    let batch_ms = t.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "freeze: case {case}{}{}: the batch mapped {tiles} tiles in {} runs and {calls} calls in {batch_ms:.1} ms (at {:.2} s)",
        if fresh { " (fresh)" } else { "" },
        if new_first { " (new heap first)" } else { "" },
        runs.len() + usize::from(first),
        at()
    );
    // The submission behind it reads through the new mappings.
    let mut pages: Vec<u32> = runs.iter().take(48).map(|r| r.page).collect();
    if first {
        pages.extend((0..16).map(|i| NEW_AT + i * (NEW_MAPPED / 16)));
    }
    if pages.is_empty() {
        pages.push(0);
    }
    let t = Instant::now();
    if reads {
        spans.read(&k, &out, &pages);
    }
    let read_ms = t.elapsed().as_secs_f64() * 1e3;
    eprintln!("freeze: the read behind the batch took {read_ms:.1} ms");

    let probe_c = |i: u32| {
        if let Some(n) = &new {
            spans.map(
                &k,
                &[&n.0],
                &[Run {
                    page: PROBE_C,
                    heap: 0,
                    tile: NEW_MAPPED + i % 2,
                    count: 1,
                }],
                false,
            );
        }
    };
    let mut more: Vec<ID3D12Resource> = Vec::new();
    let until = Instant::now() + Duration::from_secs(secs);
    let mut i = 0;
    while Instant::now() < until {
        probe(&mut probes, 0, &probe_a, i, "after");
        probe(&mut probes, 1, &probe_b, i, "after");
        if allocs > 0 {
            // One allocation more, committed into the set by the next
            // mapping's flush.
            more.push(k.buffer(D3D12_HEAP_TYPE_DEFAULT, TILE));
        }
        if first {
            probe(&mut probes, 2, &probe_c, i, "after");
        }
        i += 1;
        std::thread::sleep(Duration::from_millis(50));
    }
    stop.store(true, std::sync::atomic::Ordering::Relaxed);
    for t in threads {
        let _ = t.join();
    }
    let worst = probes.iter().map(|p| p.1).fold(0f64, f64::max).max(read_ms);
    eprintln!(
        "freeze summary: case {case}{}{}: batch {tiles} tiles, {calls} calls, {batch_ms:.1} ms; read behind it {read_ms:.1} ms; before the batch the longest probes A {:.1}, B {:.1} ms; after it ({i} rounds over {secs} s): {}",
        if fresh { " fresh" } else { "" },
        if new_first { " new-first" } else { "" },
        before.0,
        before.1,
        probes
            .iter()
            .filter(|p| p.3 > 0.0)
            .map(|p| format!(
                "{} the longest {:.1} ms, {} of 100 ms or more, {:.0} ms in all",
                p.0, p.1, p.2, p.3
            ))
            .collect::<Vec<_>>()
            .join("; ")
    );
    // Let what our D3D12 tells on stderr come out before the end.
    std::thread::sleep(Duration::from_millis(300));
    drop(new);
    keep_stop.store(true, std::sync::atomic::Ordering::Relaxed);
    if let Some(t) = keeper {
        let _ = t.join();
    }
    drop((kept, more));
    if let Some(max) = max_ms {
        assert!(
            worst < max,
            "a probe or the read behind the batch took {worst:.1} ms (at most {max} ms)"
        );
    }
}
