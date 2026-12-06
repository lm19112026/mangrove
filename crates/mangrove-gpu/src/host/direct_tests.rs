//! Direct title memory (`MANGROVE_DIRECT_MEMORY=1`, `crate::direct`): title
//! memory in GPU heaps that the title's own addresses show, mirrored in
//! title order by one arena of reserved buffers whose tiles follow every
//! mapping. Runs on any host with reserved buffers under Rosetta (D3DMetal,
//! or our D3D12 with `MANGROVE_D3D12_TILES=1`); skipped elsewhere.
//!
//! Each test checks one exactness rule:
//! - CPU and GPU see each other's writes through the title address and the
//!   arena, with no refresh and no copy-back. A shader writes, and the CPU
//!   reads after the fence (the boat case).
//! - A remap is seen by the next submission, not by one in the air.
//! - A hole reads zero, whether it was never mapped or was unmapped.
//! - Pages shown at two addresses keep their copies (#1013's spike, B4),
//!   or stay on the arena with `MANGROVE_DIRECT_ALIASES=1`.
//! - A decommit keeps direct memory's pages, zeroed; a release lets its
//!   heaps go once the work before is done.
//! - A title copy into direct memory runs on the GPU in its list's order,
//!   and reads what the submission before it wrote.
//!
//! `tools/macos/test-wine.sh -p mangrove-gpu --lib -- --test-threads=1 host::direct_tests`

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, s};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

use crate::alias::PhysicalHeap;
use crate::backend::{HostCommands, HostGpu, HostMemory};
use crate::watch::PAGE;

/// Words a pass reads and writes, and their bytes.
const WORDS: usize = 64;
const BYTES: usize = 4 * WORDS;

/// `dst[i] = src[i] + 1` over root views.
const PLUS_ONE: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    dst.Store(id.x * 4, src.Load(id.x * 4) + 1);
}
"#;

/// One direct-memory test at a time; the known-writes tests take it too,
/// while the arena of direct memory is up or not.
pub(crate) static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Direct title memory on for this thread, submissions synchronous, one
/// test at a time; `None` where the host cannot do it.
struct On {
    _mode: super::flight::ModeGuard,
    _serial: std::sync::MutexGuard<'static, ()>,
}

impl On {
    fn new() -> Option<On> {
        Self::with(|| super::flight::ModeGuard::new(false, false))
    }

    /// [`On::new`] with the host's submissions in `mode`.
    fn with(mode: impl FnOnce() -> super::flight::ModeGuard) -> Option<On> {
        let serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        crate::host::host()?;
        crate::direct::TEST_DIRECT.with(|c| c.set(Some(true)));
        if !crate::direct::enabled() {
            crate::direct::TEST_DIRECT.with(|c| c.set(None));
            eprintln!(
                "no direct title memory on this host (Rosetta and reserved buffers): skipped"
            );
            return None;
        }
        let mode = mode();
        Some(On {
            _mode: mode,
            _serial: serial,
        })
    }
}

impl Drop for On {
    fn drop(&mut self) {
        crate::direct::TEST_DIRECT.with(|c| c.set(None));
        crate::direct::TEST_LAZY.with(|c| c.set(None));
        crate::direct::TEST_LOWEST.with(|c| c.set(None));
        crate::direct::TEST_ALIASES.with(|c| c.set(None));
        crate::direct::TEST_WHOLE_COMMITS.with(|c| c.set(None));
        crate::direct::reset_for_tests();
        crate::direct::TEST_WINDOWS.with(|c| c.set(None));
    }
}

/// Title memory of `pages` pages that `XMemVirtualAlloc` committed, in GPU
/// heaps ([`crate::direct::back`]).
struct Backed {
    at: usize,
}

impl Backed {
    fn new(pages: usize) -> Backed {
        // SAFETY: a fresh read-write allocation of ours.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(at, 0, "memory");
        assert!(crate::direct::back(at, pages * PAGE), "backed by GPU heaps");
        Backed { at }
    }

    /// `pages` pages committed across a window line (`MANGROVE_DIRECT_WINDOWS=1`,
    /// a line every 2 GiB), half of them below it; `None` where no such
    /// room is free.
    fn across_line(pages: usize) -> Option<Backed> {
        let window = crate::direct::window_bytes_for_tests();
        for k in 16..64 {
            let want = k * window - pages / 2 * PAGE;
            // SAFETY: a fresh read-write allocation of ours, where the host
            // has room for it.
            let at = unsafe {
                VirtualAlloc(
                    want as *const _,
                    pages * PAGE,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            } as usize;
            if at == 0 {
                continue;
            }
            if at != want {
                // SAFETY: ours.
                unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
                continue;
            }
            assert!(crate::direct::back(at, pages * PAGE), "backed by GPU heaps");
            return Some(Backed { at });
        }
        None
    }

    fn page(&self, k: usize) -> usize {
        self.at + k * PAGE
    }
}

impl Drop for Backed {
    fn drop(&mut self) {
        crate::direct::released(self.at, 0);
        // SAFETY: ours.
        unsafe { VirtualFree(self.at as *mut _, 0, MEM_RELEASE) };
    }
}

/// Title memory of `pages` pages mirrored as a reservation for physical
/// pages, which the test maps onto tiles of its own heap as the runtime
/// maps physical pages (`PhysicalHeap::alias_view`, then
/// `physical_retiled`). The memory is committed here, so that the CPU can
/// read the holes too.
struct Physical {
    at: usize,
    pages: usize,
    heap: PhysicalHeap,
}

impl Physical {
    fn new(pages: usize, tiles: usize) -> Physical {
        let host = crate::host::host().unwrap();
        // SAFETY: a fresh read-write allocation of ours.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(at, 0, "memory");
        assert!(crate::direct::span(at, pages * PAGE), "mirrored");
        let heap = PhysicalHeap::new(&host.device, tiles * PAGE).expect("a CPU-visible heap");
        Physical { at, pages, heap }
    }

    fn page(&self, k: usize) -> usize {
        self.at + k * PAGE
    }

    /// Page `k` shows tile `tile` of the heap, or nothing.
    fn show(&self, k: usize, tile: Option<usize>) {
        match tile {
            Some(t) => {
                // SAFETY: our page and the heap's tile.
                let remapped = unsafe { self.heap.alias_view(self.page(k), t * PAGE, PAGE) };
                assert!(remapped, "remap page {k}");
                crate::tiled::physical_retiled(self.page(k), PAGE, &[self.heap.tile(t * PAGE)]);
            }
            None => crate::tiled::physical_retiled(self.page(k), PAGE, &[None]),
        }
    }

    /// Writes `v` at word 0 of the heap's tile `t` through the heap's own
    /// CPU view.
    fn put(&self, t: usize, v: u32) {
        // SAFETY: inside the heap's CPU view.
        unsafe { ((self.heap.cpu_address() + t * PAGE) as *mut u32).write_volatile(v) };
    }
}

impl Drop for Physical {
    fn drop(&mut self) {
        crate::direct::released(self.at, self.pages * PAGE);
        // SAFETY: ours.
        unsafe { VirtualFree(self.at as *mut _, 0, MEM_RELEASE) };
    }
}

fn write(at: usize, words: impl Fn(usize) -> u32) {
    for k in 0..WORDS {
        // SAFETY: inside the test's committed memory.
        unsafe { ((at + 4 * k) as *mut u32).write_volatile(words(k)) };
    }
}

fn read(at: usize) -> Vec<u32> {
    // SAFETY: inside the test's committed memory; the GPU is done with it.
    (0..WORDS)
        .map(|k| unsafe { ((at + 4 * k) as *const u32).read_volatile() })
        .collect()
}

fn plus(base: u32) -> Vec<u32> {
    (0..WORDS as u32).map(|k| base + k).collect()
}

/// The arena's view of title address `at`: it must be direct.
fn arena(at: usize) -> std::sync::Arc<crate::shadow::Shadow> {
    let s = crate::shadow::find(at as u64, BYTES as u64).expect("a host buffer");
    assert!(s.is_aliased(), "{at:#x} read in place over the arena");
    s
}

/// The first word at title address `at` as the GPU reads it through the
/// arena, in a submission of its own.
fn gpu_word(at: usize) -> u32 {
    let host = crate::host::host().unwrap();
    let (out, out_ptr) = host.readback_buffer(256).expect("readback");
    let s = arena(at);
    let list = host.new_list().unwrap();
    list.copy_buffer(&out, 0, &s.buffer, s.offset(at as u64), 4);
    list.keep(&out);
    HostCommands::close(&list);
    host.execute(&[&list]);
    // SAFETY: the copy has run.
    unsafe { out_ptr.cast::<u32>().read_volatile() }
}

/// The first word at title address `at` as the GPU reads it through the
/// host copy `s`, in a submission of its own.
fn gpu_word_of(s: &crate::shadow::Shadow, at: usize) -> u32 {
    let host = crate::host::host().unwrap();
    let (out, out_ptr) = host.readback_buffer(256).expect("readback");
    let list = host.new_list().unwrap();
    list.copy_buffer(&out, 0, &s.buffer, s.offset(at as u64), 4);
    list.keep(&out);
    HostCommands::close(&list);
    host.execute(&[&list]);
    // SAFETY: the copy has run.
    unsafe { out_ptr.cast::<u32>().read_volatile() }
}

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl Pass {
    fn new() -> Pass {
        use crate::compute::Param;
        let (root, pso) = crate::compute::pipeline(
            PLUS_ONE,
            s!("direct"),
            0,
            &[
                Param::Srv {
                    register: 0,
                    space: 0,
                },
                Param::Uav { register: 0 },
            ],
        )
        .expect("the pass compiles");
        Pass { root, pso }
    }

    /// `dst = src + 1` over `WORDS` words of direct title memory, as a
    /// dispatch is recorded (`draw.rs`'s bind flushes the copies' writes
    /// first).
    fn run(&self, list: &super::HostList, src: usize, dst: usize) {
        list.flush_direct_backs();
        let gpu = |at: usize| arena(at).gpu(at as u64);
        // SAFETY: an open list; live objects of ours.
        unsafe {
            list.list.SetComputeRootSignature(&self.root);
            list.list.SetPipelineState(&self.pso);
            list.list.SetComputeRootShaderResourceView(0, gpu(src));
            list.list.SetComputeRootUnorderedAccessView(1, gpu(dst));
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[super::uav_barrier()]);
        }
    }
}

/// What the title writes the GPU reads at once through the arena, and what
/// a shader writes the title reads at its own address once the submission
/// is done (the boat case), with nothing refreshed or copied back.
#[test]
fn the_title_and_the_gpu_see_each_others_writes_in_direct_memory() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let m = Backed::new(4);
    // A fresh commit reads zero, through both.
    assert_eq!(read(m.page(1)), vec![0; WORDS], "a fresh commit is zero");
    assert_eq!(gpu_word(m.page(1)), 0);
    write(m.page(0), |k| 0x2000 + k as u32);
    assert_eq!(
        gpu_word(m.page(0) + 8),
        0x2002,
        "the title's write as the GPU reads it"
    );
    let pass = Pass::new();
    let list = host.new_list().unwrap();
    pass.run(&list, m.page(0), m.page(3) + 0x40);
    list.close();
    let flags = list.batch_flags();
    assert!(
        !flags.has_title_copy && !flags.has_cpu_read,
        "nothing on the CPU at submission"
    );
    host.execute(&[&list]);
    assert_eq!(
        read(m.page(3) + 0x40),
        plus(0x2001),
        "the shader's write as the title reads it"
    );
    // One arena: the whole allocation is one host buffer over it.
    let (a, b) = (arena(m.page(0)), arena(m.page(3)));
    assert_eq!(a.buffer, b.buffer);
    assert_eq!(
        b.offset(m.page(3) as u64) - a.offset(m.page(0) as u64),
        (3 * PAGE) as u64
    );
}

/// A submission the queue holds back when the title maps another page
/// reads the page as it was; the next one reads the new page. The batch
/// goes to the queue behind the held submission, as at its launch.
#[test]
fn a_remap_is_seen_by_the_next_submission_and_not_by_one_in_the_air() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let m = Physical::new(2, 2);
    m.put(0, 0xA);
    m.put(1, 0xB);
    m.show(0, Some(0));
    assert_eq!(gpu_word(m.page(0)), 0xA, "tile 0");
    let queue = host.queue();
    // SAFETY: plain D3D12 creation on our device.
    let gate: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    // SAFETY: as above.
    let done: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let reader = |out: &ID3D12Resource| {
        let s = arena(m.page(0));
        let list = host.new_list().unwrap();
        list.copy_buffer(out, 0, &s.buffer, s.offset(m.page(0) as u64), 4);
        list.close();
        list
    };
    let (first, first_ptr) = host.readback_buffer(256).unwrap();
    let (second, second_ptr) = host.readback_buffer(256).unwrap();
    let k = reader(&first);
    // SAFETY: closed lists and fences of ours, on the host queue.
    unsafe {
        queue.Wait(&gate, 1).unwrap();
        queue.ExecuteCommandLists(&[Some(k.list.cast().unwrap())]);
    }
    // The title maps tile 1 there while `k` waits.
    m.show(0, Some(1));
    assert_eq!(
        read(m.page(0))[0],
        0xB,
        "the title reads the new page at once"
    );
    let next = reader(&second);
    // SAFETY: as above.
    unsafe {
        crate::direct::launching(&queue, crate::host::submissions_begun() + 1);
        queue.ExecuteCommandLists(&[Some(next.list.cast().unwrap())]);
        queue.Signal(&done, 1).unwrap();
        gate.Signal(1).unwrap();
        let began = std::time::Instant::now();
        while done.GetCompletedValue() < 1 && began.elapsed().as_secs() < 10 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(done.GetCompletedValue(), 1, "the queue ran both");
        assert_eq!(
            first_ptr.cast::<u32>().read_volatile(),
            0xA,
            "the submission in the air read the page it was given"
        );
        assert_eq!(
            second_ptr.cast::<u32>().read_volatile(),
            0xB,
            "the next one reads the new page"
        );
    }
    drop((k, next));
}

/// A page that was never mapped reads zero; one unmapped after it showed a
/// tile reads zero (a tile of zeros mapped over it); the pages around
/// stay as they were.
#[test]
fn holes_in_direct_memory_read_zero() {
    let Some(_on) = On::new() else { return };
    // Unmaps map zeros (not left mapped, MANGROVE_DIRECT_LAZY_UNMAP).
    crate::direct::TEST_LAZY.with(|c| c.set(Some(false)));
    let m = Physical::new(4, 4);
    for t in 0..4 {
        m.put(t, 0x100 + t as u32);
    }
    m.show(0, Some(0));
    m.show(1, Some(1));
    m.show(3, Some(2));
    assert_eq!(gpu_word(m.page(2)), 0, "never mapped");
    assert_eq!(
        [
            gpu_word(m.page(0)),
            gpu_word(m.page(1)),
            gpu_word(m.page(3))
        ],
        [0x100, 0x101, 0x102]
    );
    m.show(1, None);
    assert_eq!(gpu_word(m.page(1)), 0, "unmapped: zeros");
    assert_eq!([gpu_word(m.page(0)), gpu_word(m.page(3))], [0x100, 0x102]);
    // Mapped again, it reads its new tile.
    m.show(1, Some(3));
    assert_eq!(gpu_word(m.page(1)), 0x103);
}

/// A title copy into direct memory runs on the GPU in its list's order,
/// with no switch: after the shader before it that wrote its source, and
/// before the shader after it that reads what it wrote. A snapshot of its
/// bytes later in the list holds what it wrote (copied on the GPU; on
/// D3DMetal, whose GPU writes no upload memory, into scratch it writes).
#[test]
fn title_copies_into_direct_memory_run_on_the_gpu_in_order() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let pass = Pass::new();
    let m = Backed::new(4);
    let (src, a, b, o) = (m.page(0), m.page(1) + 0x100, m.page(2) + 0x40, m.page(3));
    write(src, |k| 0x1000 + k as u32);
    write(b, |_| 0xdead_0000);
    let list = host.new_list().unwrap();
    pass.run(&list, src, a);
    assert!(
        list.gpu_title_copy(b, a, BYTES, false),
        "into direct memory: on the GPU"
    );
    let (snap, at) = list.snapshot(b as u64, BYTES as u64).expect("a snapshot");
    pass.run(&list, b, o);
    let (out, out_ptr) = host.readback_buffer(BYTES as u64).unwrap();
    // SAFETY: an open list; live buffers.
    unsafe {
        list.list.ResourceBarrier(&[super::uav_barrier()]);
        list.list.CopyBufferRegion(&out, 0, &snap, at, BYTES as u64);
    }
    list.keep(&out);
    list.close();
    let flags = list.batch_flags();
    assert!(
        !flags.has_title_copy && !flags.has_cpu_read,
        "no copy at submission"
    );
    host.execute(&[&list]);
    assert_eq!(read(a), plus(0x1001), "the shader before it");
    assert_eq!(read(b), plus(0x1001), "the copy after it");
    assert_eq!(
        read(o),
        plus(0x1002),
        "the shader after it read what it wrote"
    );
    // SAFETY: the copy has run.
    let snapped: Vec<u32> = (0..WORDS)
        .map(|k| unsafe { out_ptr.cast::<u32>().add(k).read_volatile() })
        .collect();
    assert_eq!(snapped, plus(0x1001), "the snapshot holds the copy's bytes");
}

/// Title copies across submissions: one submission's shader writes, the
/// next one's copy reads it, and the title reads the copy's bytes after
/// the fence.
#[test]
fn title_copies_across_submissions_read_what_the_one_before_wrote() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let pass = Pass::new();
    let m = Backed::new(2);
    write(m.page(0), |k| 0x3000 + k as u32);
    let first = host.new_list().unwrap();
    pass.run(&first, m.page(0), m.page(0) + 0x1000);
    first.close();
    host.execute(&[&first]);
    let second = host.new_list().unwrap();
    assert!(second.gpu_title_copy(m.page(1), m.page(0) + 0x1000, BYTES, false));
    second.close();
    host.execute(&[&second]);
    assert_eq!(read(m.page(1)), plus(0x3001));
}

/// A page whose tile another page shows too is not read through the arena
/// (spike B4: what the GPU writes through one the other reads stale): a
/// lookup over it gets a copy, one beside it the arena. Once it is shown
/// once again, the arena.
#[test]
fn pages_shown_at_two_addresses_keep_their_copies() {
    let Some(_on) = On::new() else { return };
    crate::direct::TEST_ALIASES.with(|c| c.set(Some(false)));
    let m = Physical::new(4, 2);
    m.show(0, Some(0));
    m.show(1, Some(1));
    m.show(3, Some(1));
    let over =
        |k: usize| crate::shadow::find(m.page(k) as u64, BYTES as u64).map(|s| s.is_aliased());
    assert_eq!(over(0), Some(true), "its own tile: the arena");
    assert_ne!(over(1), Some(true), "shown at page 3 too: not the arena");
    assert_ne!(over(3), Some(true));
    m.show(3, None);
    assert_eq!(over(1), Some(true), "shown once again: the arena");
}

/// A batch longer than the tiles one mapping call may map
/// (`MANGROVE_DIRECT_MAP_CHUNK`, 3 here) is cut into calls and its runs into
/// regions: every page still shows its own tile, and after an unmap, zeros.
#[test]
fn a_long_mapping_batch_is_cut_into_calls_and_maps_the_same() {
    let Some(_on) = On::new() else { return };
    crate::direct::TEST_LAZY.with(|c| c.set(Some(false)));
    crate::direct::TEST_MAP_CHUNK.with(|c| c.set(Some(3)));
    let m = Physical::new(8, 8);
    for k in 0..8 {
        m.put(k, 0x900 + k as u32);
        m.show(k, Some(k));
    }
    let words: Vec<u32> = (0..8).map(|k| gpu_word(m.page(k))).collect();
    assert_eq!(
        words,
        (0..8).map(|k| 0x900 + k as u32).collect::<Vec<_>>(),
        "each page its tile, through calls of three"
    );
    for k in 0..8 {
        m.show(k, None);
    }
    let words: Vec<u32> = (0..8).map(|k| gpu_word(m.page(k))).collect();
    assert_eq!(words, vec![0; 8], "zeros, through calls of three");
    crate::direct::TEST_MAP_CHUNK.with(|c| c.set(None));
}

/// A released allocation is no longer read through the arena, and its heaps
/// are let go once the work before the batch that unmapped them is done.
#[test]
fn released_direct_memory_is_let_go() {
    let Some(_on) = On::new() else { return };
    let m = Backed::new(2);
    let at = m.at;
    write(at, |k| k as u32);
    assert_eq!(gpu_word(at + 4), 1);
    drop(m);
    assert!(
        crate::shadow::find(at as u64, BYTES as u64).is_none_or(|s| !s.is_aliased()),
        "no arena view after the release"
    );
    assert!(!crate::direct::covers(at, BYTES));
    // The batch that maps zeros over its pages goes with the next
    // submission; its heaps once that one is done.
    let host = crate::host::host().unwrap();
    for _ in 0..2 {
        let list = host.new_list().unwrap();
        list.close();
        host.execute(&[&list]);
    }
    assert_eq!(
        crate::direct::retired_for_tests(),
        0,
        "nothing held after the work before it"
    );
}

/// Committed memory of `pages` pages at or above `lowest` (below `lowest`
/// times 2), as `XMemVirtualAlloc` asks the host for it; 0 if the host has
/// no room there.
fn commit_at_or_above(lowest: usize, pages: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_ADDRESS_REQUIREMENTS, MEM_EXTENDED_PARAMETER, MemExtendedParameterAddressRequirements,
        VirtualAlloc2,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut requirements = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: lowest as *mut _,
        HighestEndingAddress: (2 * lowest - 1) as *mut _,
        Alignment: 0,
    };
    let mut parameter = MEM_EXTENDED_PARAMETER::default();
    parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
    // SAFETY: a fresh allocation of ours; the parameter outlives the call.
    let at = unsafe {
        VirtualAlloc2(
            GetCurrentProcess(),
            std::ptr::null(),
            pages * PAGE,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
            &mut parameter,
            1,
        )
    };
    at as usize
}

/// Title memory above 2^37 and above 2^39 (Grand Theft Auto VI's 1.3 GB
/// pool lay at 0x75_7556_0000) is direct too: the title's writes and a
/// shader's reach each other through it, and a page table (which reaches
/// 2^40) names it.
#[test]
fn title_memory_far_up_is_direct_too() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let pass = Pass::new();
    for lowest in [1usize << 37, 1 << 39] {
        let at = commit_at_or_above(lowest, 2);
        if at == 0 {
            eprintln!("no room at or above {lowest:#x} here: skipped");
            continue;
        }
        assert!(at >= lowest);
        assert!(
            crate::direct::back(at, 2 * PAGE),
            "{at:#x} backed by GPU heaps"
        );
        assert!(crate::direct::covers(at, 2 * PAGE));
        write(at, |k| 0x6000 + k as u32);
        assert_eq!(
            gpu_word(at + 4),
            0x6001,
            "{at:#x}: the title's write as the GPU reads it"
        );
        let list = host.new_list().unwrap();
        pass.run(&list, at, at + PAGE);
        list.close();
        host.execute(&[&list]);
        assert_eq!(
            read(at + PAGE),
            plus(0x6001),
            "{at:#x}: the shader's write as the title reads it"
        );
        crate::direct::released(at, 2 * PAGE);
        // SAFETY: ours.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }
}

/// Committed memory across a window line (`MANGROVE_DIRECT_WINDOWS=1`) with a
/// title buffer across the line in it, as Grand Theft Auto VI's 2.2 GB
/// commit in one run: a line (one every 2 GiB of title addresses) fell 540 MB
/// into it there (1,368 MB in, in most runs), across a 90 MB buffer
/// 506-596 MB in, whose first lookup made it a host copy for the run (284
/// MB of refreshes a frame). Reproduced: the buffer's lookup gets a copy
/// while either side alone reads the windows in place. With
/// `MANGROVE_DIRECT_WHOLE_COMMITS=1` the commit has buffers of its own and
/// the buffer is read in place across the line: the title's writes on both
/// sides as the GPU reads them, and a shader's write across the line as the
/// title reads it.
#[test]
fn a_title_buffer_across_a_window_line_is_read_in_place_with_whole_commits() {
    let Some(_on) = On::new() else { return };
    crate::direct::TEST_WINDOWS.with(|c| c.set(Some(true)));
    if !crate::direct::windowed_for_tests() {
        eprintln!("the arena state here was made without windows: skipped");
        return;
    }
    let host = crate::host::host().unwrap();
    let pass = Pass::new();
    const RESOURCE: usize = 0x506;
    for whole in [false, true] {
        crate::direct::TEST_WHOLE_COMMITS.with(|c| c.set(Some(whole)));
        crate::shadow::lookups_moved();
        let Some(m) = Backed::across_line(4) else {
            eprintln!("no room across a window line here: skipped");
            return;
        };
        let line = m.page(2);
        assert!(line.is_multiple_of(crate::direct::window_bytes_for_tests()));
        // The buffer starts 0x6000 into the commit's first page (as GTA's,
        // at 0xefde36000), across the line.
        let (start, len) = (m.page(0) + 0x6000, 3 * PAGE);
        crate::shadow::register(RESOURCE, start as u64, len as u64);
        write(line - BYTES, |k| 0x100 + k as u32);
        write(line, |k| 0x200 + k as u32);
        // Either side alone is in place, whatever the switch.
        assert!(arena(m.page(0)).is_aliased() && arena(m.page(3)).is_aliased());
        let s = crate::shadow::find(start as u64, len as u64).expect("a host buffer");
        if whole {
            assert!(
                s.is_aliased(),
                "across the line: in place, through the commit's own buffer"
            );
            assert_eq!(
                gpu_word_of(&s, line - BYTES),
                0x100,
                "the title's write below the line as the GPU reads it"
            );
            assert_eq!(gpu_word_of(&s, line), 0x200, "and above it");
            // `dst = src + 1`, `dst` across the line through the buffer.
            let src = m.page(0) + 0x8000;
            write(src, |k| 0x300 + k as u32);
            let list = host.new_list().unwrap();
            // SAFETY: an open list; live objects of ours.
            unsafe {
                list.list.SetComputeRootSignature(&pass.root);
                list.list.SetPipelineState(&pass.pso);
                list.list
                    .SetComputeRootShaderResourceView(0, arena(src).gpu(src as u64));
                list.list
                    .SetComputeRootUnorderedAccessView(1, s.gpu((line - BYTES / 2) as u64));
                list.list.Dispatch(1, 1, 1);
            }
            list.close();
            host.execute(&[&list]);
            assert_eq!(
                read(line - BYTES / 2),
                plus(0x301),
                "the shader's write across the line as the title reads it"
            );
        } else {
            assert!(!s.is_aliased(), "across the line: a host copy");
        }
        crate::shadow::unregister(RESOURCE, start as u64);
        drop(s);
        drop(m);
        // The batch that maps zeros over its pages, before the next commit
        // there.
        for _ in 0..2 {
            let list = host.new_list().unwrap();
            list.close();
            host.execute(&[&list]);
        }
    }
}

/// `MANGROVE_DIRECT_LAZY_UNMAP=1`: an unmapped page keeps its old tile on
/// the GPU (no zeros mapped), reads its old bytes; when its tile is mapped
/// at another page, it maps zeros in that same batch; a page mapped again
/// onto the tile it still showed costs no mapping.
#[test]
fn lazy_unmaps_leave_the_tile_until_it_goes_elsewhere() {
    // The arena state is made with the switch on (a test of its own).
    crate::direct::TEST_LAZY.with(|c| c.set(Some(true)));
    let Some(_on) = On::new() else {
        crate::direct::TEST_LAZY.with(|c| c.set(None));
        return;
    };
    let m = Physical::new(4, 2);
    m.put(0, 0x10);
    m.show(0, Some(0));
    assert_eq!(gpu_word(m.page(0)), 0x10);
    let before = crate::direct::lazy_counts_for_tests();
    m.show(0, None);
    assert_eq!(
        gpu_word(m.page(0)),
        0x10,
        "unmapped, its old tile still read (no zeros mapped)"
    );
    let left = crate::direct::lazy_counts_for_tests();
    assert_eq!(left[0], before[0] + 1, "left mapped");
    // Its tile at page 1 now: page 0 maps zeros in the same batch.
    m.show(1, Some(0));
    assert_eq!(gpu_word(m.page(1)), 0x10, "the tile at its new page");
    assert_eq!(gpu_word(m.page(0)), 0, "the old page zeros");
    assert_eq!(
        crate::direct::lazy_counts_for_tests()[1],
        left[1] + 1,
        "zeroed as its tile went elsewhere"
    );
    // Unmapped and mapped again onto the same tile: already there.
    m.show(1, None);
    gpu_word(m.page(2));
    m.put(0, 0x11);
    m.show(1, Some(0));
    assert_eq!(gpu_word(m.page(1)), 0x11);
    assert!(
        crate::direct::lazy_counts_for_tests()[2] > left[2],
        "mapped again onto its tile: no mapping"
    );
    crate::direct::TEST_LAZY.with(|c| c.set(None));
}

/// `MANGROVE_DIRECT_ALIASES=1`: a page whose tile another page shows too
/// stays on the arena, one heap tile mapped at both offsets, and the GPU
/// reads the tile through either. A submission whose shaders may write
/// such pages is waited for before the next one runs (#1013's spike, B4).
#[test]
fn pages_shown_at_two_addresses_stay_on_the_arena_with_aliases() {
    let Some(_on) = On::new() else { return };
    crate::direct::TEST_ALIASES.with(|c| c.set(Some(true)));
    let m = Physical::new(4, 2);
    m.put(1, 0x77);
    m.show(0, Some(0));
    m.show(1, Some(1));
    m.show(3, Some(1));
    let over =
        |k: usize| crate::shadow::find(m.page(k) as u64, BYTES as u64).map(|s| s.is_aliased());
    assert_eq!(over(1), Some(true), "shown at page 3 too: still the arena");
    assert_eq!(over(3), Some(true));
    assert!(crate::direct::any_shared() && crate::direct::shares(m.page(1), BYTES));
    assert_eq!(
        [gpu_word(m.page(1)), gpu_word(m.page(3))],
        [0x77, 0x77],
        "one tile through both offsets"
    );
}

/// A decommit of committed direct memory keeps its pages (the heap's), zeroed
/// as a commit again would find them, and leaves the pages beside it alone;
/// the GPU reads the zeros through the arena.
#[test]
fn a_decommit_keeps_direct_pages_zeroed() {
    let Some(_on) = On::new() else { return };
    let m = Backed::new(2);
    write(m.page(0), |k| 0x4000 + k as u32);
    write(m.page(1), |k| 0x5000 + k as u32);
    assert_eq!(
        crate::direct::decommitting(m.page(1), PAGE),
        vec![],
        "all of it direct: nothing left to decommit"
    );
    assert_eq!(read(m.page(1)), vec![0; WORDS], "zeroed");
    assert_eq!(
        read(m.page(0)),
        plus(0x4000),
        "the page beside it as it was"
    );
    assert_eq!(gpu_word(m.page(1)), 0, "the GPU reads the zeros");
    assert_eq!(gpu_word(m.page(0) + 4), 0x4001);
    // Memory that is not direct is left to the caller.
    let other = 0x1000_0000_usize;
    assert_eq!(
        crate::direct::decommitting(other, PAGE),
        vec![(other, PAGE)]
    );
}

/// Indirect records in direct memory are clamped where today's in-place
/// records are: hoisted into the list's prelude unless the list itself
/// writes them before (`HostList::clamp_blocker`), which a write declared
/// over them makes it do.
#[test]
fn indirect_records_in_direct_memory_follow_their_lists_writes() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let m = Backed::new(1);
    assert!(
        !crate::indirect::clamped_in_place(m.at as u64, 64, None),
        "not held back for being direct"
    );
    let list = host.new_list().unwrap();
    assert!(
        list.clamp_blocker(m.at as u64, 64, None).is_none(),
        "nothing written before: hoisted"
    );
    arena(m.at).gpu_writes(&list, m.at as u64, 64, false);
    assert!(
        list.clamp_blocker(m.at as u64, 64, None).is_some(),
        "written by the list before: not hoisted"
    );
    HostCommands::close(&list);
}

/// A typed view's host copy over direct memory written by a shader is
/// copied into the span on the GPU before the list's next command: a
/// direct reader after it (a draw of vertices a typed compute pass wrote,
/// mt283's faces) reads what it wrote, in the same list.
#[test]
fn what_a_copy_over_direct_memory_is_written_reaches_direct_readers_after_it() {
    let Some(_on) = On::new() else { return };
    crate::direct::TEST_COPY_SYNC.with(|c| c.set(Some(true)));
    let host = crate::host::host().unwrap();
    let pass = Pass::new();
    let m = Backed::new(2);
    let (src, mid, out) = (m.page(0), m.page(0) + 0x1000, m.page(1));
    write(src, |k| 0x4000 + k as u32);
    // A host copy of its own over `mid` (as a typed view gets one).
    let (copy, own) = crate::shadow::for_view(mid as u64 + 4, BYTES as u64, 16)
        .expect("a copy of its own");
    assert!(own && !copy.is_aliased());
    let list = host.new_list().unwrap();
    // `copy[mid..] = src + 1`, written through the copy.
    // SAFETY: an open list; live objects of ours.
    unsafe {
        list.list.SetComputeRootSignature(&pass.root);
        list.list.SetPipelineState(&pass.pso);
        list.list
            .SetComputeRootShaderResourceView(0, arena(src).gpu(src as u64));
        list.list
            .SetComputeRootUnorderedAccessView(1, copy.gpu(mid as u64 + 4));
        list.list.Dispatch(1, 1, 1);
    }
    copy.gpu_writes(&list, mid as u64 + 4, BYTES as u64, false);
    // A direct reader after it in the same list: `out = mid + 1`.
    pass.run(&list, mid + 4, out);
    HostCommands::close(&list);
    host.execute(&[&list]);
    assert_eq!(
        read(out),
        plus(0x4002),
        "the direct reader saw the copy's write"
    );
    crate::direct::TEST_COPY_SYNC.with(|c| c.set(None));
    drop(copy);
}
