//! Title copies, fills and snapshots on direct title memory
//! (`MANGROVE_DIRECT_MEMORY=1`, `crate::direct`): the GPU reads and writes
//! that memory in place, so a copy into it or a read of it on the CPU while
//! a submission is prepared would meet earlier work still in the air. They
//! run on the GPU in submission order instead
//! ([`super::HostList::gpu_title_copy`], [`super::HostList::copy_in_place`]),
//! with no switch of their own; what the GPU cannot take (overlapping
//! ranges, pages shown twice) stays on the CPU as before, and with the
//! switch off nothing changes.
//!
//! Runs on any host with reserved buffers under Rosetta (D3DMetal, or our
//! D3D12 with `MANGROVE_D3D12_TILES=1`); skipped elsewhere.
//!
//! `tools/macos/test-wine.sh -p mangrove-gpu --lib -- --test-threads=1 host::direct_copy_tests`

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::{Interface, s};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

use super::gpu_copies::{
    CPU_NOT_IN_PLACE, CPU_OVERLAP, GPU_COPIED, READS_ON_GPU, READS_STALE, take_gpu_copies,
};
use crate::alias::PhysicalHeap;
use crate::backend::HostGpu;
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

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Direct title memory on for this thread, submissions synchronous, one
/// test at a time; `None` where the host cannot do it.
struct On {
    _mode: super::flight::ModeGuard,
    _serial: std::sync::MutexGuard<'static, ()>,
}

impl On {
    fn new() -> Option<On> {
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
        let mode = super::flight::ModeGuard::new(false, false);
        take_gpu_copies();
        Some(On {
            _mode: mode,
            _serial: serial,
        })
    }
}

impl Drop for On {
    fn drop(&mut self) {
        crate::direct::TEST_DIRECT.with(|c| c.set(None));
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

/// The GPU address of title address `at` through the arena.
fn arena(at: usize) -> u64 {
    let s = crate::shadow::find(at as u64, BYTES as u64).expect("a host buffer");
    assert!(s.is_aliased(), "{at:#x} read in place over the arena");
    s.gpu(at as u64)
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
            s!("direct_copies"),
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

    /// `dst = src + 1` over `WORDS` words at GPU addresses.
    fn run_gpu(&self, list: &super::HostList, src: u64, dst: u64) {
        // SAFETY: an open list; live objects of ours.
        unsafe {
            list.list.ResourceBarrier(&[super::uav_barrier()]);
            list.list.SetComputeRootSignature(&self.root);
            list.list.SetPipelineState(&self.pso);
            list.list.SetComputeRootShaderResourceView(0, src);
            list.list.SetComputeRootUnorderedAccessView(1, dst);
            list.list.Dispatch(1, 1, 1);
            list.list.ResourceBarrier(&[super::uav_barrier()]);
        }
    }

    /// `dst = src + 1` over `WORDS` words of direct title memory.
    fn run(&self, list: &super::HostList, src: usize, dst: usize) {
        self.run_gpu(list, arena(src), arena(dst));
    }
}

/// A submission handed to the host queue behind a gate the test opens: the
/// work after it on the queue waits for it, as a flight in the air.
struct Gated {
    gate: ID3D12Fence,
    done: ID3D12Fence,
    /// Signalled on the queue right behind the gated submission
    /// ([`Gated::holds`]).
    probe: ID3D12Fence,
    queue: ID3D12CommandQueue,
}

impl Gated {
    /// After a submission of nothing, which maps what the arena holds so
    /// far and makes it resident, as a launch does.
    fn new() -> Gated {
        let host = crate::host::host().unwrap();
        let empty = host.new_list().unwrap();
        empty.close();
        host.execute(&[&empty]);
        let fence = || {
            // SAFETY: plain D3D12 creation on our device.
            unsafe {
                host.device
                    .CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
            }
            .unwrap()
        };
        Gated {
            gate: fence(),
            done: fence(),
            probe: fence(),
            queue: host.queue(),
        }
    }

    /// `list` (closed) goes to the queue behind the gate.
    fn first(&self, list: &super::HostList) {
        // SAFETY: a closed list and fences of ours, on the host queue.
        unsafe {
            self.queue.Wait(&self.gate, 1).unwrap();
            self.queue
                .ExecuteCommandLists(&[Some(list.list.cast().unwrap())]);
        }
    }

    /// Whether the queue holds the gated submission (after [`Gated::first`]):
    /// D3DMetal does; our D3D12 runs work behind a queue's `Wait` at once
    /// unless it orders such waits on the GPU. Where it does not, the tests
    /// still check the order of what they read and write, but nothing is
    /// held in the air.
    fn holds(&self) -> bool {
        // SAFETY: a fence of ours, signalled on the host queue.
        unsafe { self.queue.Signal(&self.probe, 1).unwrap() };
        std::thread::sleep(std::time::Duration::from_millis(50));
        // SAFETY: a fence of ours.
        let held = unsafe { self.probe.GetCompletedValue() } == 0;
        if !held {
            eprintln!(
                "the host queue does not hold work behind a Wait here: nothing held in the air"
            );
        }
        held
    }

    /// `list` (closed) goes to the queue after the gated one, as the next
    /// submission handed to it.
    fn next(&self, list: &super::HostList) {
        // SAFETY: as above.
        unsafe {
            crate::direct::launching(&self.queue, crate::host::submissions_begun() + 1);
            self.queue
                .ExecuteCommandLists(&[Some(list.list.cast().unwrap())]);
            self.queue.Signal(&self.done, 1).unwrap();
        }
    }

    /// Opens the gate and waits for both.
    fn open(&self) {
        // SAFETY: fences of ours.
        unsafe {
            self.gate.Signal(1).unwrap();
            let began = std::time::Instant::now();
            while self.done.GetCompletedValue() < 1 && began.elapsed().as_secs() < 10 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(self.done.GetCompletedValue(), 1, "the queue ran both");
        }
    }
}

/// A fill of upload memory from direct memory is a copy on the GPU at the
/// fill's place in the list: it holds what the shader before it in the
/// list wrote there, and nothing reads title memory at submission.
#[test]
fn a_fill_from_direct_memory_holds_what_the_shader_before_it_wrote() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let pass = Pass::new();
    let m = Backed::new(2);
    let (s, a, o) = (m.page(0), m.page(0) + 0x1000, m.page(1));
    write(s, |k| 0x4000 + k as u32);
    write(a, |_| 0xdead_0000);
    let list = host.new_list().unwrap();
    pass.run(&list, s, a);
    let filled = list
        .fill_scratch(a as *const u8, BYTES as u64)
        .expect("a fill");
    pass.run_gpu(&list, filled, arena(o));
    list.close();
    let flags = list.batch_flags();
    assert!(
        !flags.has_cpu_read && !flags.has_title_copy,
        "nothing read on the CPU at submission"
    );
    host.execute(&[&list]);
    assert_eq!(read(a), plus(0x4001));
    assert_eq!(read(o), plus(0x4002), "the fill holds the shader's write");
    let counts = take_gpu_copies();
    assert_eq!(
        [counts[READS_ON_GPU], counts[READS_STALE]],
        [1, 0],
        "{counts:?}"
    );
}

/// A snapshot of constants in direct memory, as a fill, after a shader of
/// its list wrote them; a second snapshot of the same bytes reuses the
/// first (as on the CPU, until a title copy).
#[test]
fn a_snapshot_of_direct_memory_holds_what_the_shader_before_it_wrote() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let pass = Pass::new();
    let m = Backed::new(2);
    let (s, a, o) = (m.page(0), m.page(0) + 0x2000, m.page(1));
    write(s, |k| 0x6000 + k as u32);
    let list = host.new_list().unwrap();
    pass.run(&list, s, a);
    let (buffer, at) = list.snapshot(a as u64, BYTES as u64).expect("a snapshot");
    let again = list
        .snapshot(a as u64, BYTES as u64)
        .expect("the snapshot again");
    assert!(again.0 == buffer && again.1 == at, "reused");
    // SAFETY: a live buffer of the list.
    let snapped = unsafe { buffer.GetGPUVirtualAddress() } + at;
    pass.run_gpu(&list, snapped, arena(o));
    list.close();
    assert!(!list.batch_flags().has_cpu_read);
    host.execute(&[&list]);
    assert_eq!(
        read(o),
        plus(0x6002),
        "the snapshot holds the shader's write"
    );
    assert_eq!(take_gpu_copies()[READS_ON_GPU], 1);
}

/// A title copy into direct memory, then a fill and a snapshot of what it
/// wrote later in its list: both hold the copy's bytes, not those before
/// it (which a read at submission would hold).
#[test]
fn fills_and_snapshots_after_a_copy_on_the_gpu_hold_what_it_wrote() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let pass = Pass::new();
    let m = Backed::new(3);
    let (a, b, o, p) = (m.page(0), m.page(1) + 0x300, m.page(2), m.page(2) + 0x1000);
    write(a, |k| 0x7000 + k as u32);
    write(b, |_| 0xdead_0000);
    let list = host.new_list().unwrap();
    // A fill before the copy, of the bytes it overwrites.
    let before = list
        .fill_scratch(b as *const u8, BYTES as u64)
        .expect("a fill");
    assert!(
        list.gpu_title_copy(b, a, BYTES, false),
        "into direct memory: on the GPU"
    );
    let filled = list
        .fill_scratch(b as *const u8, BYTES as u64)
        .expect("a fill");
    assert_ne!(
        filled, before,
        "a fill from before the copy is not reused after it"
    );
    let (buffer, at) = list.snapshot(b as u64, BYTES as u64).expect("a snapshot");
    pass.run_gpu(&list, filled, arena(o));
    // SAFETY: a live buffer of the list.
    pass.run_gpu(
        &list,
        unsafe { buffer.GetGPUVirtualAddress() } + at,
        arena(p),
    );
    list.close();
    let flags = list.batch_flags();
    assert!(
        !flags.has_cpu_read && !flags.has_title_copy,
        "nothing on the CPU at submission"
    );
    host.execute(&[&list]);
    assert_eq!(read(b), plus(0x7000), "the copy");
    assert_eq!(read(o), plus(0x7001), "the fill after it holds its bytes");
    assert_eq!(
        read(p),
        plus(0x7001),
        "the snapshot after it holds its bytes"
    );
    let counts = take_gpu_copies();
    assert_eq!(
        [counts[GPU_COPIED], counts[READS_ON_GPU]],
        [1, 3],
        "{counts:?}"
    );
}

/// Across submissions, with the first still in the air: its shader writes
/// `a`; the next one copies `a` to `b` and reads `b`. Prepared on the CPU,
/// the copy would read `a` before the first wrote it; on the GPU it follows
/// it in the queue's order.
#[test]
fn a_copy_reads_what_the_submission_in_the_air_writes() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let pass = Pass::new();
    let m = Backed::new(2);
    let (s, a, b, o) = (m.page(0), m.page(0) + 0x1000, m.page(1), m.page(1) + 0x1000);
    write(s, |k| 0x8000 + k as u32);
    write(a, |_| 0xdead_0000);
    let gated = Gated::new();
    let first = host.new_list().unwrap();
    pass.run(&first, s, a);
    first.close();
    gated.first(&first);
    let held = gated.holds();
    let second = host.new_list().unwrap();
    assert!(second.gpu_title_copy(b, a, BYTES, false));
    pass.run(&second, b, o);
    second.close();
    assert!(
        !second.batch_flags().has_title_copy,
        "no copy at submission"
    );
    gated.next(&second);
    if held {
        assert_eq!(read(a), vec![0xdead_0000; WORDS], "the first is held");
    }
    gated.open();
    assert_eq!(
        read(b),
        plus(0x8001),
        "the copy read what the one in the air wrote"
    );
    assert_eq!(read(o), plus(0x8002));
    drop((first, second));
}

/// The other way round: the submission in the air reads `b`; the next one
/// copies into `b`. Prepared on the CPU, the copy would change `b` before
/// the first read it; on the GPU it waits for it.
#[test]
fn a_copy_waits_for_the_reads_of_the_submission_in_the_air() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let pass = Pass::new();
    let m = Backed::new(2);
    let (a, b, o) = (m.page(0), m.page(1), m.page(1) + 0x1000);
    write(a, |k| 0x9100 + k as u32);
    write(b, |k| 0x9000 + k as u32);
    let gated = Gated::new();
    let first = host.new_list().unwrap();
    pass.run(&first, b, o);
    first.close();
    gated.first(&first);
    let held = gated.holds();
    let second = host.new_list().unwrap();
    assert!(second.gpu_title_copy(b, a, BYTES, false));
    second.close();
    gated.next(&second);
    if held {
        assert_eq!(
            read(b),
            plus(0x9000),
            "nothing copied while the first waits"
        );
    }
    gated.open();
    assert_eq!(read(o), plus(0x9001), "the first read b as it was");
    assert_eq!(read(b), plus(0x9100), "then the copy");
    drop((first, second));
}

/// A fill in the next submission reads what the one in the air writes.
#[test]
fn a_fill_reads_what_the_submission_in_the_air_writes() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let pass = Pass::new();
    let m = Backed::new(2);
    let (s, a, o) = (m.page(0), m.page(0) + 0x1000, m.page(1));
    write(s, |k| 0xa000 + k as u32);
    let gated = Gated::new();
    let first = host.new_list().unwrap();
    pass.run(&first, s, a);
    first.close();
    gated.first(&first);
    gated.holds();
    let second = host.new_list().unwrap();
    let filled = second
        .fill_scratch(a as *const u8, BYTES as u64)
        .expect("a fill");
    pass.run_gpu(&second, filled, arena(o));
    second.close();
    assert!(
        !second.batch_flags().has_cpu_read,
        "nothing read at submission"
    );
    gated.next(&second);
    gated.open();
    assert_eq!(
        read(o),
        plus(0xa002),
        "the fill read what the one in the air wrote"
    );
    drop((first, second));
}

/// Overlapping ranges stay on the CPU (`memmove` at submission, counted),
/// in direct memory as elsewhere, and come out as a `memmove` would, after
/// the submission before that wrote the source.
#[test]
fn overlapping_moves_in_direct_memory_stay_on_the_cpu_and_are_exact() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let pass = Pass::new();
    let m = Backed::new(2);
    let (s, a) = (m.page(0), m.page(1));
    write(s, |k| 0xb000 + k as u32);
    let first = host.new_list().unwrap();
    pass.run(&first, s, a);
    first.close();
    host.execute(&[&first]);
    let second = host.new_list().unwrap();
    // Forward and back over the same words: `a + 16 = a` then `a = a + 32`.
    assert!(
        !second.gpu_title_copy(a + 16, a, BYTES, true),
        "overlapping: on the CPU"
    );
    second.defer_move((a + 16) as *mut u8, a as *const u8, BYTES);
    second.close();
    assert!(second.batch_flags().has_title_copy, "a move at submission");
    host.execute(&[&second]);
    let moved = read(a + 16);
    assert_eq!(moved, plus(0xb001), "moved forward as memmove");
    assert_eq!(read(a)[..4], plus(0xb001)[..4], "the bytes before it kept");
    let third = host.new_list().unwrap();
    assert!(!third.gpu_title_copy(a, a + 32, BYTES, true));
    third.defer_move(a as *mut u8, (a + 32) as *const u8, BYTES);
    // A shader after it in the list reads the moved bytes.
    pass.run(&third, a, m.page(1) + 0x2000);
    third.close();
    host.execute(&[&third]);
    let mut back = plus(0xb001)[4..].to_vec();
    back.extend_from_slice(&read(a + 32 + BYTES - 16)[..4]);
    assert_eq!(read(a), back, "moved back as memmove");
    assert_eq!(
        read(m.page(1) + 0x2000),
        back.iter().map(|w| w + 1).collect::<Vec<_>>(),
        "the shader after it"
    );
    let counts = take_gpu_copies();
    assert_eq!(
        [counts[CPU_OVERLAP], counts[GPU_COPIED]],
        [2, 0],
        "{counts:?}"
    );
}

/// A destination whose page shows a heap tile another page shows too is
/// not read through the arena (spike B4): the copy stays on the CPU.
#[test]
fn copies_into_pages_shown_twice_stay_on_the_cpu() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let pages = 4;
    // SAFETY: a fresh read-write allocation of ours.
    let at = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            pages * PAGE,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    } as usize;
    assert_ne!(at, 0);
    assert!(crate::direct::span(at, pages * PAGE), "mirrored");
    let heap = PhysicalHeap::new(&host.device, 2 * PAGE).expect("a CPU-visible heap");
    let show = |k: usize, t: usize| {
        // SAFETY: our page and the heap's tile.
        assert!(unsafe { heap.alias_view(at + k * PAGE, t * PAGE, PAGE) });
        crate::tiled::physical_retiled(at + k * PAGE, PAGE, &[heap.tile(t * PAGE)]);
    };
    show(0, 0);
    show(1, 1);
    show(3, 1);
    let list = host.new_list().unwrap();
    assert!(
        list.gpu_title_copy(at + 0x100, at + 0x2000, BYTES, false),
        "its own tile: the GPU"
    );
    assert!(
        !list.gpu_title_copy(at + PAGE, at, BYTES, false),
        "shown twice: the CPU"
    );
    list.close();
    let counts = take_gpu_copies();
    assert_eq!(
        [counts[GPU_COPIED], counts[CPU_NOT_IN_PLACE]],
        [1, 1],
        "{counts:?}"
    );
    drop(list);
    crate::direct::released(at, pages * PAGE);
    // SAFETY: ours.
    unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
}

/// With the switch off (and outside direct memory), a title copy, a fill
/// and a snapshot take today's paths: no copy on the GPU without
/// `MANGROVE_GPU_TITLE_COPIES`, the fill and snapshot at submission.
#[test]
fn with_the_switch_off_nothing_changes() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let Some(host) = crate::host::host() else {
        return;
    };
    crate::direct::TEST_DIRECT.with(|c| c.set(Some(false)));
    assert!(!crate::direct::enabled());
    let mut plain = vec![0u32; 4 * WORDS];
    let p = plain.as_mut_ptr() as usize;
    assert!(!crate::direct::covers(p, BYTES));
    take_gpu_copies();
    let list = host.new_list().unwrap();
    assert!(
        !list.gpu_title_copy(p + BYTES, p, BYTES, false),
        "the CPU, as today"
    );
    list.fill_scratch(p as *const u8, BYTES as u64)
        .expect("a fill");
    list.snapshot(p as u64, BYTES as u64).expect("a snapshot");
    list.close();
    assert!(
        list.batch_flags().has_cpu_read,
        "the fill and snapshot at submission"
    );
    assert_eq!(
        take_gpu_copies(),
        [0; 12],
        "nothing counted: returned before looking"
    );
    drop(list);
    drop(plain);
    crate::direct::TEST_DIRECT.with(|c| c.set(None));
}
