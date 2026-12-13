//! Title copies on the GPU (`MANGROVE_GPU_TITLE_COPIES=1`,
//! [`super::HostList::gpu_title_copy`]) on a host that wraps memory (our
//! D3D12 on Metal): a copy follows the shaders before it that wrote its
//! source and its destination, in its list and in a list before it in the
//! submission, and precedes the shader after it that reads what it wrote;
//! a snapshot of its bytes later in the list holds them; overlapping
//! ranges, memory not read in place and memory shown at another address
//! stay on the CPU.
//!
//! Shaders run one group of 64 threads with no loops.
//!
//! `tools/macos/test-wine.sh -p mangrove-gpu --lib -- --test-threads=1 host::title_copy_tests`
//! (with our `d3d12.dll` beside the test binary).

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::s;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

use super::gpu_copies::{
    CPU_NOT_IN_PLACE, CPU_OVERLAP, CPU_SHOWN, CPU_TRACKED, CPU_WIDENED, GPU_COPIED,
    GPU_PAGE_SHARED, GPU_TITLE_COPIES_BYTES_TEST, GPU_TITLE_COPIES_TEST, HOST_COPIES_TOO,
    READS_ON_GPU, take_gpu_copies,
};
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

/// The switch on for this thread, one test at a time; `None` without a
/// host that wraps memory.
struct On(#[allow(dead_code)] std::sync::MutexGuard<'static, ()>);

impl On {
    fn new() -> Option<On> {
        let serial = crate::heap_worker::serial();
        let host = crate::host::host()?;
        if !host.open_existing_heap_supported() || !super::gpu_copies::ours() {
            eprintln!("no in-place title memory on our D3D12 here: skipped");
            return None;
        }
        GPU_TITLE_COPIES_TEST.with(|on| on.set(true));
        take_gpu_copies();
        Some(On(serial))
    }
}

impl Drop for On {
    fn drop(&mut self) {
        GPU_TITLE_COPIES_TEST.with(|on| on.set(false));
        GPU_TITLE_COPIES_BYTES_TEST.with(|on| on.set(None));
    }
}

/// Title memory of `pages` 64 KiB pages read in place (as `XMemVirtualAlloc`
/// commits it), zeroed.
struct InPlace {
    at: usize,
}

impl InPlace {
    fn new(pages: usize) -> InPlace {
        Self::with(pages, 0)
    }

    /// [`InPlace::new`] in write-watched memory, as the runtime's pools
    /// are: what [`crate::watch::track`] takes. Every page is written first,
    /// so that none is read-only when its host buffer is made.
    fn watched(pages: usize) -> InPlace {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        Self::with(pages, MEM_WRITE_WATCH)
    }

    fn with(pages: usize, flags: u32) -> InPlace {
        // SAFETY: a fresh read-write allocation of ours.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                pages * PAGE,
                MEM_RESERVE | MEM_COMMIT | flags,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(at, 0, "memory");
        for k in 0..pages {
            // SAFETY: inside our committed memory.
            unsafe { ((at + k * PAGE) as *mut u32).write_volatile(0) };
        }
        assert!(
            crate::alias::alias_region(at, pages * PAGE, false),
            "in place"
        );
        InPlace { at }
    }

    fn page(&self, k: usize) -> usize {
        self.at + k * PAGE
    }

    fn write(&self, at: usize, words: impl Fn(usize) -> u32) {
        for k in 0..WORDS {
            // SAFETY: inside our committed memory.
            unsafe { ((at + 4 * k) as *mut u32).write_volatile(words(k)) };
        }
    }

    fn read(at: usize) -> Vec<u32> {
        // SAFETY: inside our committed memory; the GPU is done with it.
        (0..WORDS)
            .map(|k| unsafe { ((at + 4 * k) as *const u32).read_volatile() })
            .collect()
    }
}

impl Drop for InPlace {
    fn drop(&mut self) {
        crate::alias::unalias_region(self.at);
        // SAFETY: ours; its host buffer went with its entry (lists done).
        unsafe { VirtualFree(self.at as *mut _, 0, MEM_RELEASE) };
    }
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
            s!("title_copy"),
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

    /// `dst = src + 1` over `WORDS` words of title memory read in place.
    fn run(&self, list: &super::HostList, src: usize, dst: usize) {
        let gpu = |at: usize| {
            crate::shadow::find(at as u64, BYTES as u64)
                .expect("in place")
                .gpu(at as u64)
        };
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

fn plus(base: u32) -> Vec<u32> {
    (0..WORDS as u32).map(|k| base + k).collect()
}

/// A list before it in the submission writes the source (`a = s + 1`), and
/// a shader in its own list the destination (`b = a + 1`); the copy on the
/// GPU (`b = a`) follows both, and the shader after it reads its bytes
/// (`o = b + 1`). Nothing of it runs on the CPU: no title copy step, the
/// destination declared as written by the GPU.
#[test]
fn a_copy_on_the_gpu_runs_in_order_with_the_shaders_around_it() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let pass = Pass::new();
    let m = InPlace::new(4);
    let (s, a, b, o) = (m.page(0), m.page(1) + 0x100, m.page(2) + 0x40, m.page(3));
    m.write(s, |k| 0x1000 + k as u32);
    m.write(b, |_| 0xdead_0000);
    let first = host.new_list().unwrap();
    pass.run(&first, s, a);
    first.close();
    let second = host.new_list().unwrap();
    pass.run(&second, a, b);
    assert!(
        second.gpu_title_copy(b, a, BYTES, false),
        "into memory read in place: on the GPU"
    );
    pass.run(&second, b, o);
    second.close();
    let flags = second.batch_flags();
    assert!(
        !flags.has_title_copy && !flags.has_cpu_read,
        "no copy at submission"
    );
    assert!(flags.has_gpu_write, "its destination written by the GPU");
    host.execute(&[&first, &second]);
    assert_eq!(
        InPlace::read(a),
        plus(0x1001),
        "the source the list before wrote"
    );
    assert_eq!(
        InPlace::read(b),
        plus(0x1001),
        "the copy after the shader that wrote its destination"
    );
    assert_eq!(
        InPlace::read(o),
        plus(0x1002),
        "the shader after it read what it wrote"
    );
    let counts = take_gpu_copies();
    assert_eq!(counts[GPU_COPIED], 1, "{counts:?}");
}

/// A snapshot of the copy's bytes later in its list is copied on the GPU
/// after it: it holds what the copy wrote, not the bytes before it (which a
/// snapshot taken while the submission is prepared would hold).
#[test]
fn a_snapshot_after_a_copy_on_the_gpu_holds_what_it_wrote() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let m = InPlace::new(2);
    let (a, b, o) = (m.page(0), m.page(1), m.page(1) + 0x1000);
    m.write(a, |k| 0x5000 + k as u32);
    let list = host.new_list().unwrap();
    assert!(list.gpu_title_copy(b, a, BYTES, false));
    let (buffer, at) = list.snapshot(b as u64, BYTES as u64).expect("a snapshot");
    let out = crate::shadow::find(o as u64, BYTES as u64).unwrap();
    // SAFETY: an open list; live buffers.
    unsafe {
        list.list.ResourceBarrier(&[super::uav_barrier()]);
        list.list
            .CopyBufferRegion(&out.buffer, out.offset(o as u64), &buffer, at, BYTES as u64);
    }
    list.close();
    host.execute(&[&list]);
    assert_eq!(
        InPlace::read(o),
        plus(0x5000),
        "the snapshot holds the copy's bytes"
    );
    let counts = take_gpu_copies();
    assert_eq!(counts[READS_ON_GPU], 1, "{counts:?}");
}

/// Overlapping ranges, a destination not read in place and one shown at
/// another address stay on the CPU, each counted.
#[test]
fn copies_the_gpu_cannot_take_stay_on_the_cpu() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let m = InPlace::new(2);
    let list = host.new_list().unwrap();
    // Overlapping: `memmove` on the CPU.
    assert!(!list.gpu_title_copy(m.at + 16, m.at, BYTES, true));
    // Plain memory, read through a host copy.
    let mut plain = vec![0u32; 4 * WORDS];
    let p = plain.as_mut_ptr() as usize;
    assert!(!list.gpu_title_copy(p, m.at, BYTES, false));
    // Shown at another address too (the runtime says so when it maps it).
    let page = m.page(1);
    crate::watch::title_memory_aliased(page, &[m.page(0)]);
    assert!(!list.gpu_title_copy(page, m.page(0) + 0x2000, BYTES, false));
    crate::watch::title_memory_remapped(page, PAGE);
    crate::watch::title_memory_remapped(m.page(0), PAGE);
    list.close();
    let counts = take_gpu_copies();
    assert_eq!(
        [
            counts[CPU_OVERLAP],
            counts[CPU_NOT_IN_PLACE],
            counts[CPU_SHOWN],
            counts[GPU_COPIED]
        ],
        [1, 1, 1, 0],
        "{counts:?}"
    );
    drop(plain);
}

/// A widened view (a copy of three-channel elements, 16 bytes each, made
/// from title memory) over the destination keeps the copy on the CPU; one
/// elsewhere in the same in-place allocation does not. A host copy of a
/// view's own bytes over the destination is brought up to date on the GPU
/// with it.
#[test]
fn only_what_holds_the_destinations_bytes_keeps_a_copy_on_the_cpu() {
    let Some(_on) = On::new() else { return };
    let host = crate::host::host().unwrap();
    let m = InPlace::new(4);
    let heap = crate::shadow::find(m.at as u64, BYTES as u64).expect("in place");
    // A widened view of 4 elements over page 1.
    let widened = heap
        .widened(m.page(1) as u64, 48, 0)
        .expect("a widened view");
    assert!(heap.has_widened());
    let list = host.new_list().unwrap();
    assert!(
        !list.gpu_title_copy(m.page(1) + 16, m.page(0), 16, false),
        "over the widened view: on the CPU"
    );
    // Elsewhere in the allocation: on the GPU.
    let (a, b) = (m.page(0), m.page(2) + 2);
    m.write(a, |k| 0x7000 + k as u32);
    // A view of 16-byte elements 2 bytes into page 2 starts on no page a
    // whole number of elements before it: a copy of its own bytes.
    let (view, own) = crate::shadow::for_view(b as u64, BYTES as u64, 16).expect("a view");
    assert!(
        own && !view.is_aliased(),
        "a host copy over the destination"
    );
    assert!(
        list.gpu_title_copy(b, a, BYTES, false),
        "away from the widened view: on the GPU"
    );
    list.close();
    host.execute(&[&list]);
    // SAFETY: inside our memory; the GPU is done with it.
    let title: Vec<u32> = (0..WORDS)
        .map(|k| unsafe { ((b + 4 * k) as *const u32).read_unaligned() })
        .collect();
    assert_eq!(title, plus(0x7000), "the title's bytes");
    assert_eq!(
        view.read_host(b as u64, WORDS),
        plus(0x7000),
        "and its host copy's"
    );
    let counts = take_gpu_copies();
    assert_eq!(
        [
            counts[CPU_WIDENED],
            counts[GPU_COPIED],
            counts[HOST_COPIES_TOO]
        ],
        [1, 1, 1],
        "{counts:?}"
    );
    drop((widened, view));
}

/// A tracker other than a host copy's (a texture's staging, here over the
/// second half of a page) keeps a copy on the CPU if the copy writes its
/// bytes. One into other bytes of its page stays on the CPU too, unless
/// `MANGROVE_GPU_TITLE_COPIES_BYTES=1`: then it runs on the GPU, writing
/// what the copy on the CPU would have.
#[test]
fn a_tracker_keeps_on_the_cpu_only_copies_into_its_bytes() {
    let Some(_on) = On::new() else { return };
    if !crate::watch::fault_tracking() {
        eprintln!("no fault tracking here: skipped");
        return;
    }
    let host = crate::host::host().unwrap();
    let m = InPlace::watched(2);
    let tracked = crate::watch::track(m.page(1) + PAGE / 2, PAGE / 2, false).expect("tracked");
    let (a, beside, into) = (m.page(0), m.page(1), m.page(1) + PAGE / 2 + 0x100);
    m.write(a, |k| 0x9000 + k as u32);
    let list = host.new_list().unwrap();
    let bytes = |on: bool| GPU_TITLE_COPIES_BYTES_TEST.with(|t| t.set(Some(on)));
    bytes(false);
    assert!(
        !list.gpu_title_copy(beside, a, BYTES, false),
        "a page the tracker holds: on the CPU"
    );
    bytes(true);
    assert!(
        !list.gpu_title_copy(into, a, BYTES, false),
        "into the tracker's bytes: on the CPU"
    );
    assert!(
        list.gpu_title_copy(beside, a, BYTES, false),
        "beside them on its page: on the GPU"
    );
    list.close();
    host.execute(&[&list]);
    assert_eq!(InPlace::read(beside), plus(0x9000), "the copy's bytes");
    let counts = take_gpu_copies();
    assert_eq!(
        [
            counts[CPU_TRACKED],
            counts[GPU_COPIED],
            counts[GPU_PAGE_SHARED]
        ],
        [2, 1, 1],
        "{counts:?}"
    );
    drop(tracked);
}
