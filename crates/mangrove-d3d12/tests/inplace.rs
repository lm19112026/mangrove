//! Title memory in place (`OpenExistingHeapFromAddress`, `memheap.rs`):
//! what the GPU reads of memory wrapped with no copy after the things
//! Mangrove and Wine do to that memory once it is wrapped. Only GPU copies
//! (blits) run here, no shaders, so nothing can spin on the GPU.
//!
//! `tools/macos/test-wine.sh -p mangrove-d3d12 --test inplace -- --nocapture`

#![cfg(windows)]

use windows::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Memory::*;
use windows::core::Interface;

const KIB: usize = 1 << 10;

/// Our device and what a copy needs, or `None` where Metal is not reachable.
struct Gpu {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    /// Signalled after each run, and the last value signalled.
    fence: ID3D12Fence,
    signalled: std::cell::Cell<u64>,
}

fn gpu() -> Option<Gpu> {
    let mut out = std::ptr::null_mut();
    // SAFETY: our own D3D12CreateDevice with a valid out-pointer.
    let hr = unsafe {
        mangrove_d3d12::D3D12CreateDevice(
            std::ptr::null_mut(),
            D3D_FEATURE_LEVEL_12_0,
            &ID3D12Device::IID,
            &mut out,
        )
    };
    if hr.is_err() || out.is_null() {
        eprintln!("no Metal device (winemetal not installed): skipped");
        return None;
    }
    // SAFETY: on success `out` is an ID3D12Device we own; plain creation.
    unsafe {
        let device = ID3D12Device::from_raw(out);
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .expect("a queue");
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .expect("an allocator");
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(
                0,
                D3D12_COMMAND_LIST_TYPE_DIRECT,
                &allocator,
                None::<&ID3D12PipelineState>,
            )
            .expect("a list");
        list.Close().expect("closed");
        let fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .expect("a fence");
        Some(Gpu {
            device,
            queue,
            allocator,
            list,
            fence,
            signalled: std::cell::Cell::new(0),
        })
    }
}

fn desc(len: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: len,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

impl Gpu {
    /// Runs `list` and waits for the GPU to finish it: submission is
    /// asynchronous (unless `MANGROVE_D3D12_SYNC=1`).
    fn run(&self, list: &ID3D12GraphicsCommandList) {
        let value = self.signalled.get() + 1;
        self.signalled.set(value);
        // SAFETY: a closed list of ours; no event: the call waits.
        unsafe {
            let list: ID3D12CommandList = list.cast().expect("a list");
            self.queue.ExecuteCommandLists(&[Some(list)]);
            self.queue.Signal(&self.fence, value).expect("signalled");
            self.fence
                .SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())
                .expect("waited");
            assert!(self.fence.GetCompletedValue() >= value, "the work is done");
        }
    }

    /// A mapped buffer of ours (upload memory), and its CPU address.
    fn mapped(&self, len: u64) -> (ID3D12Resource, *mut u32) {
        let mut r: Option<ID3D12Resource> = None;
        // SAFETY: plain creation and mapping.
        unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &desc(len),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut r,
                )
                .expect("a buffer");
            let r = r.expect("a buffer");
            let mut cpu = std::ptr::null_mut();
            r.Map(0, None, Some(&mut cpu)).expect("mapped");
            (r, cpu.cast())
        }
    }

    /// A buffer placed with no copy over `[at, at + len)` of our memory, as
    /// Mangrove's host makes one (`open_existing_heap_buffer`).
    fn in_place(&self, at: *mut u8, len: usize) -> ID3D12Resource {
        self.try_in_place(at, len).expect("a buffer placed in it")
    }

    fn try_in_place(&self, at: *mut u8, len: usize) -> Option<ID3D12Resource> {
        // SAFETY: the memory is committed and outlives the buffer.
        unsafe {
            let heap: ID3D12Heap = self
                .device
                .cast::<ID3D12Device3>()
                .expect("ID3D12Device3")
                .OpenExistingHeapFromAddress(at.cast())
                .expect("a heap over our memory");
            let mut r: Option<ID3D12Resource> = None;
            let made = self.device.CreatePlacedResource(
                &heap,
                0,
                &desc(len as u64),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut r,
            );
            if let Err(e) = made {
                eprintln!("no buffer placed over {at:p}+{len:#x}: {e}");
            }
            r
        }
    }

    /// Copies `len` bytes on the GPU; the queue runs it before returning.
    fn copy(&self, dst: &ID3D12Resource, dst_at: u64, src: &ID3D12Resource, src_at: u64, len: u64) {
        // SAFETY: plain recording into our closed list, run at once.
        unsafe {
            self.allocator.Reset().expect("reset");
            self.list.Reset(&self.allocator, None).expect("reset");
            self.list.CopyBufferRegion(dst, dst_at, src, src_at, len);
            self.list.Close().expect("closed");
        }
        self.run(&self.list);
    }

    /// The word the GPU reads at byte `at` of `buffer`.
    fn gpu_reads(&self, buffer: &ID3D12Resource, at: u64, out: &(ID3D12Resource, *mut u32)) -> u32 {
        // SAFETY: ours, mapped.
        unsafe { out.1.write_volatile(0xdead_0000) };
        self.copy(&out.0, 0, buffer, at, 4);
        // SAFETY: as above; the copy has run.
        unsafe { out.1.read_volatile() }
    }
}

fn write(at: *mut u8, offset: usize, word: u32) {
    // SAFETY: the callers' committed read-write memory.
    unsafe { at.add(offset).cast::<u32>().write_volatile(word) };
}

fn read(at: *mut u8, offset: usize) -> u32 {
    // SAFETY: the callers' committed memory.
    unsafe { at.add(offset).cast::<u32>().read_volatile() }
}

/// A wrapped range of `VirtualAlloc` memory stays the GPU's through what
/// Mangrove and Wine do to it: CPU writes before and after the wrap, page
/// protection cycles (Mangrove's guards), Wine's write watch
/// (`MEM_WRITE_WATCH`, which `XMemVirtualAlloc` asks for with fault tracking
/// on) and its reset, and GPU writes, which the CPU reads with no copy once
/// the queue has run them.
#[test]
fn wrapped_memory_follows_cpu_and_gpu_writes() {
    let Some(g) = gpu() else { return };
    let out = g.mapped(64 * KIB as u64);
    let len = 1024 * KIB;
    for watch in [false, true] {
        let kind = MEM_RESERVE
            | MEM_COMMIT
            | if watch {
                WRITE_WATCH
            } else {
                VIRTUAL_ALLOCATION_TYPE(0)
            };
        // SAFETY: a fresh allocation, freed below after the buffer goes.
        let at = unsafe { VirtualAlloc(None, len, kind, PAGE_READWRITE) }.cast::<u8>();
        assert!(!at.is_null());
        // Watched memory is read-only until written: written whole first,
        // as a buffer over read-only memory takes no GPU writes
        // ([`a_wrap_over_read_only_memory_takes_no_gpu_writes`]).
        if watch {
            for p in (0..len).step_by(4 * KIB) {
                write(at, p, 0);
            }
        }
        write(at, 0, 0x1111_0001);
        let buffer = g.in_place(at, len);
        let check = |what: &str, offset: usize, word: u32| {
            let seen = g.gpu_reads(&buffer, offset as u64, &out);
            assert_eq!(
                seen, word,
                "watch={watch} {what}: the GPU reads what the CPU wrote at +{offset:#x}"
            );
        };
        check("written before the wrap", 0, 0x1111_0001);
        write(at, 0x100, 0x2222_0002);
        check("written after the wrap", 0x100, 0x2222_0002);
        let mut old = PAGE_PROTECTION_FLAGS(0);
        // SAFETY: pages of our allocation.
        unsafe {
            VirtualProtect(at.add(64 * KIB).cast(), 64 * KIB, PAGE_READONLY, &mut old)
                .expect("guarded");
            VirtualProtect(at.add(64 * KIB).cast(), 64 * KIB, PAGE_READWRITE, &mut old)
                .expect("opened");
        }
        write(at, 64 * KIB + 8, 0x3333_0003);
        check("written after a guard cycle", 64 * KIB + 8, 0x3333_0003);
        if watch {
            let mut addresses = [std::ptr::null_mut(); 64];
            let (mut count, mut granularity) = (64usize, 0u32);
            // SAFETY: our watched allocation and room for 64 addresses.
            let r = unsafe {
                GetWriteWatch(
                    1,
                    at.cast(),
                    len,
                    Some(addresses.as_mut_ptr()),
                    Some(&mut count),
                    Some(&mut granularity),
                )
            };
            assert_eq!(r, 0, "GetWriteWatch");
            assert!(count >= 2, "the writes were watched");
            write(at, 0x200, 0x4444_0004);
            check("written after a write-watch reset", 0x200, 0x4444_0004);
        }
        // SAFETY: ours, mapped.
        unsafe { out.1.write_volatile(0x5555_0005) };
        g.copy(&buffer, 0x300, &out.0, 0, 4);
        assert_eq!(
            read(at, 0x300),
            0x5555_0005,
            "watch={watch}: the CPU reads what the GPU wrote"
        );
        drop(buffer);
        // SAFETY: the buffer over it went.
        unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE).expect("freed") };
    }
}

/// `MEM_WRITE_WATCH` (`windows` names it only for `VirtualAlloc2`).
const WRITE_WATCH: VIRTUAL_ALLOCATION_TYPE = VIRTUAL_ALLOCATION_TYPE(0x0020_0000);

/// What a wrap cannot follow: a buffer over memory keeps the pages it was
/// made over. After a decommit and a commit again (Wine maps fresh pages)
/// and after another page is mapped where a section view was, the CPU
/// reads the new page and the GPU, through the old buffer, the old one.
/// So Mangrove keeps in-place pages committed (`mangrove_gpu`'s
/// `title_memory_decommitting`) and puts title buffers on physical pages
/// in place over the section's own view, never over the title's views
/// (`mangrove_gpu::physical`).
#[test]
fn a_wrap_keeps_the_pages_it_was_made_over() {
    let Some(g) = gpu() else { return };
    let out = g.mapped(64 * KIB as u64);
    let page = 64 * KIB;
    // SAFETY: a fresh allocation, its pages decommitted and committed again.
    unsafe {
        let at =
            VirtualAlloc(None, 2 * page, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
        assert!(!at.is_null());
        let buffer = g.in_place(at, 2 * page);
        write(at, page, 0x6666_0001);
        assert_eq!(g.gpu_reads(&buffer, page as u64, &out), 0x6666_0001);
        VirtualFree(at.add(page).cast(), page, MEM_DECOMMIT).expect("decommitted");
        let again = VirtualAlloc(Some(at.add(page).cast()), page, MEM_COMMIT, PAGE_READWRITE);
        assert!(!again.is_null(), "committed again");
        write(at, page + 16, 0x6666_0002);
        let seen = g.gpu_reads(&buffer, page as u64 + 16, &out);
        eprintln!(
            "decommitted and committed again: the CPU wrote 0x66660002, the GPU reads {seen:#x}"
        );
        assert_ne!(
            seen, 0x6666_0002,
            "if Metal follows a decommit now, Mangrove need not keep the pages"
        );
        drop(buffer);
        VirtualFree(at.cast(), 0, MEM_RELEASE).expect("freed");
    }
    // SAFETY: a pagefile-backed section of two pages and views of it.
    unsafe {
        let section = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            None,
            PAGE_READWRITE,
            0,
            (2 * page) as u32,
            None,
        )
        .expect("a section");
        let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, page);
        let at = view.Value.cast::<u8>();
        assert!(!at.is_null());
        let whole = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * page)
            .Value
            .cast::<u8>();
        write(at, 0, 0xaaaa_0001);
        let buffer = g.in_place(at, page);
        assert_eq!(g.gpu_reads(&buffer, 0, &out), 0xaaaa_0001);
        // The section's second page, written through our own view, shown
        // where the first was.
        write(whole, page, 0xbbbb_0002);
        UnmapViewOfFile(view).expect("unmapped");
        let again = MapViewOfFileEx(
            section,
            FILE_MAP_WRITE,
            0,
            page as u32,
            page,
            Some(at.cast()),
        );
        if again.Value.cast::<u8>() == at {
            assert_eq!(
                read(at, 0),
                0xbbbb_0002,
                "the CPU reads the page mapped there now"
            );
            let seen = g.gpu_reads(&buffer, 0, &out);
            eprintln!("another page mapped there: the GPU through the old buffer reads {seen:#x}");
            assert_eq!(
                seen, 0xaaaa_0001,
                "the GPU reads the page the buffer was made over"
            );
            UnmapViewOfFile(again).expect("unmapped");
        } else {
            eprintln!("could not map again at {at:p}: that part skipped");
        }
        drop(buffer);
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: whole.cast(),
        })
        .expect("unmapped");
        CloseHandle(section).expect("closed");
    }
}

/// How `mangrove_gpu::physical` reads the title's physical pages in place:
/// one buffer over the runtime's own view of the whole section, while the
/// title's views show its pages elsewhere, in any order, and change. What
/// the CPU writes through a title view the GPU reads through the section's
/// buffer at that page's offset, and the other way round, before and after
/// the title view shows another page.
#[test]
fn a_section_read_through_a_buffer_over_its_own_view() {
    let Some(g) = gpu() else { return };
    let out = g.mapped(64 * KIB as u64);
    let page = 64 * KIB;
    // SAFETY: a pagefile-backed section of four pages and views of it.
    unsafe {
        let section = CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            None,
            PAGE_READWRITE,
            0,
            (4 * page) as u32,
            None,
        )
        .expect("a section");
        let whole = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 4 * page)
            .Value
            .cast::<u8>();
        assert!(!whole.is_null());
        let buffer = g.in_place(whole, 4 * page);
        // The title shows page 2 at `at`.
        let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, (2 * page) as u32, page);
        let at = view.Value.cast::<u8>();
        assert!(!at.is_null());
        write(at, 0x40, 0xc0de_0002);
        assert_eq!(
            g.gpu_reads(&buffer, (2 * page + 0x40) as u64, &out),
            0xc0de_0002,
            "a title write"
        );
        out.1.write_volatile(0xfeed_0002);
        g.copy(&buffer, (2 * page + 0x80) as u64, &out.0, 0, 4);
        assert_eq!(
            read(at, 0x80),
            0xfeed_0002,
            "a GPU write, read through the title's view"
        );
        // The title shows page 3 there now.
        UnmapViewOfFile(view).expect("unmapped");
        let again = MapViewOfFileEx(
            section,
            FILE_MAP_WRITE,
            0,
            (3 * page) as u32,
            page,
            Some(at.cast()),
        );
        if again.Value.cast::<u8>() == at {
            write(at, 0x40, 0xc0de_0003);
            assert_eq!(
                g.gpu_reads(&buffer, (3 * page + 0x40) as u64, &out),
                0xc0de_0003,
                "after the remap"
            );
            assert_eq!(
                g.gpu_reads(&buffer, (2 * page + 0x40) as u64, &out),
                0xc0de_0002,
                "page 2 kept"
            );
            UnmapViewOfFile(again).expect("unmapped");
        } else {
            eprintln!("could not map again at {at:p}: that part skipped");
        }
        drop(buffer);
        UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
            Value: whole.cast(),
        })
        .expect("unmapped");
        CloseHandle(section).expect("closed");
    }
}

/// A buffer over memory that is read-only when it is made takes no GPU
/// writes for as long as it lives, with no error: memory Wine write-watches
/// (read-only until written), or memory protected read-only then (Mangrove's
/// guards), even once writable again. The CPU's writes the GPU still reads.
/// With fault tracking on, `XMemVirtualAlloc` watched the title's GPU heap,
/// so nothing shaders wrote into it in place reached it; Mangrove now
/// leaves memory that goes in place unwatched and makes no buffer over
/// memory that is read-only (`mangrove_gpu::title_memory_in_place`).
/// With `MANGROVE_D3D12_WRITABLE_ALIAS=1` the buffer is made over a
/// writable alias of the pages (`alias`) and takes them all.
#[test]
fn a_wrap_over_read_only_memory_takes_no_gpu_writes() {
    let Some(g) = gpu() else { return };
    let alias = std::env::var("MANGROVE_D3D12_WRITABLE_ALIAS").is_ok_and(|v| v == "1");
    let out = g.mapped(64 * KIB as u64);
    let len = 256 * KIB;
    for (name, kind, written, read_only, takes) in [
        ("plain", VIRTUAL_ALLOCATION_TYPE(0), false, false, true),
        ("watched", WRITE_WATCH, false, false, false),
        (
            "watched, every page written",
            WRITE_WATCH,
            true,
            false,
            true,
        ),
        (
            "read-only when wrapped",
            VIRTUAL_ALLOCATION_TYPE(0),
            false,
            true,
            false,
        ),
    ] {
        // SAFETY: a fresh allocation, freed below after the buffer goes.
        let at =
            unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT | kind, PAGE_READWRITE) }
                .cast::<u8>();
        assert!(!at.is_null());
        if written {
            for p in (0..len).step_by(4 * KIB) {
                write(at, p, 1);
            }
        }
        let mut old = PAGE_PROTECTION_FLAGS(0);
        if read_only {
            // SAFETY: pages of our allocation.
            unsafe { VirtualProtect(at.cast(), len, PAGE_READONLY, &mut old).expect("read-only") };
        }
        let buffer = g.in_place(at, len);
        if read_only {
            // SAFETY: as above.
            unsafe { VirtualProtect(at.cast(), len, PAGE_READWRITE, &mut old).expect("writable") };
        }
        // SAFETY: ours, mapped.
        unsafe { out.1.write_volatile(0x5555_0005) };
        g.copy(&buffer, 0x2_0000, &out.0, 0, 4);
        let back = read(at, 0x2_0000);
        eprintln!("{name}: the GPU wrote 0x55550005, the CPU reads {back:#x}");
        assert_eq!(
            back == 0x5555_0005,
            takes || alias,
            "{name}: whether the GPU's write arrived"
        );
        write(at, 0x1000, 0x7777_0007);
        assert_eq!(
            g.gpu_reads(&buffer, 0x1000, &out),
            0x7777_0007,
            "{name}: a CPU write"
        );
        drop(buffer);
        // SAFETY: the buffer over it went.
        unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE).expect("freed") };
    }
}

/// A compute pipeline over a root SRV (`t0`) and a root UAV (`u0`), its
/// shader compiled by `D3DCompile` (mangrovemsc converts it).
fn root_view_pipeline(
    device: &ID3D12Device,
    source: &str,
) -> (ID3D12RootSignature, ID3D12PipelineState) {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let view = |kind, register| D3D12_ROOT_PARAMETER1 {
        ParameterType: kind,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                ShaderRegister: register,
                RegisterSpace: 0,
                Flags: D3D12_ROOT_DESCRIPTOR_FLAG_NONE,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let params = [
        view(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        view(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
    ];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            },
        },
    };
    // SAFETY: plain D3D12 calls; the source, descriptions and blobs outlive them.
    unsafe {
        let mut code: Option<ID3DBlob> = None;
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("inplace"),
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            None,
        )
        .expect("compiled");
        let code = code.expect("compiled");
        let mut blob: Option<ID3DBlob> = None;
        mangrove_d3d12::D3D12SerializeVersionedRootSignature(
            &desc,
            &mut blob,
            std::ptr::null_mut(),
        )
        .ok()
        .expect("a root signature");
        let blob = blob.expect("a root signature");
        let root: ID3D12RootSignature = device
            .CreateRootSignature(
                0,
                std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                ),
            )
            .expect("a root signature");
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.GetBufferPointer(),
                    BytecodeLength: code.GetBufferSize(),
                },
                ..Default::default()
            })
            .expect("a compute pipeline");
        (root, pso)
    }
}

/// What Mangrove's in-place title memory needs of a dispatch: a compute
/// shader reads, through a root view of a buffer over title memory, what
/// the CPU wrote there with no refresh, and writes through another; once
/// the fence after the list is reached, the CPU reads what it wrote there
/// with no copy back. Twice, so the second dispatch reads the CPU's new
/// words. One thread group of four threads, inside the buffer: nothing that
/// could fault or spin.
#[test]
fn a_dispatch_reads_and_writes_title_memory_in_place() {
    const ADD: &str = r#"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst.Store(id.x * 4, src.Load(id.x * 4) + 1); }
"#;
    let Some(g) = gpu() else { return };
    let len = 256 * KIB;
    // SAFETY: a fresh read-write allocation, as Mangrove leaves memory that
    // goes in place (not watched).
    let at =
        unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
    assert!(!at.is_null());
    let buffer = g.in_place(at, len);
    let (root, pso) = root_view_pipeline(&g.device, ADD);
    // SAFETY: a plain query of a live buffer.
    let base = unsafe { buffer.GetGPUVirtualAddress() };
    let (src, dst) = (0x1_0000usize, 0x3_0100usize);
    for round in 1..=2u32 {
        for k in 0..4 {
            write(at, src + 4 * k, round * 100 + k as u32);
            write(at, dst + 4 * k, 0);
        }
        // SAFETY: recording into our closed list, run at once; the views
        // lie inside the buffer.
        unsafe {
            g.allocator.Reset().expect("reset");
            g.list.Reset(&g.allocator, &pso).expect("reset");
            g.list.SetComputeRootSignature(&root);
            g.list
                .SetComputeRootShaderResourceView(0, base + src as u64);
            g.list
                .SetComputeRootUnorderedAccessView(1, base + dst as u64);
            g.list.Dispatch(1, 1, 1);
            g.list.Close().expect("closed");
        }
        g.run(&g.list);
        let got: Vec<u32> = (0..4).map(|k| read(at, dst + 4 * k)).collect();
        let want: Vec<u32> = (0..4).map(|k| round * 100 + k + 1).collect();
        assert_eq!(
            got, want,
            "round {round}: what the dispatch wrote, read by the CPU"
        );
    }
    drop(buffer);
    // SAFETY: the buffer over it went.
    unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE).expect("freed") };
}

/// A buffer placed further into memory a buffer of the same heap wrapped
/// already shares that Metal buffer at an offset: a copy and a typed view
/// of it count from its own first byte (Mangrove places them for views that
/// start off the elements of its in-place title memory). The view starts
/// 256 bytes in, where `typed_buffer` starts a typed view's texture-buffer
/// view (off it, the shader adds the entry's element offset only with the
/// converter's unaligned typed buffers on, `tables.rs`). One group of four
/// threads.
#[test]
fn a_buffer_placed_further_in_reads_its_own_bytes() {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    const TYPED: &str = r#"
Buffer<uint> src : register(t0);
RWByteAddressBuffer dst : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { dst.Store(id.x * 4, src[id.x]); }
"#;
    let Some(g) = gpu() else { return };
    let out = g.mapped(64 * KIB as u64);
    let len = 256 * KIB;
    let further = 0x2_3000usize;
    // SAFETY: a fresh read-write allocation, freed below.
    let at =
        unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
    assert!(!at.is_null());
    for k in 0..0x48 {
        write(at, further + 4 * k, 0xa000 + k as u32);
    }
    // SAFETY: plain D3D12 calls over our committed memory.
    let (whole, part) = unsafe {
        let heap: ID3D12Heap = g
            .device
            .cast::<ID3D12Device3>()
            .expect("ID3D12Device3")
            .OpenExistingHeapFromAddress(at.cast())
            .expect("a heap");
        let place = |offset: usize, width: usize| {
            let mut r: Option<ID3D12Resource> = None;
            g.device
                .CreatePlacedResource(
                    &heap,
                    offset as u64,
                    &desc(width as u64),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut r,
                )
                .expect("placed");
            r.expect("placed")
        };
        (place(0, len), place(further, len - further))
    };
    // A copy from its first byte.
    // SAFETY: plain GPU address queries.
    unsafe {
        assert_eq!(
            part.GetGPUVirtualAddress(),
            whole.GetGPUVirtualAddress() + further as u64
        )
    };
    assert_eq!(
        g.gpu_reads(&part, 4, &out),
        0xa001,
        "a copy counts from the placed buffer's start"
    );
    // A typed view from its first element.
    let params = [D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                NumDescriptorRanges: 2,
                pDescriptorRanges: [
                    D3D12_DESCRIPTOR_RANGE1 {
                        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                        NumDescriptors: 1,
                        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
                        ..Default::default()
                    },
                    D3D12_DESCRIPTOR_RANGE1 {
                        RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                        NumDescriptors: 1,
                        OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
                        ..Default::default()
                    },
                ]
                .as_ptr(),
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    // SAFETY: plain D3D12 calls; descriptions, blobs and ranges outlive them.
    unsafe {
        let ranges = [
            D3D12_DESCRIPTOR_RANGE1 {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
                ..Default::default()
            },
            D3D12_DESCRIPTOR_RANGE1 {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: 1,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
                ..Default::default()
            },
        ];
        let mut params = params;
        params[0].Anonymous.DescriptorTable.pDescriptorRanges = ranges.as_ptr();
        let rs = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                    NumParameters: 1,
                    pParameters: params.as_ptr(),
                    NumStaticSamplers: 0,
                    pStaticSamplers: std::ptr::null(),
                    Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
                },
            },
        };
        let mut blob: Option<ID3DBlob> = None;
        mangrove_d3d12::D3D12SerializeVersionedRootSignature(&rs, &mut blob, std::ptr::null_mut())
            .ok()
            .expect("a root signature");
        let blob = blob.expect("a root signature");
        let root: ID3D12RootSignature = g
            .device
            .CreateRootSignature(
                0,
                std::slice::from_raw_parts(
                    blob.GetBufferPointer().cast::<u8>(),
                    blob.GetBufferSize(),
                ),
            )
            .expect("a root signature");
        let mut code: Option<ID3DBlob> = None;
        D3DCompile(
            TYPED.as_ptr().cast(),
            TYPED.len(),
            windows::core::s!("typed"),
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            None,
        )
        .expect("compiled");
        let code = code.expect("compiled");
        let pso: ID3D12PipelineState = g
            .device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.GetBufferPointer(),
                    BytecodeLength: code.GetBufferSize(),
                },
                ..Default::default()
            })
            .expect("a pipeline");
        let heap: ID3D12DescriptorHeap = g
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .expect("a heap");
        let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr;
        let step = g
            .device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let typed = |r: &ID3D12Resource, first: u64| {
            g.device.CreateShaderResourceView(
                r,
                Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_R32_UINT,
                    ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Buffer: D3D12_BUFFER_SRV {
                            FirstElement: first,
                            NumElements: 4,
                            ..Default::default()
                        },
                    },
                }),
                D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu },
            )
        };
        typed(&part, 0x40);
        g.device.CreateUnorderedAccessView(
            &out.0,
            None,
            Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_UAV {
                        FirstElement: 0,
                        NumElements: 16,
                        Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                        ..Default::default()
                    },
                },
            }),
            D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu + step },
        );
        for k in 0..4 {
            out.1.add(k).write_volatile(0);
        }
        g.allocator.Reset().expect("reset");
        g.list.Reset(&g.allocator, &pso).expect("reset");
        g.list.SetComputeRootSignature(&root);
        g.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        g.list
            .SetComputeRootDescriptorTable(0, heap.GetGPUDescriptorHandleForHeapStart());
        g.list.Dispatch(1, 1, 1);
        g.list.Close().expect("closed");
        g.run(&g.list);
        let got: Vec<u32> = (0..4).map(|k| out.1.add(k).read_volatile()).collect();
        assert_eq!(
            got,
            [0xa040, 0xa041, 0xa042, 0xa043],
            "a typed view counts from the placed buffer's start"
        );
    }
    drop((whole, part));
    // SAFETY: the buffers over it went.
    unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE).expect("freed") };
}

/// A probe for guarding in-place memory (texture trackers over it): GPU
/// writes into wrapped plain memory while its pages are read-only (guarded
/// after the wrap, as Mangrove's guards would), and the CPU's writes after
/// the guard is opened again. Prints what arrived; asserts nothing about
/// the guarded write, only that the wrap keeps working afterwards.
#[test]
fn probe_gpu_writes_into_pages_guarded_after_the_wrap() {
    let Some(g) = gpu() else { return };
    let out = g.mapped(64 * KIB as u64);
    let len = 256 * KIB;
    // SAFETY: a fresh allocation, freed below after the buffer goes.
    let at =
        unsafe { VirtualAlloc(None, len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
    assert!(!at.is_null());
    let buffer = g.in_place(at, len);
    let mut old = PAGE_PROTECTION_FLAGS(0);
    // SAFETY: pages of our allocation.
    unsafe {
        VirtualProtect(at.add(64 * KIB).cast(), 64 * KIB, PAGE_READONLY, &mut old).expect("guarded")
    };
    // SAFETY: ours, mapped.
    unsafe { out.1.write_volatile(0x5555_0005) };
    g.copy(&buffer, (64 * KIB + 0x100) as u64, &out.0, 0, 4);
    let guarded = read(at, 64 * KIB + 0x100);
    eprintln!(
        "a GPU write into a page guarded after the wrap: the CPU reads {guarded:#x} (0x55550005 if it arrived)"
    );
    // SAFETY: as above.
    unsafe {
        VirtualProtect(at.add(64 * KIB).cast(), 64 * KIB, PAGE_READWRITE, &mut old).expect("opened")
    };
    // SAFETY: ours, mapped.
    unsafe { out.1.write_volatile(0x6666_0006) };
    g.copy(&buffer, (64 * KIB + 0x200) as u64, &out.0, 0, 4);
    let opened = read(at, 64 * KIB + 0x200);
    eprintln!(
        "a GPU write after the guard opened again: the CPU reads {opened:#x} (0x66660006 if it arrived)"
    );
    write(at, 64 * KIB + 0x300, 0x7777_0007);
    assert_eq!(
        g.gpu_reads(&buffer, (64 * KIB + 0x300) as u64, &out),
        0x7777_0007,
        "a CPU write after the cycle"
    );
    drop(buffer);
    // SAFETY: the buffer over it went.
    unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE).expect("freed") };
}
