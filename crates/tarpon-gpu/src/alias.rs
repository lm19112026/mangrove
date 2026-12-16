//! Zero-copy title buffers on Apple Silicon through D3DMetal (`mach_vm_remap`
//! aliasing, issue #204).
//!
//! D3DMetal refuses `OpenExistingHeapFromAddress*`, so Tarpon normally keeps
//! host copies of title buffers (`crate::shadow`) and copies pages back and
//! forth. On Apple Silicon (unified memory), D3DMetal's own mapped write-back
//! L0 buffers are backed by the same physical RAM. Under Wine + Rosetta 2, raw
//! `mach_msg2_trap` MIG calls (`mach_vm_remap` with `copy = FALSE`,
//! `VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE`) point the title's `VirtualAlloc`
//! virtual address range directly at the D3DMetal buffer's physical pages.
//!
//! On by default on Rosetta + D3DMetal (never WARP); `TARPON_ALIAS_BUFFERS=0`
//! keeps the host copies. The probe at start-up ([`supported`]) still falls
//! back to the copies where the remap does not work.

use std::sync::{Mutex, OnceLock};

use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

use crate::backend::HostMemory;
use crate::host::host;
use crate::watch::PAGE;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use windows::Win32::Graphics::Direct3D12::*;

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
    pub unsafe fn remap_shared(target: u64, src: u64, size: u64, flags: i32) -> Remapped {
        let _guard = REMAP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        // `TARPON_PROTECT_PROBE=2`: counts our Mach VM call in progress.
        let _probe = crate::protect_probe::mach();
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

#[cfg(not(target_arch = "x86_64"))]
mod mach {
    pub const VM_FLAGS_FIXED: i32 = 0;
    pub const VM_FLAGS_OVERWRITE: i32 = 0x4000;

    #[derive(Debug)]
    pub struct Remapped {
        pub msg: u32,
        pub kr: i32,
        pub address: u64,
    }

    pub fn task_self() -> u32 {
        0
    }

    pub unsafe fn remap_shared(_target: u64, _src: u64, _size: u64, _flags: i32) -> Remapped {
        Remapped {
            msg: 1,
            kr: -1,
            address: 0,
        }
    }
}

/// Minimum physical memory (20 GiB) required for aliasing to be enabled by default.
/// Below this (e.g. 8/16/18 GB Macs), pinned/wired aliased regions can trigger
/// Metal out-of-memory errors; `TARPON_ALIAS_BUFFERS=1` still opts in.
const DEFAULT_MIN_RAM_BYTES: u64 = 20 << 30;

/// The computer's memory, as Wine reports it (`ullTotalPhys`).
pub(crate) fn total_ram_bytes() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: `MEMORYSTATUSEX` is plain-old-data with `dwLength` initialized.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: `status` is valid and `dwLength` is set.
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 || status.ullTotalPhys == 0 {
        None
    } else {
        Some(status.ullTotalPhys)
    }
}

/// `asked`: `Some(on)` when `TARPON_ALIAS_BUFFERS` is set (`0` is off, any
/// other value on), `None` when it is not: then on only with >= 20 GiB RAM.
fn decide_enabled(asked: Option<bool>, rosetta: bool, warp: bool, total_ram: Option<u64>) -> bool {
    let default_on = total_ram.is_some_and(|ram| ram >= DEFAULT_MIN_RAM_BYTES);
    asked.unwrap_or(default_on) && rosetta && !warp
}

/// Whether title buffers are aliased on this host: Rosetta + D3DMetal,
/// on by default with >= 20 GiB RAM unless `TARPON_ALIAS_BUFFERS` overrides it.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let rosetta = crate::watch::rosetta();
        let warp = cfg!(feature = "diagnostics") && crate::switch::on("TARPON_D3D12_WARP");
        let asked = std::env::var_os("TARPON_ALIAS_BUFFERS")
            .map(|_| crate::switch::on("TARPON_ALIAS_BUFFERS"));
        let ram = total_ram_bytes();
        let on = decide_enabled(asked, rosetta, warp, ram);
        if asked.is_none() && rosetta && !warp && !on {
            tracing::info!(
                ram_gib = ram.map(|b| b / (1 << 30)),
                "zero-copy title buffer aliasing off by default below 20 GiB RAM (set TARPON_ALIAS_BUFFERS=1 to enable)"
            );
        }
        on
    })
}

/// Probes once whether `mach_vm_remap` onto a D3DMetal write-back L0 buffer
/// works and whether fresh buffers arrive zero-initialized.
/// D3DMetal places a buffer inside a larger one, at a 256-byte multiple, once
/// small buffers are alive: on an M1 Max nearly every 64 KiB to 64 MiB buffer
/// then came back mid-page. Remapping from there would share the pages around
/// the buffer and shift the title's bytes by that offset, so this takes `len`
/// bytes from a padded buffer's first byte on a 16 KiB (Apple Silicon page)
/// boundary, and says how far in that is.
fn shared_aligned(h: &crate::host::Host, len: usize) -> Option<(ID3D12Resource, *mut u8, usize)> {
    const ALIGN: usize = 16 << 10;
    let (buffer, mem) = h.shared_buffer((len + ALIGN) as u64)?;
    let skip = (mem as usize).next_multiple_of(ALIGN) - mem as usize;
    // SAFETY: `skip < ALIGN`, so `len` bytes from there are in the buffer.
    Some((buffer, unsafe { mem.add(skip) }, skip))
}

pub(crate) fn supported() -> Option<bool> {
    static PROBE: OnceLock<Option<bool>> = OnceLock::new();
    *PROBE.get_or_init(|| {
        let warp = cfg!(feature = "diagnostics") && crate::switch::on("TARPON_D3D12_WARP");
        if !crate::watch::rosetta() || warp || mach::task_self() == 0 {
            return None;
        }
        let h = host()?;
        let (buffer, gpu_mem, _) = shared_aligned(h, PAGE)?;
        // SAFETY: `gpu_mem` is our `PAGE`-byte mapped buffer.
        let zeroed = unsafe {
            gpu_mem.cast::<u64>().read_volatile() == 0
                && gpu_mem.add(PAGE - 8).cast::<u64>().read_volatile() == 0
        };
        // SAFETY: standalone `PAGE`-byte allocation freed below.
        let title = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                PAGE,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        if title.is_null() {
            return None;
        }
        // SAFETY: `title` and `gpu_mem` are both page-aligned and `PAGE` bytes.
        let r = unsafe {
            mach::remap_shared(
                title as u64,
                gpu_mem as u64,
                PAGE as u64,
                mach::VM_FLAGS_FIXED | mach::VM_FLAGS_OVERWRITE,
            )
        };
        let ok = if r.msg == 0 && r.kr == 0 && r.address == title as u64 {
            // SAFETY: both pointers point to the same `PAGE` of RAM.
            unsafe {
                title.add(128).write_volatile(0x5a);
                let seen_gpu = gpu_mem.add(128).read_volatile() == 0x5a;
                gpu_mem.add(256).write_volatile(0xa5);
                let seen_title = title.add(256).read_volatile() == 0xa5;
                seen_gpu && seen_title
            }
        } else {
            false
        };
        // SAFETY: `title` was allocated with `VirtualAlloc`.
        unsafe { VirtualFree(title.cast(), 0, MEM_RELEASE) };
        drop(buffer);
        if ok {
            tracing::info!(
                zeroed,
                "zero-copy title buffer aliasing active (mach_vm_remap)"
            );
            Some(zeroed)
        } else {
            tracing::warn!(
                ?r,
                "mach_vm_remap aliasing probe failed; falling back to shadow copies"
            );
            None
        }
    })
}

/// CPU-visible backing for XMem physical pages. The placed buffer keeps a
/// CPU mapping of the heap from which reserved resources can take tiles.
pub struct PhysicalHeap {
    backing: ID3D12Resource,
    // A placed buffer must keep its heap alive.
    pub(crate) _heap: ID3D12Heap,
    address: usize,
    len: usize,
}

impl PhysicalHeap {
    pub(crate) fn new(device: &ID3D12Device, len: usize) -> windows::core::Result<Self> {
        // Tests: heaps are wired whole once resident (#1013, spike A3), and
        // a test process that kept 60 GB of them alive froze the Mac: past
        // [`TEST_HEAP_LIMIT`] alive, no more are made, and the test asking
        // fails.
        #[cfg(test)]
        if HEAP_BYTES.load(std::sync::atomic::Ordering::Relaxed) + len as u64 > TEST_HEAP_LIMIT {
            eprintln!(
                "test heap limit: {} MB of CPU-visible heaps alive, {len} bytes more asked; refused",
                HEAP_BYTES.load(std::sync::atomic::Ordering::Relaxed) >> 20
            );
            return Err(windows::core::Error::from(
                windows::Win32::Foundation::E_OUTOFMEMORY,
            ));
        }
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: len as u64,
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
        let buffer = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: len as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            // Shaders write title buffers read through it in place
            // (`TARPON_PHYSICAL_RUNS`).
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut heap = None;
        let mut backing = None;
        let mut address = std::ptr::null_mut();
        // SAFETY: plain D3D12 creation with output slots on this stack.
        let (heap, backing) = unsafe {
            device.CreateHeap(&desc, &mut heap)?;
            let heap: ID3D12Heap = heap.ok_or_else(windows::core::Error::empty)?;
            crate::mem_census::made("aliased title heap", desc.SizeInBytes);
            device.CreatePlacedResource(
                &heap,
                0,
                &buffer,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut backing,
            )?;
            let backing: ID3D12Resource = backing.ok_or_else(windows::core::Error::empty)?;
            backing.Map(0, None, Some(&mut address))?;
            (heap, backing)
        };
        if address.is_null() {
            return Err(windows::core::Error::empty());
        }
        HEAP_BYTES.fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(Self {
            backing,
            _heap: heap,
            address: address as usize,
            len,
        })
    }

    /// The CPU view, valid for the lifetime of this heap.
    pub fn cpu_address(&self) -> usize {
        self.address
    }

    /// Its bytes.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Replaces a Windows file view with the corresponding heap pages.
    ///
    /// # Safety
    /// The caller owns the destination view and keeps this heap alive as
    /// long as the view is mapped.
    pub unsafe fn alias_view(&self, at: usize, offset: usize, len: usize) -> bool {
        if at == 0
            || len == 0
            || [at, offset, len].iter().any(|n| !n.is_multiple_of(PAGE))
            || offset.checked_add(len).is_none_or(|end| end > self.len)
        {
            return false;
        }
        // SAFETY: the caller owns the view; the source range is in the
        // live placed buffer and checked above.
        let remap = unsafe {
            mach::remap_shared(
                at as u64,
                (self.address + offset) as u64,
                len as u64,
                mach::VM_FLAGS_FIXED | mach::VM_FLAGS_OVERWRITE,
            )
        };
        remap.msg == 0 && remap.kr == 0 && remap.address == at as u64
    }
}

/// Maps `[src, src + len)` of this process at `at` as well, in place of
/// what `at` showed (`mach_vm_remap`, the pages shared): direct title
/// memory (`crate::direct`). Whether it did.
///
/// # Safety
/// The caller owns `[at, at + len)`; both ranges are page aligned and
/// `[src, src + len)` is mapped.
pub(crate) unsafe fn remap(at: usize, src: usize, len: usize) -> bool {
    // SAFETY: by the caller.
    let r = unsafe {
        mach::remap_shared(
            at as u64,
            src as u64,
            len as u64,
            mach::VM_FLAGS_FIXED | mach::VM_FLAGS_OVERWRITE,
        )
    };
    r.msg == 0 && r.kr == 0 && r.address == at as u64
}

/// Tests: the most bytes of [`PhysicalHeap`]s alive at once.
#[cfg(test)]
pub(crate) const TEST_HEAP_LIMIT: u64 = 8 << 30;

/// Bytes of [`PhysicalHeap`]s alive: GPU memory that is wired whole once
/// resident (#1013, spike A3), for the frame report and direct memory's
/// budget (`crate::direct`).
pub(crate) static HEAP_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl Drop for PhysicalHeap {
    fn drop(&mut self) {
        HEAP_BYTES.fetch_sub(self.len as u64, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: unmapped once, while the placed buffer still owns the view.
        unsafe { self.backing.Unmap(0, None) };
    }
}

/// Whether the title's physical pages are GPU memory
/// (`TARPON_PHYSICAL_TILES=1`, off by default; Rosetta and D3DMetal only):
/// each section of them is a CPU-visible heap, its title views remapped
/// onto it ([`PhysicalHeap::alias_view`]), and host copies of title buffers
/// on those pages read them in place (`crate::tiled`).
pub fn physical_tiles() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_PHYSICAL_TILES.with(std::cell::Cell::get) {
        return on && supported().is_some();
    }
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = crate::switch::on("TARPON_PHYSICAL_TILES") && supported().is_some();
        if on {
            tracing::info!(
                "the title's physical pages are GPU memory, read in place (TARPON_PHYSICAL_TILES=1)"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// [`physical_tiles`] on this test's thread.
    pub(crate) static TEST_PHYSICAL_TILES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// One 64 KiB tile of a [`PhysicalHeap`]: a host copy's reserved buffer maps
/// it (`crate::tiled`), holding the heap while it does.
#[derive(Clone)]
pub struct Tile {
    pub(crate) heap: ID3D12Heap,
    pub(crate) index: u32,
    /// The heap's placed buffer, whose byte `index * PAGE` is the tile's.
    pub(crate) backing: ID3D12Resource,
}

impl Tile {
    /// Its 64 KiB tile in its heap.
    pub fn index(&self) -> u32 {
        self.index
    }
}

impl PhysicalHeap {
    /// The tile at byte `offset` of the heap.
    pub fn tile(&self, offset: usize) -> Option<Tile> {
        (offset.is_multiple_of(PAGE) && offset < self.len).then(|| Tile {
            heap: self._heap.clone(),
            index: (offset / PAGE) as u32,
            backing: self.backing.clone(),
        })
    }
}

/// CPU-visible GPU memory for a section of the title's physical pages, of
/// `len` bytes ([`physical_tiles`], or direct title memory: every section is
/// a heap the arena maps, `crate::direct`); none when off or not made.
pub fn physical_heap(len: usize) -> Option<PhysicalHeap> {
    if !(physical_tiles() || crate::direct::enabled())
        || len == 0
        || !len.is_multiple_of(PAGE)
        || (crate::direct::enabled() && !crate::direct::heap_room(len))
    {
        return None;
    }
    let host = host()?;
    match PhysicalHeap::new(&host.device, len) {
        Ok(heap) => Some(heap),
        Err(error) => {
            tracing::warn!(len, %error, "physical tile heap unavailable; using a file section");
            None
        }
    }
}

/// Why the runtime did not alias memory it committed for the title
/// ([`note_unaliased`]): the frame report counts the bytes by reason, so a
/// run shows which memory host copies are refreshed from.
#[derive(Clone, Copy, Debug)]
pub enum Unaliased {
    /// Aliasing is off on this host.
    Off,
    /// Not read-write memory (write-combined, read-only, no access).
    Protection,
    /// A placeholder, for physical pages mapped later.
    Placeholder,
    /// Not whole 64 KiB pages.
    Unaligned,
    /// The remap itself failed or overlapped an alias.
    Failed,
}

const UNALIASED_REASONS: [&str; 5] = [
    "aliasing off",
    "protection",
    "placeholder",
    "not whole pages",
    "remap failed",
];

/// Bytes committed for the title and not aliased, by [`Unaliased`], since
/// the last frame report, and over the run.
static UNALIASED: [std::sync::atomic::AtomicU64; 10] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// The runtime committed `len` bytes for the title without aliasing them.
pub fn note_unaliased(len: usize, why: Unaliased) {
    use std::sync::atomic::Ordering::Relaxed;
    UNALIASED[why as usize].fetch_add(len as u64, Relaxed);
    UNALIASED[5 + why as usize].fetch_add(len as u64, Relaxed);
}

/// The frame report's line: what was committed and not aliased, by reason,
/// over the run (MB), and how much of it since the last report.
pub(crate) fn log_unaliased() {
    use std::sync::atomic::Ordering::Relaxed;
    let now: Vec<u64> = (0..5).map(|i| UNALIASED[i].swap(0, Relaxed)).collect();
    let run: Vec<u64> = (5..10).map(|i| UNALIASED[i].load(Relaxed)).collect();
    if run.iter().all(|&b| b == 0) {
        return;
    }
    let parts: Vec<String> = UNALIASED_REASONS
        .iter()
        .zip(run.iter().zip(&now))
        .filter(|(_, (run, _))| **run != 0)
        .map(|(why, (run, now))| {
            format!(
                "{why} {:.0} MB (+{:.0})",
                *run as f64 / 1e6,
                *now as f64 / 1e6
            )
        })
        .collect();
    tracing::info!(
        "title memory committed without zero-copy aliasing, over the run: {}",
        parts.join(", ")
    );
}

/// A second mapping of title pages (`mach_vm_remap` shares them), so they
/// stay reachable after the title's own range is remapped elsewhere. Freed
/// on drop, with the pages if nothing else maps them any more.
struct KeptPages {
    at: usize,
}

impl KeptPages {
    fn new(base: usize, len: usize) -> Option<Self> {
        // SAFETY: a fresh reservation, released on drop.
        let at = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        if at == 0 {
            return None;
        }
        let kept = KeptPages { at };
        // SAFETY: `at` is our `len`-byte allocation; `base` is committed.
        let r = unsafe {
            mach::remap_shared(
                at as u64,
                base as u64,
                len as u64,
                mach::VM_FLAGS_FIXED | mach::VM_FLAGS_OVERWRITE,
            )
        };
        (r.msg == 0 && r.kr == 0 && r.address == at as u64).then_some(kept)
    }
}

impl Drop for KeptPages {
    fn drop(&mut self) {
        // SAFETY: our allocation; only this second mapping goes.
        unsafe { VirtualFree(self.at as *mut _, 0, MEM_RELEASE) };
    }
}

/// The bytes of `x` that are not zero, as a mask of whole bytes.
fn nonzero_bytes(x: u64) -> u64 {
    (0..8)
        .filter(|b| (x >> (b * 8)) & 0xff != 0)
        .fold(0, |m, b| m | 0xff << (b * 8))
}

/// After a remap: the bytes the title wrote to its old pages (`old`) after
/// `snap` was taken from them go into `live`, the memory it now writes,
/// unless `live` changed that byte since (a newer write). Word by word with
/// a compare-and-swap, as the title keeps writing `live`. Returns the words
/// changed.
///
/// # Safety
/// `old` and `live` hold `snap.len()` bytes, a multiple of 8; `live` is
/// 8-byte aligned.
unsafe fn carry_over_lost_writes(old: *const u8, snap: &[u8], live: *mut u8) -> usize {
    use std::sync::atomic::{
        AtomicU64,
        Ordering::{AcqRel, Acquire},
    };
    let mut carried = 0;
    for (i, s) in snap.as_chunks::<8>().0.iter().enumerate() {
        let s = u64::from_ne_bytes(*s);
        // SAFETY: word `i` of `old`.
        let t = unsafe { old.cast::<u64>().add(i).read_unaligned() };
        if t == s {
            continue;
        }
        // SAFETY: word `i` of `live`, aligned; others write it only atomically
        // or as plain stores, which the compare-and-swap sees.
        let at = unsafe { &*live.cast::<AtomicU64>().add(i) };
        let mut g = at.load(Acquire);
        loop {
            let take = nonzero_bytes(t ^ s) & !nonzero_bytes(g ^ s);
            if take == 0 {
                break;
            }
            match at.compare_exchange_weak(g, (g & !take) | (t & take), AcqRel, Acquire) {
                Ok(_) => {
                    carried += 1;
                    break;
                }
                Err(now) => g = now,
            }
        }
    }
    carried
}

/// Creates a zero-copy title buffer by remapping `[base, base + len)` onto a
/// D3DMetal write-back L0 buffer (`mach_vm_remap`). Refuses regions that
/// already share physical pages with another view (`watch::aliased`) so
/// remapping never breaks CPU aliasing.
///
/// # Safety
/// `[base, base + len)` must be committed, page-aligned, owned by the caller,
/// and stay mapped while the returned buffer lives.
pub(crate) unsafe fn remap_title_buffer(
    h: &crate::host::Host,
    base: usize,
    len: usize,
    preserve_contents: bool,
) -> Option<crate::backend::TitleBuffer<ID3D12Resource, crate::host::HostResidency>> {
    let zeroed = supported()?;
    if base == 0 || len < PAGE || !base.is_multiple_of(PAGE) || !len.is_multiple_of(PAGE) {
        return None;
    }
    if crate::watch::aliased(base, len) {
        return None;
    }
    let (buffer, gpu_mem, skip) = shared_aligned(h, len)?;
    // Memory the title already uses (a loose window) is written by its other
    // threads while it moves: a write between the copy and the remap would
    // land in the old pages, which the remap drops. They stay mapped at
    // `kept` until what they took after the snapshot went over.
    let kept = if preserve_contents {
        Some(KeptPages::new(base, len)?)
    } else {
        None
    };
    let snap = kept.as_ref().map(|_| {
        // SAFETY: `base` is a committed `len`-byte mapping.
        unsafe { std::slice::from_raw_parts(base as *const u8, len) }.to_vec()
    });
    // SAFETY: `base` and `gpu_mem` are `len`-byte owned mappings.
    unsafe {
        if let Some(snap) = &snap {
            std::ptr::copy_nonoverlapping(snap.as_ptr(), gpu_mem, len);
        } else if !zeroed {
            std::ptr::write_bytes(gpu_mem, 0, len);
        }
        let r = mach::remap_shared(
            base as u64,
            gpu_mem as u64,
            len as u64,
            mach::VM_FLAGS_FIXED | mach::VM_FLAGS_OVERWRITE,
        );
        if r.msg != 0 || r.kr != 0 || r.address != base as u64 {
            tracing::warn!(
                base = format_args!("{base:#x}"),
                len,
                ?r,
                "mach_vm_remap failed; keeping plain memory"
            );
            return None;
        }
        if let (Some(kept), Some(snap)) = (&kept, &snap) {
            let carried = carry_over_lost_writes(kept.at as *const u8, snap, gpu_mem);
            if carried > 0 {
                tracing::debug!(
                    base = format_args!("{base:#x}"),
                    len,
                    carried,
                    "title writes made while the memory moved carried over"
                );
            }
        }
    }
    // SAFETY: `buffer` is alive.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() } + skip as u64;
    Some(crate::backend::TitleBuffer {
        buffer,
        cpu: gpu_mem,
        offset: skip as u64,
        gpu,
        residency: crate::host::HostResidency::default(),
    })
}

/// Aliases `[base, base + len)` onto a zero-copy host buffer (or reuses an
/// existing canonical buffer when `[base, base + len)` maps the same physical
/// pages).
pub fn alias_region(base: usize, len: usize, preserve_contents: bool) -> bool {
    static LOCK: Mutex<()> = Mutex::new(());
    if base == 0 || len < PAGE || !base.is_multiple_of(PAGE) || !len.is_multiple_of(PAGE) {
        return false;
    }
    let Some(end) = base.checked_add(len) else {
        return false;
    };
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if crate::shadow::has_aliased_overlap(base as u64, end as u64) {
        return false;
    }
    match crate::shadow::canonical_aliased(base as u64, len as u64) {
        crate::shadow::CanonicalAlias::Reuse(canonical, canonical_start) => {
            let shadow = crate::shadow::Shadow::new_aliased_view(
                &canonical,
                base as u64,
                canonical_start,
                len as u64,
            );
            crate::shadow::register_aliased(shadow);
            tracing::debug!(
                base = format_args!("{base:#x}"),
                canonical = format_args!("{canonical_start:#x}"),
                len,
                "aliased title view reusing canonical GPU buffer"
            );
            return true;
        }
        crate::shadow::CanonicalAlias::Conflict => {
            tracing::debug!(
                base = format_args!("{base:#x}"),
                len,
                "refusing second GPU buffer over partially aliased physical pages"
            );
            return false;
        }
        crate::shadow::CanonicalAlias::None => {}
    }
    let Some(h) = host() else {
        return false;
    };
    // SAFETY: `base..end` is page-aligned, committed, and owned by the caller.
    let Some(tb) = (unsafe { h.title_buffer(base, len, preserve_contents) }) else {
        return false;
    };
    crate::host::name(&tb.buffer, || {
        format!("aliased title buffer {base:#x}+{len:#x}")
    });
    let shadow = crate::shadow::Shadow::new_in_place(tb, base as u64, len as u64);
    crate::shadow::register_aliased(shadow);
    if len >= 16 << 20 {
        tracing::info!(
            base = format_args!("{base:#x}"),
            len,
            "large title buffer aliased zero-copy"
        );
    } else {
        tracing::debug!(
            base = format_args!("{base:#x}"),
            len,
            "title buffer aliased zero-copy"
        );
    }
    true
}

/// Removes an aliased region registered at `base`.
pub fn unalias_region(base: usize) -> bool {
    crate::shadow::unregister_aliased(base as u64)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_POINTERS, RemoveVectoredExceptionHandler,
    };
    use windows_sys::Win32::System::Memory::{
        MEMORY_BASIC_INFORMATION, PAGE_READONLY, VirtualProtect, VirtualQuery,
    };

    struct AliasedAlloc {
        ptr: *mut u8,
        len: usize,
        aliased: bool,
    }

    impl AliasedAlloc {
        fn new(len: usize, init: Option<&dyn Fn(*mut u8)>, preserve: bool) -> Self {
            // SAFETY: allocating `len` bytes of RW memory for the test.
            let ptr = unsafe {
                VirtualAlloc(
                    std::ptr::null(),
                    len,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
            }
            .cast::<u8>();
            assert!(!ptr.is_null());
            if let Some(f) = init {
                f(ptr);
            }
            let aliased = alias_region(ptr as usize, len, preserve);
            assert!(aliased, "alias_region failed");
            Self { ptr, len, aliased }
        }
    }

    impl Drop for AliasedAlloc {
        fn drop(&mut self) {
            if self.aliased {
                unalias_region(self.ptr as usize);
            }
            // As the runtime does when the title unmaps memory: the guards
            // let go of its pages. A tracker some test or copy still holds
            // left them in the guard set otherwise, and a test running at
            // the same time that was given the address had them skipped as
            // guarded already, so they stayed writable (#31:
            // `takes_guard_one_view_per_call` after
            // `aliased_gpu_writes_notify_overlapping_texture_tracker`).
            crate::watch::title_memory_remapped(self.ptr as usize, self.len);
            // SAFETY: `self.ptr` was allocated by `VirtualAlloc`.
            unsafe { VirtualFree(self.ptr.cast(), 0, MEM_RELEASE) };
        }
    }

    fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..Default::default()
        }
    }

    fn committed(
        device: &ID3D12Device,
        heap_type: D3D12_HEAP_TYPE,
        size: u64,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let props = D3D12_HEAP_PROPERTIES {
            Type: heap_type,
            ..Default::default()
        };
        let mut res = None;
        // SAFETY: valid committed buffer description.
        unsafe {
            device
                .CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &buffer_desc(size),
                    state,
                    None,
                    &mut res,
                )
                .unwrap();
        }
        res.unwrap()
    }

    fn run_copy(device: &ID3D12Device, f: impl FnOnce(&ID3D12GraphicsCommandList)) {
        // SAFETY: standalone queue/list/fence for test verification.
        unsafe {
            let queue: ID3D12CommandQueue = device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .unwrap();
            let alloc: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                .unwrap();
            f(&list);
            list.Close().unwrap();
            let cmd: ID3D12CommandList = windows::core::Interface::cast(&list).unwrap();
            queue.ExecuteCommandLists(&[Some(cmd)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            queue.Signal(&fence, 1).unwrap();
            if fence.GetCompletedValue() < 1 {
                fence.SetEventOnCompletion(1, event).unwrap();
                WaitForSingleObject(event, 5000);
            }
            let _ = windows::Win32::Foundation::CloseHandle(event);
        }
    }

    fn gpu_read(device: &ID3D12Device, src: &ID3D12Resource, offset: u64, len: usize) -> Vec<u8> {
        let back = committed(
            device,
            D3D12_HEAP_TYPE_READBACK,
            len as u64,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        // SAFETY: `back` and `src` are valid buffers of sufficient size.
        run_copy(device, |l| unsafe {
            l.CopyBufferRegion(&back, 0, src, offset, len as u64)
        });
        let mut out = vec![0u8; len];
        // SAFETY: `back` is a readback buffer of `len` bytes.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            back.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::copy_nonoverlapping(ptr.cast::<u8>(), out.as_mut_ptr(), len);
            back.Unmap(0, None);
        }
        out
    }

    pub(crate) fn gpu_write(
        device: &ID3D12Device,
        dst: &ID3D12Resource,
        offset: u64,
        bytes: &[u8],
    ) {
        let up = committed(
            device,
            D3D12_HEAP_TYPE_UPLOAD,
            bytes.len() as u64,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        // SAFETY: `up` is an upload buffer of `bytes.len()` bytes.
        unsafe {
            let mut ptr = std::ptr::null_mut();
            up.Map(0, None, Some(&mut ptr)).unwrap();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
            up.Unmap(0, None);
        }
        // SAFETY: `dst` and `up` are valid buffers of sufficient size.
        run_copy(device, |l| unsafe {
            l.CopyBufferRegion(dst, offset, &up, 0, bytes.len() as u64)
        });
    }

    #[test]
    fn switch_respects_rosetta_and_warp() {
        assert!(!decide_enabled(Some(false), true, false, Some(32 << 30)));
        assert!(!decide_enabled(Some(true), false, false, Some(32 << 30)));
        assert!(!decide_enabled(Some(true), true, true, Some(32 << 30)));
        assert!(decide_enabled(Some(true), true, false, Some(32 << 30)));
        assert!(decide_enabled(Some(true), true, false, Some(16 << 30)));
    }

    #[test]
    fn unset_is_on_under_rosetta_only() {
        assert!(decide_enabled(None, true, false, Some(24 << 30)));
        assert!(!decide_enabled(None, false, false, Some(24 << 30)));
        assert!(!decide_enabled(None, true, true, Some(24 << 30)));
    }

    #[test]
    fn unset_requires_at_least_20_gib_ram() {
        assert!(!decide_enabled(None, true, false, None));
        assert!(!decide_enabled(None, true, false, Some(8 << 30)));
        assert!(!decide_enabled(None, true, false, Some(16 << 30)));
        assert!(!decide_enabled(None, true, false, Some(18 << 30)));
        assert!(decide_enabled(None, true, false, Some(20 << 30)));
        assert!(decide_enabled(None, true, false, Some(32 << 30)));
        assert!(total_ram_bytes().is_some());
    }

    #[test]
    fn aliased_buffer_is_coherent_with_gpu_copies() {
        if !crate::watch::rosetta() {
            return;
        }
        let Some(h) = host() else {
            return;
        };
        let len = 4 * PAGE;
        let alloc = AliasedAlloc::new(
            len,
            Some(&|p| {
                for i in (0..len).step_by(4096) {
                    // SAFETY: `p` has `len` bytes.
                    unsafe { p.add(i).write((i >> 12) as u8) };
                }
            }),
            true,
        );
        // Initial contents survived remap.
        for i in (0..len).step_by(4096) {
            // SAFETY: `alloc.ptr` has `len` bytes.
            assert_eq!(unsafe { alloc.ptr.add(i).read_volatile() }, (i >> 12) as u8);
        }

        let shadow = crate::shadow::find(alloc.ptr as u64, len as u64).expect("aliased shadow");
        assert!(shadow.is_aliased());
        assert!(shadow.clean());
        assert_eq!(shadow.update(alloc.ptr as usize, len), 0);
        assert_eq!(shadow.copy_back(alloc.ptr as usize, len), 0);

        for round in 0..8u8 {
            let off = len - 2 * PAGE;
            for i in 0..PAGE {
                let b = (i as u8).wrapping_mul(31) ^ round;
                // SAFETY: inside `alloc`.
                unsafe { alloc.ptr.add(off + i).write_volatile(b) };
            }
            let got = gpu_read(
                &h.device,
                &shadow.buffer,
                shadow.offset(alloc.ptr as u64 + off as u64),
                PAGE,
            );
            for (i, &b) in got.iter().enumerate() {
                assert_eq!(b, (i as u8).wrapping_mul(31) ^ round);
            }

            let new: Vec<u8> = (0..PAGE).map(|i| (i as u8) ^ round ^ 0xc3).collect();
            gpu_write(
                &h.device,
                &shadow.buffer,
                shadow.offset((alloc.ptr as usize + len - PAGE) as u64),
                &new,
            );
            // SAFETY: inside `alloc`.
            let cpu = unsafe { std::slice::from_raw_parts(alloc.ptr.add(len - PAGE), PAGE) };
            assert_eq!(cpu, &new[..]);
        }
        // SAFETY: querying device health.
        assert!(unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn aliased_gpu_writes_notify_overlapping_texture_tracker() {
        if !crate::watch::rosetta() || !crate::watch::fault_tracking() {
            return;
        }
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let len = 2 * PAGE;
        // SAFETY: allocating `len` bytes with `MEM_WRITE_WATCH` for tracker test.
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!ptr.is_null());
        assert!(alias_region(ptr as usize, len, false));
        let alloc = AliasedAlloc {
            ptr,
            len,
            aliased: true,
        };
        let shadow = crate::shadow::find(alloc.ptr as u64, len as u64).expect("aliased shadow");
        let base = alloc.ptr as usize;

        let tex = crate::watch::track(base, len, false).expect("texture tracker");
        let _ = tex.take(base, base + len);
        assert!(tex.clean());

        assert_eq!(shadow.copy_back(base, PAGE), 0);
        assert!(tex.changed(base / PAGE));
        assert!(!tex.changed((base + PAGE) / PAGE));

        let _ = tex.take(base, base + len);
        assert!(tex.clean());
        assert_eq!(shadow.copy_back_marked(&[base + PAGE]), 0);
        assert!(!tex.changed(base / PAGE));
        assert!(tex.changed((base + PAGE) / PAGE));

        let _ = tex.take(base, base + len);
        assert_eq!(shadow.copy_back_page(base), 0);
        assert!(tex.changed(base / PAGE));
    }

    #[test]
    fn aliased_shadow_refreshes_widened_rgb32_view() {
        if !crate::watch::rosetta() {
            return;
        }
        let len = PAGE;
        let alloc = AliasedAlloc::new(len, None, false);
        let shadow = crate::shadow::find(alloc.ptr as u64, len as u64).expect("aliased shadow");
        let widened = shadow
            .widened(alloc.ptr as u64, 48, 0x3f80_0000)
            .expect("widened view");
        assert!(!shadow.clean());

        let words = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        // SAFETY: writing 48 bytes at the start of `alloc.ptr`.
        unsafe {
            std::ptr::copy_nonoverlapping(words.as_ptr(), alloc.ptr.cast::<u32>(), words.len());
        }
        assert_eq!(shadow.update(alloc.ptr as usize, 48), 0);
        assert_eq!(
            widened.read_host(16),
            vec![
                1,
                2,
                3,
                0x3f80_0000,
                4,
                5,
                6,
                0x3f80_0000,
                7,
                8,
                9,
                0x3f80_0000,
                10,
                11,
                12,
                0x3f80_0000,
            ]
        );
    }

    /// With small buffers alive, D3DMetal hands out bigger ones mid-page;
    /// the title's bytes must still be where the GPU reads them.
    #[test]
    fn aliasing_holds_when_d3dmetal_places_the_buffer_mid_page() {
        if !crate::watch::rosetta() {
            return;
        }
        let Some(h) = host() else {
            return;
        };
        let _small: Vec<_> = (0..8)
            .map(|i| h.shared_buffer(256 << (i % 5)).unwrap())
            .collect();
        let len = 2 * PAGE;
        let init = |p: *mut u8| {
            // SAFETY: `p` has `len` bytes.
            unsafe { p.add(PAGE + 8).write(0x3c) }
        };
        let alloc = AliasedAlloc::new(len, Some(&init), true);
        let shadow = crate::shadow::find(alloc.ptr as u64, len as u64).expect("aliased shadow");
        // SAFETY: `alloc.ptr` has `len` bytes.
        unsafe {
            assert_eq!(alloc.ptr.add(PAGE + 8).read_volatile(), 0x3c);
            alloc.ptr.add(len - 1).write_volatile(0xc3);
        }
        let at = shadow.offset(alloc.ptr as u64);
        assert_eq!(
            gpu_read(&h.device, &shadow.buffer, at + (PAGE + 8) as u64, 1),
            vec![0x3c]
        );
        assert_eq!(
            gpu_read(&h.device, &shadow.buffer, at + len as u64 - 1, 1),
            vec![0xc3]
        );
        gpu_write(&h.device, &shadow.buffer, at, &[0x99]);
        // SAFETY: as above.
        assert_eq!(unsafe { alloc.ptr.read_volatile() }, 0x99);
    }

    /// Bytes written at the old pages after the snapshot go over; bytes the
    /// live memory changed since are newer and stay, also within one word.
    #[test]
    fn lost_writes_are_carried_over_and_newer_ones_kept() {
        let snap: Vec<u8> = (0..32).collect();
        let mut old = snap.clone();
        let mut live = vec![0u64; 4];
        // SAFETY: `live` has 32 bytes.
        unsafe { std::ptr::copy_nonoverlapping(snap.as_ptr(), live.as_mut_ptr().cast::<u8>(), 32) };
        let byte = |v: &[u64], i: usize| v[i / 8].to_ne_bytes()[i % 8];
        let set = |v: &mut [u64], i: usize, b: u8| {
            let mut w = v[i / 8].to_ne_bytes();
            w[i % 8] = b;
            v[i / 8] = u64::from_ne_bytes(w);
        };
        old[3] = 0xa3; // lost: only the old pages have it
        old[9] = 0xa9; // written before the remap, then again after it
        set(&mut live, 9, 0xb9);
        old[17] = 0xb1; // two bytes of one word: one lost, one newer
        set(&mut live, 18, 0xc2);
        // SAFETY: three 32-byte buffers; `live` is 8-byte aligned.
        let carried =
            unsafe { carry_over_lost_writes(old.as_ptr(), &snap, live.as_mut_ptr().cast::<u8>()) };
        assert_eq!(byte(&live, 3), 0xa3);
        assert_eq!(byte(&live, 9), 0xb9, "the write since the remap stays");
        assert_eq!((byte(&live, 17), byte(&live, 18)), (0xb1, 0xc2));
        assert_eq!(byte(&live, 25), 25, "untouched");
        assert_eq!(carried, 2, "words 0 and 2 changed");
    }

    /// Live memory (a loose window) is aliased while another thread writes
    /// it: a write that lands between the copy into the GPU buffer and the
    /// remap must not be lost with the old pages.
    #[test]
    fn writes_racing_the_remap_survive_it() {
        if !crate::watch::rosetta() || host().is_none() {
            return;
        }
        let len = 16 << 20;
        // SAFETY: a fresh allocation, released below.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let words = len / 8;
        let started = std::sync::Arc::new(AtomicBool::new(false));
        let writer = {
            let started = started.clone();
            std::thread::spawn(move || {
                for i in 0..words {
                    // SAFETY: word `i` of the allocation, written by this thread only.
                    unsafe { ((p as *mut u64).add(i)).write_volatile(i as u64 | 1 << 63) };
                    if i == 1024 {
                        started.store(true, Ordering::Release);
                    }
                    for _ in 0..40 {
                        std::hint::spin_loop();
                    }
                }
            })
        };
        while !started.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
        assert!(alias_region(p, len, true), "alias_region failed");
        writer.join().unwrap();
        let lost = (0..words)
            .filter(
                // SAFETY: word `i` of the allocation.
                |&i| unsafe { ((p as *const u64).add(i)).read_volatile() } != i as u64 | 1 << 63,
            )
            .count();
        unalias_region(p);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
        assert_eq!(lost, 0, "words written during the remap were lost");
    }

    #[test]
    fn aliased_memory_supports_virtual_query_and_write_guard() {
        if !crate::watch::rosetta() {
            return;
        }
        let Some(h) = host() else {
            return;
        };
        static GUARD_AT: AtomicUsize = AtomicUsize::new(0);
        static GUARD_HIT: AtomicBool = AtomicBool::new(false);

        unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
            // SAFETY: `info` is provided by Windows/Wine exception dispatch.
            unsafe {
                let rec = &*(*info).ExceptionRecord;
                let page = GUARD_AT.load(Ordering::SeqCst);
                if rec.ExceptionCode as u32 == 0xC000_0005 && page != 0 {
                    let addr = rec.ExceptionInformation[1];
                    if addr >= page && addr < page + PAGE {
                        let mut old = 0;
                        VirtualProtect(page as *const _, PAGE, PAGE_READWRITE, &mut old);
                        GUARD_HIT.store(true, Ordering::SeqCst);
                        return -1;
                    }
                }
                0
            }
        }

        let len = 2 * PAGE;
        let alloc = AliasedAlloc::new(len, None, false);
        let shadow = crate::shadow::find(alloc.ptr as u64, len as u64).expect("aliased shadow");
        // SAFETY: querying our own allocation.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            let q = VirtualQuery(alloc.ptr.add(PAGE).cast(), &mut info, size_of_val(&info));
            assert_ne!(q, 0);
            assert_eq!(info.State, MEM_COMMIT);
            assert_eq!(info.Protect, PAGE_READWRITE);

            let handler = AddVectoredExceptionHandler(1, Some(on_fault));
            let page = alloc.ptr.add(PAGE);
            GUARD_AT.store(page as usize, Ordering::SeqCst);
            GUARD_HIT.store(false, Ordering::SeqCst);
            let mut old = 0;
            assert_ne!(
                VirtualProtect(page.cast(), PAGE, PAGE_READONLY, &mut old),
                0
            );
            page.add(100).write_volatile(0x77);
            let hit = GUARD_HIT.load(Ordering::SeqCst);
            GUARD_AT.store(0, Ordering::SeqCst);
            RemoveVectoredExceptionHandler(handler);
            assert!(hit, "VirtualProtect write guard did not fault");
        }
        assert_eq!(
            gpu_read(
                &h.device,
                &shadow.buffer,
                shadow.offset(alloc.ptr as u64 + (PAGE + 100) as u64),
                1
            ),
            vec![0x77]
        );
    }

    #[test]
    fn unalias_region_removes_shadow_and_allows_virtual_free() {
        if !crate::watch::rosetta() {
            return;
        }
        let Some(h) = host() else {
            return;
        };
        let len = PAGE;
        // SAFETY: allocating `len` bytes for explicit unalias + free test.
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!ptr.is_null());
        assert!(alias_region(ptr as usize, len, false));
        let shadow = crate::shadow::find(ptr as u64, len as u64).expect("aliased shadow");
        assert!(shadow.is_aliased());
        assert!(unalias_region(ptr as usize));
        assert!(crate::shadow::find(ptr as u64, len as u64).is_none_or(|s| !s.is_aliased()));
        // SAFETY: `ptr` was allocated by `VirtualAlloc`.
        assert_ne!(unsafe { VirtualFree(ptr.cast(), 0, MEM_RELEASE) }, 0);
        drop(shadow);
        // SAFETY: querying device health.
        assert!(unsafe { h.device.GetDeviceRemovedReason() }.is_ok());
    }

    #[test]
    fn aliased_views_of_same_physical_pages_share_one_canonical_buffer() {
        use windows::core::Interface;
        if !crate::watch::rosetta() || host().is_none() {
            return;
        }
        let len = 2 * PAGE;
        // SAFETY: allocating two independent `2 * PAGE` regions for test.
        let (a, b) = unsafe {
            (
                VirtualAlloc(
                    std::ptr::null(),
                    len,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
                .cast::<u8>(),
                VirtualAlloc(
                    std::ptr::null(),
                    len,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
                .cast::<u8>(),
            )
        };
        assert!(!a.is_null() && !b.is_null());
        assert!(alias_region(a as usize, len, true));
        for k in 0..2 {
            crate::watch::title_memory_aliased(b as usize + k * PAGE, &[a as usize + k * PAGE]);
        }
        assert!(alias_region(b as usize, len, true));
        let sa = crate::shadow::find(a as u64, 64).expect("canonical shadow");
        let sb = crate::shadow::find(b as u64, 64).expect("aliased view shadow");
        assert_eq!(sa.buffer.as_raw(), sb.buffer.as_raw());
        assert_eq!(sa.gpu(a as u64 + 128), sb.gpu(b as u64 + 128));
        assert_eq!(sa.offset(a as u64 + 128), sb.offset(b as u64 + 128));

        assert!(unalias_region(b as usize));
        assert!(unalias_region(a as usize));
        drop(sb);
        drop(sa);
        crate::watch::title_memory_remapped(b as usize, len);
        crate::watch::title_memory_remapped(a as usize, len);
        // SAFETY: allocated with `VirtualAlloc`.
        unsafe {
            VirtualFree(b.cast(), 0, MEM_RELEASE);
            VirtualFree(a.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn partial_physical_alias_overlap_refuses_second_gpu_buffer() {
        if !crate::watch::rosetta() || host().is_none() {
            return;
        }
        // SAFETY: allocating `PAGE` and `2 * PAGE` regions for test.
        let (a, c) = unsafe {
            (
                VirtualAlloc(
                    std::ptr::null(),
                    PAGE,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
                .cast::<u8>(),
                VirtualAlloc(
                    std::ptr::null(),
                    2 * PAGE,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
                .cast::<u8>(),
            )
        };
        assert!(!a.is_null() && !c.is_null());
        assert!(alias_region(a as usize, PAGE, true));
        crate::watch::title_memory_aliased(c as usize, &[a as usize]);
        assert!(!alias_region(c as usize, 2 * PAGE, true));

        assert!(unalias_region(a as usize));
        crate::watch::title_memory_remapped(c as usize, 2 * PAGE);
        crate::watch::title_memory_remapped(a as usize, PAGE);
        // SAFETY: allocated with `VirtualAlloc`.
        unsafe {
            VirtualFree(c.cast(), 0, MEM_RELEASE);
            VirtualFree(a.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn remap_title_buffer_skips_pre_aliased_region() {
        let Some(h) = host() else {
            return;
        };
        // SAFETY: allocating two `PAGE` regions for test.
        let (a, b) = unsafe {
            (
                VirtualAlloc(
                    std::ptr::null(),
                    PAGE,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
                .cast::<u8>(),
                VirtualAlloc(
                    std::ptr::null(),
                    PAGE,
                    MEM_RESERVE | MEM_COMMIT,
                    PAGE_READWRITE,
                )
                .cast::<u8>(),
            )
        };
        assert!(!a.is_null() && !b.is_null());
        crate::watch::title_memory_aliased(b as usize, &[a as usize]);
        // SAFETY: valid test allocation.
        assert!(unsafe { remap_title_buffer(h, a as usize, PAGE, true) }.is_none());

        crate::watch::title_memory_remapped(b as usize, PAGE);
        crate::watch::title_memory_remapped(a as usize, PAGE);
        // SAFETY: allocated with `VirtualAlloc`.
        unsafe {
            VirtualFree(b.cast(), 0, MEM_RELEASE);
            VirtualFree(a.cast(), 0, MEM_RELEASE);
        }
    }

    /// Shaders' writes declared over in-place memory, at a submission's
    /// landing, with `TARPON_INPLACE_MARKED_ONLY` and
    /// `TARPON_INPLACE_MARKED_WIDENED` as the environment sets them (each
    /// state is a child of [`declared_writes_in_place_go_to_their_marks`]):
    /// a declaration whose shaders mark their pages leaves a tracker over
    /// the range clean while no page is marked, and a marked page makes only
    /// that page changed, with the first switch; over a copy with a widened
    /// view only with the second too. Without them the whole range is marked,
    /// as before. An unmarked declaration marks the whole range either way,
    /// and a marked page brings the widened view up to its bytes either way.
    fn declared_writes_in_place_child() {
        use crate::backend::HostGpu;
        if !crate::watch::rosetta() || !crate::watch::fault_tracking() {
            eprintln!("no fault tracking under Rosetta: skipped");
            return;
        }
        let Some(h) = host() else {
            eprintln!("no host GPU: skipped");
            return;
        };
        let (only, widened_ok) = crate::host::marked_in_place_for_test();
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        let len = 2 * PAGE;
        // SAFETY: allocating `len` bytes with `MEM_WRITE_WATCH`, as the
        // runtime commits title memory.
        let ptr = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                len,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        }
        .cast::<u8>();
        assert!(!ptr.is_null());
        assert!(alias_region(ptr as usize, len, false));
        let alloc = AliasedAlloc {
            ptr,
            len,
            aliased: true,
        };
        let base = alloc.ptr as usize;
        let shadow = crate::shadow::find(base as u64, len as u64).expect("aliased shadow");
        assert!(shadow.is_aliased());
        if !shadow.marked() {
            eprintln!("in-place buffer without write marks: skipped");
            return;
        }
        let tex = crate::watch::track(base, len, false).expect("texture tracker");
        let take = || {
            let _ = tex.take(base, base + len);
            assert!(tex.clean());
        };
        // One submission declaring `[base, base + len)` written, `marked` or
        // not, its shaders marking the pages at `marks`.
        let land = |marked: bool, marks: &[usize]| {
            let list = h.new_list().expect("list");
            shadow.gpu_writes(&list, base as u64, len as u64, marked);
            for &page in marks {
                assert!(
                    crate::shadow::mark_written_for_test(&shadow, page as u64),
                    "a mark"
                );
            }
            list.close();
            h.execute(&[&list]);
        };
        let (first, second) = (base / PAGE, base / PAGE + 1);

        take();
        land(true, &[]);
        assert_eq!(
            tex.changed(first) || tex.changed(second),
            !only,
            "a marked declaration with no page marked: left to its marks with TARPON_INPLACE_MARKED_ONLY=1"
        );
        take();
        land(true, &[base + PAGE]);
        assert!(tex.changed(second), "the marked page");
        assert_eq!(tex.changed(first), !only, "the page not marked");
        take();
        land(false, &[]);
        assert!(
            tex.changed(first) && tex.changed(second),
            "an unmarked declaration marks it whole"
        );

        // Four three-channel elements at the start, widened.
        let widened = shadow
            .widened(base as u64, 48, 0x3f80_0000)
            .expect("a widened view");
        assert!(shadow.has_widened());
        take();
        land(true, &[]);
        assert_eq!(
            tex.changed(first) || tex.changed(second),
            !widened_ok,
            "over widened views: left to its marks with TARPON_INPLACE_MARKED_WIDENED=1"
        );
        // What a shader wrote in place there (written here, as the GPU
        // would), and its mark.
        let words: [u32; 12] = std::array::from_fn(|k| 0x5157_0000 + k as u32);
        {
            let _writing = crate::watch::writing(base, 48);
            // SAFETY: the allocation's first bytes, open while `_writing` lives.
            unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), alloc.ptr, 48) };
        }
        take();
        land(true, &[base]);
        assert!(tex.changed(first), "the marked page");
        assert_eq!(tex.changed(second), !widened_ok, "the page not marked");
        let expect: Vec<u32> = (0..4)
            .flat_map(|e| {
                [
                    words[3 * e],
                    words[3 * e + 1],
                    words[3 * e + 2],
                    0x3f80_0000,
                ]
            })
            .collect();
        assert_eq!(
            widened.read_host(16),
            expect,
            "the widened view follows the marked page"
        );
        drop(widened);
        drop(tex);
    }

    /// [`declared_writes_in_place_child`] with both switches off, with
    /// `TARPON_INPLACE_MARKED_ONLY=1`, and with
    /// `TARPON_INPLACE_MARKED_WIDENED=1` (also with
    /// `TARPON_INPLACE_KEEP_EXACT=1`), each in a child of its own (the
    /// switches are read once), with fault tracking and aliasing on.
    #[test]
    fn declared_writes_in_place_go_to_their_marks() {
        const CHILD: &str = "TARPON_TEST_DECLARED_IN_PLACE_CHILD";
        if std::env::var_os(CHILD).is_some() {
            declared_writes_in_place_child();
            return;
        }
        for switches in [
            &[][..],
            &[("TARPON_INPLACE_MARKED_ONLY", "1")][..],
            &[("TARPON_INPLACE_MARKED_WIDENED", "1")][..],
            // As the st-B runs: the copies left to their marks and their
            // widened views kept with the submission, a widened view's
            // buffer retired when dropped.
            &[
                ("TARPON_INPLACE_MARKED_WIDENED", "1"),
                ("TARPON_INPLACE_KEEP_EXACT", "1"),
            ][..],
        ] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child
                .args([
                    "--exact",
                    "alias::tests::declared_writes_in_place_go_to_their_marks",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env("TARPON_FAULT_TRACKING", "1")
                .env("TARPON_ALIAS_BUFFERS", "1")
                .env_remove("TARPON_INPLACE_MARKED_ONLY")
                .env_remove("TARPON_INPLACE_MARKED_WIDENED")
                .env_remove("TARPON_INPLACE_KEEP_EXACT");
            for &(name, value) in switches {
                child.env(name, value);
            }
            let result = child
                .output()
                .expect("run the declared-writes test in a child");
            let stdout = String::from_utf8_lossy(&result.stdout);
            let stderr = String::from_utf8_lossy(&result.stderr);
            assert!(
                result.status.success() && stdout.contains("1 passed"),
                "{switches:?}: {stdout}{stderr}"
            );
            print!("{switches:?}: {stdout}{stderr}");
        }
    }
}
