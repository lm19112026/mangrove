//! Heaps over memory the caller already has (`OpenExistingHeapFromAddress`)
//! and buffers placed in them: Mangrove's in-place title memory, which it
//! tries first and D3DMetal refuses. A placed buffer is a Metal buffer made
//! over that memory with no copy (`newBufferWithBytesNoCopy`), so the GPU
//! reads and writes the title's own pages.
//!
//! Each range of a heap's pages reaches the GPU through one Metal buffer: a
//! buffer placed inside a range of the same heap already wrapped shares that
//! range's buffer. Two Metal buffers over the same pages read stale data
//! when one is written and the other read in one submission (#221, measured
//! by nowak-kowalski and tebieshi), so a range that overlaps one already
//! wrapped is reported. A heap opened again at an address is new memory as
//! far as we can tell: a Metal buffer keeps the pages it was made over, and
//! memory freed and allocated again at the same address has new ones (a
//! buffer of an earlier heap, still alive, read the old pages:
//! `mangrove_gpu`'s `realiasing_at_a_freed_address_reads_the_new_pages`).
//!
//! D3D12 opens a heap over a whole `VirtualAlloc` allocation from its base.
//! Here the heap covers the committed memory from the address given, across
//! protection changes (Mangrove protects title pages to watch writes), up to
//! 4 GiB.

use super::*;
use windows::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, VirtualQuery};

/// Pages as a Rosetta process sees them, which Metal wraps.
const PAGE: usize = 4096;
/// The most a heap opened at an address covers.
const MOST: usize = 4 << 30;

/// A heap over existing memory, from `cpu`, or over a shared Metal buffer
/// allocated by `CreateHeap` (`owned_wrap != 0`).
#[implement(ID3D12Heap)]
pub struct MemHeap {
    pub(crate) device: ID3D12Device2,
    pub(crate) desc: D3D12_HEAP_DESC,
    pub(crate) cpu: usize,
    /// Which heap it is: buffers placed in one share its wrapped ranges.
    id: usize,
    /// Wrap key owned by this heap itself (from `CreateHeap`), released on Drop.
    owned_wrap: usize,
}

impl Drop for MemHeap {
    fn drop(&mut self) {
        if self.owned_wrap != 0
            && let Some(g) = gpu()
        {
            unwrap(g, self.owned_wrap);
        }
    }
}

/// The next heap's, and wrapped range's, number.
static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(1);

/// Bytes committed from `address` on, across protections, up to [`MOST`].
fn committed_from(address: usize) -> usize {
    let mut at = address;
    while at - address < MOST {
        let mut m = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: a query of this process's address space into a local.
        let n = unsafe {
            VirtualQuery(
                Some(at as *const c_void),
                &mut m,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        if n == 0 || m.State != MEM_COMMIT {
            break;
        }
        let end = m.BaseAddress as usize + m.RegionSize;
        if end <= at {
            break;
        }
        at = end;
    }
    (at - address).min(MOST)
}

/// A heap over the committed memory at `address`.
pub(crate) fn open(
    device: ID3D12Device2,
    address: *const c_void,
) -> windows_core::Result<ID3D12Heap> {
    let a = address as usize;
    if a == 0 || !a.is_multiple_of(PAGE) {
        return Err(E_INVALIDARG.into());
    }
    let size = committed_from(a);
    if size == 0 {
        return Err(E_INVALIDARG.into());
    }
    Ok(MemHeap {
        device,
        desc: D3D12_HEAP_DESC {
            SizeInBytes: size as u64,
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
            Alignment: PAGE as u64,
            Flags: D3D12_HEAP_FLAG_SHARED | D3D12_HEAP_FLAG_SHARED_CROSS_ADAPTER,
        },
        cpu: a,
        id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        owned_wrap: 0,
    }
    .into())
}

/// A CPU-visible buffer heap created via `ID3D12Device::CreateHeap`, backed by
/// a shared `MTLBuffer` so `CreatePlacedResource` + `Map` + `mach_vm_remap`
/// (`MANGROVE_PHYSICAL_TILES=1`) work with zero copy on UMA.
pub(crate) fn create(
    gpu: &'static Gpu,
    device: ID3D12Device2,
    desc: &D3D12_HEAP_DESC,
) -> windows_core::Result<ID3D12Heap> {
    let props = desc.Properties;
    let cpu_visible = match props.Type {
        D3D12_HEAP_TYPE_UPLOAD | D3D12_HEAP_TYPE_READBACK => true,
        D3D12_HEAP_TYPE_CUSTOM => matches!(
            props.CPUPageProperty,
            D3D12_CPU_PAGE_PROPERTY_WRITE_BACK | D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE
        ),
        _ => false,
    };
    let allow_buffers = (desc.Flags.0 & D3D12_HEAP_FLAG_DENY_BUFFERS.0) == 0;
    if !cpu_visible || !allow_buffers || desc.SizeInBytes == 0 {
        return Err(E_NOTIMPL.into());
    }
    let len = (desc.SizeInBytes as usize).next_multiple_of(PAGE);
    let (buffer, va, cpu) = gpu
        .wm
        .new_buffer(gpu.device, len as u64, mangrove_metal::STORAGE_SHARED)
        .ok_or(windows_core::Error::from(E_OUTOFMEMORY))?;
    // SAFETY: newly allocated shared buffer of `len` bytes.
    unsafe { std::ptr::write_bytes(cpu, 0, len) };
    let cpu_addr = cpu as usize;
    BUFFERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(va, (len as u64, buffer));
    buffers_changed();
    BUFFER_CPU
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(va, cpu_addr);
    residency::add(buffer);
    let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let key = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    WRAPS.lock().unwrap_or_else(|e| e.into_inner()).insert(
        key,
        Wrap {
            cpu: cpu_addr,
            len,
            heap: id,
            buffer,
            gpu: va,
            refs: 1,
            alias: 0,
        },
    );
    let mut heap_desc = *desc;
    heap_desc.SizeInBytes = len as u64;
    Ok(MemHeap {
        device,
        desc: heap_desc,
        cpu: cpu_addr,
        id,
        owned_wrap: key,
    }
    .into())
}

/// A range of pages of one heap wrapped by one Metal buffer.
struct Wrap {
    cpu: usize,
    len: usize,
    heap: usize,
    buffer: Handle,
    gpu: u64,
    refs: usize,
    /// The writable alias of the range the buffer is made over (`alias`),
    /// 0 where the buffer is over the title's address itself.
    alias: usize,
}

/// Every wrapped range, by its number (which its placed buffers keep).
static WRAPS: Mutex<BTreeMap<usize, Wrap>> = Mutex::new(BTreeMap::new());

/// The Metal buffer over `[cpu, cpu + len)` of `heap`: the range's number,
/// the buffer, `cpu`'s GPU address and where `cpu` is in the buffer. The
/// buffer of a range of the same heap that covers it already, if one does.
fn wrap(gpu: &Gpu, heap: usize, cpu: usize, len: usize) -> Option<(usize, Handle, u64, u64)> {
    let mut wraps = WRAPS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((&key, w)) = wraps
        .iter_mut()
        .find(|(_, w)| w.heap == heap && w.cpu <= cpu && cpu + len <= w.cpu + w.len)
    {
        w.refs += 1;
        let at = (cpu - w.cpu) as u64;
        return Some((key, w.buffer, w.gpu + at, at));
    }
    if wraps
        .values()
        .any(|w| w.cpu < cpu + len && cpu < w.cpu + w.len)
    {
        static TOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !TOLD.swap(true, std::sync::atomic::Ordering::Relaxed) {
            eprintln!(
                "mangrove-d3d12: two Metal buffers over the same pages (a write through one is not seen through the other in one submission)"
            );
        }
    }
    // `MANGROVE_D3D12_WRITABLE_ALIAS=1`: the GPU writes the range through a
    // writable alias of its pages. Metal maps pages read-only when the
    // buffer is made (guarded, write-watched) for reading only: an M5 drops
    // GPU writes there, an M1 Max faults (`alias`).
    let alias = if alias::on() {
        match alias::writable(cpu, len) {
            Ok(at) => at,
            Err(why) => {
                static TOLD: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !TOLD.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    eprintln!(
                        "mangrove-d3d12: title memory wrapped as it is, with no writable alias ({why})"
                    );
                }
                0
            }
        }
    } else {
        0
    };
    static TOLD_ALIAS: std::sync::Once = std::sync::Once::new();
    if alias != 0 {
        TOLD_ALIAS.call_once(|| {
            eprintln!(
                "mangrove-d3d12: title memory reaches the GPU through writable aliases (MANGROVE_D3D12_WRITABLE_ALIAS=1)"
            );
        });
    }
    let over = if alias != 0 { alias } else { cpu };
    // SAFETY: committed memory of this process (or our alias of it), which
    // the caller keeps mapped while the heap and what is placed in it live.
    let Some((buffer, va)) = (unsafe {
        gpu.wm.buffer_over_with(
            gpu.device,
            over as *mut c_void,
            len as u64,
            mangrove_metal::STORAGE_SHARED | crate::untracked(),
        )
    }) else {
        if alias != 0 {
            alias::free(alias, len);
        }
        return None;
    };
    BUFFERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(va, (len as u64, buffer));
    buffers_changed();
    BUFFER_CPU
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(va, cpu);
    residency::add(buffer);
    let key = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    wraps.insert(
        key,
        Wrap {
            cpu,
            len,
            heap,
            buffer,
            gpu: va,
            refs: 1,
            alias,
        },
    );
    Some((key, buffer, va, 0))
}

/// One placed buffer of the range `key` goes; the last releases its buffer.
pub(crate) fn unwrap(gpu: &Gpu, key: usize) {
    let mut wraps = WRAPS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(w) = wraps.get_mut(&key) else { return };
    w.refs -= 1;
    if w.refs > 0 {
        return;
    }
    let Some(w) = wraps.remove(&key) else { return };
    BUFFERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&w.gpu);
    buffers_changed();
    BUFFER_CPU
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&w.gpu);
    textures::forget_views(0, w.buffer);
    residency::release(gpu, w.buffer);
    // After the buffer over it, once the work sent before is done.
    if w.alias != 0 {
        residency::release_alias(w.alias, w.len);
    }
}

/// A buffer placed at `offset` in `heap`.
pub(crate) fn placed(
    gpu: &'static Gpu,
    heap: &MemHeap,
    offset: u64,
    desc: &D3D12_RESOURCE_DESC,
    device: ID3D12Device2,
) -> windows_core::Result<Resource> {
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        stub("textures placed in existing memory");
        return Err(E_NOTIMPL.into());
    }
    let len = (desc.Width as usize).max(1).next_multiple_of(PAGE);
    if !(offset as usize).is_multiple_of(PAGE) || offset + len as u64 > heap.desc.SizeInBytes {
        return Err(E_INVALIDARG.into());
    }
    let cpu = heap.cpu + offset as usize;
    let (key, buffer, va, base) =
        wrap(gpu, heap.id, cpu, len).ok_or(windows_core::Error::from(E_OUTOFMEMORY))?;
    static TOLD: std::sync::Once = std::sync::Once::new();
    TOLD.call_once(|| {
        tracing::info!("mangrove-d3d12: buffers placed in existing memory, with no copy");
        eprintln!("mangrove-d3d12: buffers placed in existing memory, with no copy");
    });
    Ok(Resource {
        device,
        desc: *desc,
        buffer,
        gpu: va,
        cpu: cpu as *mut u8,
        texture: 0,
        texture_id: 0,
        mips: 1,
        slices: 1,
        format: 0,
        wrapped: key,
        base,
        tiles: None,
    })
}

impl ID3D12Heap_Impl for MemHeap_Impl {
    fn GetDesc(&self) -> D3D12_HEAP_DESC {
        self.desc
    }
}

impl ID3D12Pageable_Impl for MemHeap_Impl {}

impl ID3D12DeviceChild_Impl for MemHeap_Impl {
    fn GetDevice(
        &self,
        riid: *const windows_core::GUID,
        ppvdevice: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        hand_out(self.device.clone(), riid, ppvdevice)
    }
}

impl ID3D12Object_Impl for MemHeap_Impl {
    fn GetPrivateData(
        &self,
        _guid: *const windows_core::GUID,
        _pdatasize: *mut u32,
        _pdata: *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::GetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateData(
        &self,
        _guid: *const windows_core::GUID,
        _datasize: u32,
        _pdata: *const core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::SetPrivateData");
        Err(E_NOTIMPL.into())
    }
    fn SetPrivateDataInterface(
        &self,
        _guid: *const windows_core::GUID,
        _pdata: windows_core::Ref<windows_core::IUnknown>,
    ) -> windows_core::Result<()> {
        stub("ID3D12Object::SetPrivateDataInterface");
        Err(E_NOTIMPL.into())
    }
    fn SetName(&self, _name: &windows_core::PCWSTR) -> windows_core::Result<()> {
        Ok(())
    }
}

impl ID3D12Device3_Impl for Device_Impl {
    fn OpenExistingHeapFromAddress(
        &self,
        paddress: *const core::ffi::c_void,
        riid: *const windows_core::GUID,
        ppvheap: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        let heap = open(self.device2(), paddress)?;
        hand_out(heap, riid, ppvheap)
    }
    fn OpenExistingHeapFromFileMapping(
        &self,
        _hfilemapping: HANDLE,
        _riid: *const windows_core::GUID,
        _ppvheap: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        stub("ID3D12Device3::OpenExistingHeapFromFileMapping");
        Err(E_NOTIMPL.into())
    }
    fn EnqueueMakeResident(
        &self,
        _flags: D3D12_RESIDENCY_FLAGS,
        _numobjects: u32,
        _ppobjects: *const Option<ID3D12Pageable>,
        pfencetosignal: windows_core::Ref<ID3D12Fence>,
        fencevaluetosignal: u64,
    ) -> windows_core::Result<()> {
        // Everything is resident already: the fence is reached now.
        if let Some(f) = pfencetosignal
            .as_ref()
            .and_then(|f| f.cast_object_ref::<Fence>().ok())
        {
            f.reach(fencevaluetosignal);
        }
        Ok(())
    }
}
