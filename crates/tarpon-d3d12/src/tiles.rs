//! Tiles (`TARPON_D3D12_TILES=1`, off by default; #1013, after
//! lobomfz's xmem fork 37bb30f96's direct title memory, by concept):
//! heaps of GPU memory the CPU sees (`CreateHeap`) as Metal 4 placement
//! heaps, buffers placed in them (`CreatePlacedResource`, `Map`), and
//! reserved buffers whose 64 KiB tiles are tiles of such heaps
//! (`CreateReservedResource`, `UpdateTileMappings`, `CopyTileMappings`,
//! `GetResourceTiling`: `tiles/reserved.rs`).
//!
//! The Metal 4 calls are tarponmsc's (its unix side's `tiles`). With the
//! switch off nothing here is reached: `CreateHeap` makes `memheap`'s
//! heaps of a shared Metal buffer, and `CreateReservedResource` and the
//! tile calls fail, as before.

use super::*;

/// Bytes of a tile: D3D12's 64 KiB, the placement heaps' sparse page.
pub(crate) const TILE: u64 = 64 << 10;

/// Whether heaps and reserved buffers are made (`TARPON_D3D12_TILES=1`).
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_D3D12_TILES").is_ok_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// [`on`] on this test's thread.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// What a resource made here holds ([`Resource::tiles`]): dropped with the
/// resource, it releases what the resource took (a placed buffer's heap, a
/// reserved buffer's sparse buffer), in place of a committed buffer's
/// release. A part downcasts its own.
pub(crate) type Held = Box<dyn std::any::Any + Send + Sync>;

// Heaps and buffers placed in them.
//
// A heap is a Metal placement heap of shared storage (so the CPU sees it)
// with one Metal buffer placed over all of it from byte 0, made together
// by tarponmsc (`tiles_heap_create`; a Metal heap has no CPU address of
// its own, the buffer's contents are the heap's memory). A buffer placed
// in the heap is a window into that one buffer, as `memheap`'s placed
// buffers are into their range's: the resource's Metal buffer is the
// heap's, `base` its offset, its GPU address the buffer's plus the offset,
// and `Map` hands out the heap's CPU address plus the offset. No second
// Metal buffer is made over the same pages (two read stale data within one
// submission, #221). The heap's memory reaches the GPU as the MTLHeap in
// the queue's residency set, which covers its buffer and the tiles that
// reserved buffers map from it.
//
// With the switch on, a heap goes here if it can hold buffers and either no
// textures (`D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS`, whatever its type: memory
// is unified, so a default, upload, readback or custom heap is the same
// shared memory) or is a custom write-back heap (the CPU-visible memory
// tarpon-gpu's physical pages take, `TARPON_PHYSICAL_TILES`). Textures
// are not placed here. Any other heap goes to `memheap` as with the switch
// off, so callers that fall back from a heap of textures (tarpon-gpu's
// `placement`) do so still.

/// A heap's Metal memory: the placement heap, the Metal buffer over all of
/// it from byte 0, that buffer's GPU and CPU address, and the bytes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Memory {
    pub heap: Handle,
    pub buffer: Handle,
    pub gpu: u64,
    pub cpu: usize,
    pub size: u64,
}

/// The Metal calls heaps take: tarponmsc's `tiles_heap_create` and
/// `tiles_heap_release` (or a stand-in in unit tests, [`stand_in`]).
pub(crate) trait HeapCalls: Sync {
    /// A placement heap of `size` bytes (whole tiles) with its buffer.
    fn create(&self, gpu: &Gpu, size: u64) -> Result<Memory, String>;
    /// Releases `memory`'s heap and buffer.
    ///
    /// # Safety
    /// `memory` was made by [`HeapCalls::create`], is released once, and
    /// nothing uses it any more.
    unsafe fn release(&self, gpu: &Gpu, memory: &Memory);
}

/// The calls heaps are made with: tarponmsc's ([`tarponmsc`]), else in
/// unit tests the stand-in; `None` where this build's tarponmsc has none.
fn heap_calls(gpu: &Gpu) -> Option<&'static dyn HeapCalls> {
    let calls = tarponmsc(gpu);
    #[cfg(test)]
    let calls = calls.or(Some(&stand_in::StandIn as &dyn HeapCalls));
    calls
}

/// tarponmsc's `tiles_heap_create` and `tiles_heap_release`, where it has
/// them (`Msc::has_tiles`; not an older tarponmsc).
fn tarponmsc(gpu: &Gpu) -> Option<&'static dyn HeapCalls> {
    static CALLS: OnceLock<Option<Tarponmsc>> = OnceLock::new();
    CALLS
        .get_or_init(|| gpu.msc.filter(|m| m.has_tiles()).map(Tarponmsc))
        .as_ref()
        .map(|c| c as &dyn HeapCalls)
}

/// tarponmsc's heaps ([`tarponmsc`]).
struct Tarponmsc(&'static Msc);

impl HeapCalls for Tarponmsc {
    fn create(&self, gpu: &Gpu, size: u64) -> Result<Memory, String> {
        // SAFETY: our live device.
        let h = unsafe { self.0.tiles_heap_create(gpu.device, size, TILE) }?;
        Ok(Memory {
            heap: h.heap,
            buffer: h.buffer,
            gpu: h.gpu,
            cpu: h.cpu as usize,
            size: h.size,
        })
    }

    unsafe fn release(&self, _gpu: &Gpu, memory: &Memory) {
        let heap = tarpon_metal::TilesHeap {
            heap: memory.heap,
            buffer: memory.buffer,
            gpu: memory.gpu,
            cpu: memory.cpu as *mut u8,
            size: memory.size,
            page: TILE,
        };
        // SAFETY: by the caller, made by `tiles_heap_create`, released once.
        unsafe { self.0.tiles_heap_release(&heap) };
    }
}

/// A heap of `CreateHeap` ([`create_heap`]).
#[implement(ID3D12Heap)]
pub struct TilesHeap {
    pub(crate) device: ID3D12Device2,
    /// As asked for (its alignment 64 KiB where it was 0).
    pub(crate) desc: D3D12_HEAP_DESC,
    /// The Metal placement heap.
    pub(crate) metal: Handle,
    /// Its bytes: the asked size up to whole tiles.
    pub(crate) size: u64,
    /// The Metal buffer over all of it from byte 0, and that buffer's GPU
    /// and CPU address.
    pub(crate) buffer: Handle,
    pub(crate) gpu: u64,
    pub(crate) cpu: usize,
    calls: &'static dyn HeapCalls,
}

/// Whether a heap of `desc` is made here: tiles are on, and it holds
/// buffers, either only buffers or as a custom write-back heap (see above).
pub(crate) fn takes(desc: &D3D12_HEAP_DESC) -> bool {
    let only_buffers = desc.Flags.contains(D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS);
    let props = &desc.Properties;
    let write_back = props.Type == D3D12_HEAP_TYPE_CUSTOM
        && props.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK;
    on() && !desc.Flags.contains(D3D12_HEAP_FLAG_DENY_BUFFERS) && (only_buffers || write_back)
}

/// `CreateHeap` of `desc` ([`takes`]).
pub(crate) fn create_heap(
    gpu: &'static Gpu,
    desc: &D3D12_HEAP_DESC,
    device: ID3D12Device2,
) -> windows_core::Result<ID3D12Heap> {
    let alignment = match desc.Alignment {
        0 => TILE,
        a if a == TILE || a == 4 << 20 => a,
        _ => return Err(E_INVALIDARG.into()),
    };
    if desc.SizeInBytes == 0 {
        return Err(E_INVALIDARG.into());
    }
    let Some(calls) = heap_calls(gpu) else {
        stub("ID3D12Device::CreateHeap with TARPON_D3D12_TILES=1, but tarponmsc has no tiles");
        return Err(E_NOTIMPL.into());
    };
    let size = desc
        .SizeInBytes
        .checked_next_multiple_of(TILE)
        .ok_or(windows_core::Error::from(E_INVALIDARG))?;
    let memory = calls.create(gpu, size).map_err(|why| {
        static TOLD: std::sync::Once = std::sync::Once::new();
        TOLD.call_once(|| {
            tracing::warn!(size, %why, "tarpon-d3d12: no tiles heap");
            eprintln!("tarpon-d3d12: no tiles heap of {size} bytes: {why}");
        });
        windows_core::Error::from(E_OUTOFMEMORY)
    })?;
    // Metal's, at least as asked for.
    let size = memory.size.max(size);
    BUFFERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(memory.gpu, (size, memory.buffer));
    buffers_changed();
    BUFFER_CPU
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(memory.gpu, memory.cpu);
    residency::add_tiles(memory.heap);
    crate::keeper::start();
    static TOLD: std::sync::Once = std::sync::Once::new();
    TOLD.call_once(|| {
        tracing::info!("tarpon-d3d12: heaps are Metal placement heaps (TARPON_D3D12_TILES=1)");
        eprintln!("tarpon-d3d12: heaps are Metal placement heaps (TARPON_D3D12_TILES=1)");
    });
    Ok(TilesHeap {
        device,
        desc: D3D12_HEAP_DESC {
            Alignment: alignment,
            ..*desc
        },
        metal: memory.heap,
        size,
        buffer: memory.buffer,
        gpu: memory.gpu,
        cpu: memory.cpu,
        calls,
    }
    .into())
}

/// Our heap behind `heap`, if it is a heap of tiles.
pub(crate) fn heap_of(heap: &ID3D12Heap) -> Option<&TilesHeap> {
    heap.cast_object_ref::<TilesHeap>().ok().map(|h| &**h)
}

impl Drop for TilesHeap {
    fn drop(&mut self) {
        crate::private::drop_all(std::ptr::from_ref(self) as usize);
        {
            let mut buffers = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
            if buffers
                .get(&self.gpu)
                .is_some_and(|&(_, b)| b == self.buffer)
            {
                buffers.remove(&self.gpu);
            }
        }
        buffers_changed();
        BUFFER_CPU
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&self.gpu);
        let Some(g) = gpu() else { return };
        // Out of the residency set once the work sent before is done, kept
        // alive until then (the release below lets go of ours).
        residency::leave_tiles(g, self.metal);
        let memory = Memory {
            heap: self.metal,
            buffer: self.buffer,
            gpu: self.gpu,
            cpu: self.cpu,
            size: self.size,
        };
        #[cfg(test)]
        RELEASED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(self.metal);
        // SAFETY: made by these calls, released once; whatever was placed
        // in it or maps its tiles holds the heap, so nothing uses it now.
        unsafe { self.calls.release(g, &memory) };
    }
}

/// What a buffer placed in a heap holds: the heap, whose memory it is, and
/// what it covers, for [`alias`] (dropped with it).
struct Placed {
    #[allow(dead_code)]
    heap: ID3D12Heap,
    metal: Handle,
    offset: u64,
    len: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        alias::placed_removed(self.metal, self.offset, self.len);
    }
}

/// `CreatePlacedResource` of a buffer at `offset` in `heap`, one of ours.
pub(crate) fn placed(
    heap: &ID3D12Heap,
    offset: u64,
    desc: &D3D12_RESOURCE_DESC,
    device: ID3D12Device2,
) -> windows_core::Result<Resource> {
    let h = heap_of(heap).ok_or(windows_core::Error::from(E_INVALIDARG))?;
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER {
        stub("textures placed in a heap (TARPON_D3D12_TILES=1)");
        return Err(E_NOTIMPL.into());
    }
    // D3D12 places buffers at 64 KiB, inside the heap as asked for.
    let len = desc.Width.max(1);
    if !offset.is_multiple_of(TILE)
        || offset
            .checked_add(len)
            .is_none_or(|end| end > h.desc.SizeInBytes)
    {
        return Err(E_INVALIDARG.into());
    }
    alias::placed_added(h.metal, offset, len);
    Ok(Resource {
        device,
        desc: *desc,
        buffer: h.buffer,
        gpu: h.gpu + offset,
        cpu: (h.cpu + offset as usize) as *mut u8,
        texture: 0,
        texture_id: 0,
        mips: 1,
        slices: 1,
        format: 0,
        wrapped: 0,
        base: offset,
        tiles: Some(Box::new(Placed {
            heap: heap.clone(),
            metal: h.metal,
            offset,
            len,
        })),
        destroyed: std::sync::OnceLock::new(),
    })
}

impl ID3D12Heap_Impl for TilesHeap_Impl {
    fn GetDesc(&self) -> D3D12_HEAP_DESC {
        self.desc
    }
}

impl ID3D12Pageable_Impl for TilesHeap_Impl {}

impl ID3D12DeviceChild_Impl for TilesHeap_Impl {
    fn GetDevice(
        &self,
        riid: *const windows_core::GUID,
        ppvdevice: *mut *mut core::ffi::c_void,
    ) -> windows_core::Result<()> {
        hand_out(self.device.clone(), riid, ppvdevice)
    }
}

impl ID3D12Object_Impl for TilesHeap_Impl {
    crate::private::private_data!();
    fn SetName(&self, _name: &windows_core::PCWSTR) -> windows_core::Result<()> {
        Ok(())
    }
}

/// A heap for unit tests where tarponmsc has no tiles (an older one): a
/// shared Metal buffer stands for the placement heap and is its own buffer
/// over all of it. Enough for what heaps and placed buffers do; no reserved
/// buffer can map its tiles.
#[cfg(test)]
pub(crate) mod stand_in {
    use super::*;

    pub(crate) struct StandIn;

    impl HeapCalls for StandIn {
        fn create(&self, gpu: &Gpu, size: u64) -> Result<Memory, String> {
            let (buffer, va, cpu) = gpu
                .wm
                .new_buffer(
                    gpu.device,
                    size,
                    tarpon_metal::STORAGE_SHARED | crate::untracked(),
                )
                .ok_or("no Metal buffer")?;
            Ok(Memory {
                heap: buffer,
                buffer,
                gpu: va,
                cpu: cpu as usize,
                size,
            })
        }

        unsafe fn release(&self, gpu: &Gpu, memory: &Memory) {
            // SAFETY: by the caller, our buffer, released once.
            unsafe { (gpu.wm.NSObject_release)(memory.buffer) };
        }
    }
}

/// The tests that submit work on our queues, one at a time: they count
/// the process's command buffers (`submit::committed_seq`) or the heaps
/// released, and another test's work in between would move those counts.
#[cfg(test)]
pub(crate) fn one_queue_test() -> std::sync::MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Heaps released so far, by Metal heap.
#[cfg(test)]
pub(crate) static RELEASED: Mutex<Vec<Handle>> = Mutex::new(Vec::new());

#[cfg(test)]
mod heap_tests;

pub(crate) mod alias;
pub(crate) mod reserved;
