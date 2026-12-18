//! D3D12 on Metal for Tarpon under Wine (#221, `docs/backend.md`): the slice
//! of D3D12 Tarpon uses, as its own `d3d12.dll`, through DXMT's `winemetal`
//! (`tarpon-metal`) and Apple's Metal Shader Converter (`tarponmsc`).
//! Tarpon's code stays as it is; `TARPON_HOST=metal` loads this DLL in
//! place of D3DMetal's.
//!
//! How D3D12 maps onto Metal here:
//!
//! - Memory is unified, so every buffer is a shared `MTLBuffer`; its GPU
//!   virtual address is the buffer's `gpuAddress`, which is what the
//!   converter's shaders read through root views and descriptors.
//! - A shader-visible descriptor heap is a shared `MTLBuffer` of the
//!   converter's 24-byte entries (`tarpon_metal::DescriptorEntry`): a CPU
//!   handle is an entry's CPU address, a GPU handle its GPU address, so a
//!   descriptor table is a pointer into that buffer. Views are written as
//!   entries; nothing is created per view.
//! - A root signature is kept as its D3D12 description (serialised in a
//!   format of our own: only our `CreateRootSignature` reads it); a pipeline
//!   is the converter's Metal library made with that description, and the
//!   reflection's offsets say where each root argument goes in the top-level
//!   argument buffer.
//! - A command list records its commands; a queue encodes them into few
//!   Metal command buffers and commits them without waiting; fences are
//!   reached as they finish (`submit`).
//!
//! Only what Tarpon and its tests call is implemented; every other method
//! of every interface logs once and fails (`stub`).

#![cfg(windows)]
#![allow(non_snake_case)]
// COM methods take raw pointers by D3D12's contract, and a trait's methods
// cannot be marked `unsafe`: every such pointer is the caller's, as D3D12 says.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::{BTreeMap, HashSet};
use std::ffi::c_void;
use std::sync::{Mutex, OnceLock};

use tarpon_metal::{Handle, Msc, Winemetal};
use windows::Win32::Foundation::*;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows_core::{GUID, HRESULT, IUnknownImpl, Interface, implement};

mod stubs;

#[allow(dead_code)]
mod epochs;

/// mimalloc in place of the Windows heap (`tarpon-alloc`), unless
/// `TARPON_ALLOC=system`: a mimalloc of this DLL's own, apart from
/// `tarpon.exe`'s (no Rust allocation crosses between the two).
#[cfg(feature = "mimalloc")]
#[global_allocator]
static ALLOC: tarpon_alloc::Alloc = tarpon_alloc::Alloc;

use root::slice;

/// Reports a method nobody implemented yet, once per method.
fn stub(name: &'static str) {
    static SEEN: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.get_or_insert_with(HashSet::new).insert(name) {
        tracing::warn!(method = name, "tarpon-d3d12: not implemented");
        eprintln!("tarpon-d3d12: {name} is not implemented");
    }
}

/// The Metal side shared by every object: winemetal, its device and a queue,
/// and the converter.
pub(crate) struct Gpu {
    pub wm: &'static Winemetal,
    pub device: Handle,
    pub queue: Handle,
    pub msc: Option<&'static Msc>,
}

// SAFETY: Metal devices and queues are safe to use from any thread; the
// rest are function tables.
unsafe impl Send for Gpu {}
// SAFETY: as above.
unsafe impl Sync for Gpu {}

/// The most command buffers a Metal queue of ours holds uncompleted at once
/// (`TARPON_QUEUE_DEPTH`, 64 by default, 16 to 4096). Metal's
/// `commandBuffer` blocks the calling thread once that many are committed or
/// open and not done, so a flight cut into many command buffers cannot reach
/// the queue while the one before it still runs.
pub(crate) fn queue_depth() -> u64 {
    let n = parse_queue_depth(std::env::var("TARPON_QUEUE_DEPTH").ok().as_deref());
    // `TARPON_D3D12_ENCTIME`: a command buffer per encoder, a flight is some
    // hundred of them (and encoded in parts, which hold theirs uncommitted
    // until the parts before them are in, unless `parallel` is off, as it is
    // then): room for three flights.
    if submit::enctime() { n.max(2048) } else { n }
}

fn parse_queue_depth(value: Option<&str>) -> u64 {
    value
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(64, |n| n.clamp(16, 4096))
}

pub(crate) fn gpu() -> Option<&'static Gpu> {
    static GPU: OnceLock<Option<Gpu>> = OnceLock::new();
    GPU.get_or_init(|| {
        let wm = Winemetal::get()?;
        let device = wm.default_device()?;
        // SAFETY: a winemetal call on our device.
        let queue = unsafe { (wm.MTLDevice_newCommandQueue)(device, queue_depth()) };
        // How the end of the process lands our flights in the air
        // (`tarpon_metal::encoding::land`, open-bugs H).
        tarpon_metal::encoding::register_landing(submit::land_for_exit);
        (queue != 0).then_some(Gpu {
            wm,
            device,
            queue,
            msc: Msc::get(),
        })
    })
    .as_ref()
}

/// Every live buffer by GPU address: (length, Metal buffer), for the
/// resources a dispatch reaches through root views.
pub(crate) static BUFFERS: Mutex<BTreeMap<u64, (u64, Handle)>> = Mutex::new(BTreeMap::new());

/// Whether `TARPON_D3D12_TRACE` asks for each replayed command, view and
/// descriptor copy on stderr (for looking into a test).
pub(crate) fn trace_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_D3D12_TRACE").is_some())
}

/// The descriptor at GPU descriptor handle `va` of a shader-visible heap.
pub(crate) fn descriptor_at(va: u64) -> Option<tarpon_metal::DescriptorEntry> {
    let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    let s = heaps
        .iter()
        .find(|s| s.gpu != 0 && va >= s.gpu && va < s.gpu + (s.count * ENTRY) as u64)?;
    let at = s.cpu + (va - s.gpu) as usize;
    // SAFETY: an entry inside the heap's memory.
    Some(unsafe { (at as *const tarpon_metal::DescriptorEntry).read_unaligned() })
}

/// Each live buffer's CPU address, by GPU address, for the replay trace.
pub(crate) static BUFFER_CPU: Mutex<BTreeMap<u64, usize>> = Mutex::new(BTreeMap::new());

/// The CPU address of GPU address `va`, if a CPU-visible buffer holds it.
pub(crate) fn cpu_at(va: u64) -> Option<*const u8> {
    let start = BUFFERS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .range(..=va)
        .next_back()
        .filter(|(s, (len, _))| va < *s + (*len).max(1))
        .map(|(s, _)| *s)?;
    let cpu = *BUFFER_CPU
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&start)?;
    (cpu != 0).then(|| (cpu + (va - start) as usize) as *const u8)
}

/// The Metal buffer that holds GPU address `va`, if any.
pub(crate) fn buffer_at(va: u64) -> Option<Handle> {
    buffer_span(va).map(|(b, _)| b)
}

/// Bumped whenever [`BUFFERS`] changes ([`buffers_changed`]): what a
/// thread found in it before ([`buffer_span`]) may be gone.
static BUFFERS_GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Notes a change of [`BUFFERS`] (a buffer added or removed), after it.
pub(crate) fn buffers_changed() {
    BUFFERS_GEN.fetch_add(1, std::sync::atomic::Ordering::Release);
}

#[derive(Clone, Copy, Default)]
struct BufferCache {
    generation: u64,
    slots: [(u64, u64, Handle); 4],
    next: usize,
}

thread_local! {
    /// Four-entry thread-local cache of recently resolved buffers for
    /// [`buffer_span`], avoiding [`BUFFERS`]'s lock and B-tree walk across
    /// indirect argument, vertex, and index buffers of the same draw.
    static LAST_BUFFERS: std::cell::Cell<BufferCache> = const {
        std::cell::Cell::new(BufferCache {
            generation: u64::MAX,
            slots: [(0, 0, 0); 4],
            next: 0,
        })
    };
}

/// The Metal buffer that holds GPU address `va` and `va`'s offset in it. A
/// thread looking up views or indirect/vertex/index buffers finds recent
/// buffers again without [`BUFFERS`]'s lock while no buffer was added or
/// removed since.
pub(crate) fn buffer_span(va: u64) -> Option<(Handle, u64)> {
    let generation = BUFFERS_GEN.load(std::sync::atomic::Ordering::Acquire);
    let mut cache = LAST_BUFFERS.with(std::cell::Cell::get);
    if cache.generation == generation {
        for &(start, len, handle) in &cache.slots {
            if handle != 0 && va >= start && va < start + len.max(1) {
                return Some((handle, va - start));
            }
        }
    }
    let buffers = BUFFERS.lock().unwrap_or_else(|e| e.into_inner());
    let (&start, &(len, handle)) = buffers.range(..=va).next_back()?;
    let found = (va < start + len.max(1)).then_some((handle, va - start));
    if found.is_some() {
        // The generation read before the lock: a change made meanwhile
        // leaves this entry stale at the next look.
        if cache.generation != generation {
            cache = BufferCache {
                generation,
                slots: [(0, 0, 0); 4],
                next: 0,
            };
        }
        let slot = cache.next & 3;
        cache.slots[slot] = (start, len, handle);
        cache.next = cache.next.wrapping_add(1);
        LAST_BUFFERS.with(|l| l.set(cache));
    }
    found
}

/// A descriptor heap's CPU entries, by CPU address of its first entry:
/// (entries, the Metal resource each slot names).
pub(crate) struct Slots {
    pub cpu: usize,
    /// The heap's GPU address (0 for CPU-only heaps).
    pub gpu: u64,
    pub count: usize,
    /// The Metal resource each slot's view names (0: none), one word a
    /// slot: written by every view made or copied into the heap, from any
    /// thread, without a lock (the title's threads write views at once, and
    /// a heap sync may make its slots on several).
    pub resources: Resources,
    /// A shader-visible heap written in GPU order (`patches`): `cpu` is
    /// then the CPU's memory of its entries, not its Metal buffer's.
    pub patched: Option<patches::Patched>,
}

/// [`Slots::resources`]: a word a slot.
pub(crate) struct Resources(Box<[std::sync::atomic::AtomicU64]>);

impl Resources {
    pub(crate) fn new(count: usize) -> Self {
        Self(
            (0..count)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
        )
    }

    pub(crate) fn set(&self, i: usize, resource: Handle) {
        self.0[i].store(resource, std::sync::atomic::Ordering::Release);
    }

    pub(crate) fn get(&self, i: usize) -> Handle {
        self.0[i].load(std::sync::atomic::Ordering::Acquire)
    }

    /// Slots `from..from + n`'s.
    pub(crate) fn range(&self, from: usize, n: usize) -> Vec<Handle> {
        (from..from + n).map(|i| self.get(i)).collect()
    }

    /// Every slot's.
    pub(crate) fn all(&self) -> impl Iterator<Item = Handle> + '_ {
        self.0
            .iter()
            .map(|r| r.load(std::sync::atomic::Ordering::Acquire))
    }
}

/// Every heap made (never removed: their `Slots` live as long as the
/// process), in the order made.
pub(crate) static HEAPS: Mutex<Vec<&'static Slots>> = Mutex::new(Vec::new());

/// Whether two heaps' CPU memory overlaps (a heap's memory freed and taken
/// by a later one): then [`slot_of`] asks [`HEAPS`] every time, where the
/// first heap made over an address wins.
pub(crate) static HEAPS_OVERLAP: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// Notes `slots` in [`HEAPS`], and whether it overlaps one made before.
pub(crate) fn add_heap(slots: &'static Slots) {
    let mut heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    let (from, to) = (slots.cpu, slots.cpu + slots.count * ENTRY);
    if heaps
        .iter()
        .any(|s| from < s.cpu + s.count * ENTRY && s.cpu < to)
    {
        HEAPS_OVERLAP.store(true, std::sync::atomic::Ordering::Release);
    }
    heaps.push(slots);
}

thread_local! {
    /// The heap [`slot_of`] found last on this thread.
    static LAST_HEAP: std::cell::Cell<Option<&'static Slots>> = const { std::cell::Cell::new(None) };
}

/// The heap and slot of the CPU descriptor handle `ptr`. A thread writing
/// many views into one heap finds it again without [`HEAPS`]'s lock (a
/// heap sync's parts each took it for every slot they made): heaps are
/// never removed, so the one found stays the first over its memory unless
/// heaps overlap.
pub(crate) fn slot_of(ptr: usize) -> Option<(&'static Slots, usize)> {
    let within = |s: &Slots| ptr >= s.cpu && ptr < s.cpu + s.count * ENTRY;
    let overlap = HEAPS_OVERLAP.load(std::sync::atomic::Ordering::Acquire);
    if !overlap
        && let Some(s) = LAST_HEAP.with(std::cell::Cell::get)
        && within(s)
    {
        return Some((s, (ptr - s.cpu) / ENTRY));
    }
    let heaps = HEAPS.lock().unwrap_or_else(|e| e.into_inner());
    let found = heaps.iter().copied().find(|s| within(s))?;
    if !overlap {
        LAST_HEAP.with(|l| l.set(Some(found)));
    }
    Some((found, (ptr - found.cpu) / ENTRY))
}

/// Bytes of one descriptor: the converter's entry.
pub(crate) const ENTRY: usize = size_of::<tarpon_metal::DescriptorEntry>();

#[implement(ID3D12Device3)]
pub struct Device {
    pub(crate) gpu: &'static Gpu,
}

impl Drop for Device {
    fn drop(&mut self) {
        archive::device_released();
    }
}

impl Device_Impl {
    /// This device as the interface the objects it makes keep.
    pub(crate) fn device2(&self) -> ID3D12Device2 {
        let d: ID3D12Device3 = self.to_object().to_interface();
        (*d).clone()
    }
}

#[implement(ID3D12CommandQueue)]
pub struct Queue {
    pub(crate) device: ID3D12Device2,
    pub(crate) desc: D3D12_COMMAND_QUEUE_DESC,
    /// The lane it encodes into (`lanes`): 1 for a compute queue with
    /// `TARPON_ASYNC_QUEUE=1`, else 0.
    pub(crate) lane: usize,
    /// tarpon-gpu's texture staging queue (named so with `SetName`): its
    /// submissions are not heads of launches (`TarponHeadDrained` does not
    /// count them) and apply no heap writes behind an own-lane wait.
    pub(crate) staging: std::sync::atomic::AtomicBool,
}

#[implement(ID3D12CommandAllocator)]
pub struct Allocator {
    pub(crate) device: ID3D12Device2,
}

/// One recorded command.
#[derive(Clone)]
pub(crate) enum Cmd {
    Heaps(Vec<(D3D12_DESCRIPTOR_HEAP_TYPE, Handle, &'static Slots)>),
    Pipeline(ID3D12PipelineState),
    /// Root arguments: of the graphics root signature where `graphics`,
    /// else of the compute one (D3D12 keeps the two apart).
    Constants {
        graphics: bool,
        param: u32,
        offset: u32,
        values: Vec<u32>,
    },
    Table {
        graphics: bool,
        param: u32,
        gpu: u64,
    },
    RootView {
        graphics: bool,
        param: u32,
        va: u64,
    },
    Dispatch([u32; 3]),
    /// Render targets and depth-stencil target, read from their descriptors
    /// when they were set (as D3D12 reads them).
    Targets {
        colors: Vec<views::Target>,
        depth: Option<views::Target>,
    },
    ClearColor {
        target: views::Target,
        color: [f32; 4],
    },
    ClearDepth {
        target: views::Target,
        depth: Option<f32>,
        stencil: Option<u8>,
    },
    Topology(D3D_PRIMITIVE_TOPOLOGY),
    Viewports(Vec<D3D12_VIEWPORT>),
    Scissors(Vec<RECT>),
    VertexBuffers {
        start: u32,
        views: Vec<D3D12_VERTEX_BUFFER_VIEW>,
    },
    IndexBuffer(Option<D3D12_INDEX_BUFFER_VIEW>),
    BlendFactor([f32; 4]),
    StencilRef(u32),
    Draw {
        vertices: u32,
        instances: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        indices: u32,
        instances: u32,
        first_index: u32,
        base_vertex: i32,
        first_instance: u32,
    },
    DispatchMesh([u32; 3]),
    /// `ExecuteIndirect`: its records are read when the list replays.
    Indirect {
        signature: ID3D12CommandSignature,
        max: u32,
        args: ID3D12Resource,
        offset: u64,
        count: Option<ID3D12Resource>,
        count_offset: u64,
    },
    /// A UAV clear: the resource, the view's buffer range (GPU address and
    /// bytes; 0 for a texture), and the values as bits (float bits where
    /// `float`).
    ClearUav {
        resource: ID3D12Resource,
        va: u64,
        len: u64,
        words: [u32; 4],
        float: bool,
    },
    CopyBuffer {
        dst: Handle,
        dst_offset: u64,
        src: Handle,
        src_offset: u64,
        len: u64,
    },
    BufferToTexture {
        src: Handle,
        offset: u64,
        row: u32,
        image: u32,
        size: [u32; 3],
        dst: Handle,
        level: u32,
        slice: u32,
        origin: [u32; 3],
    },
    TextureToBuffer {
        src: Handle,
        level: u32,
        slice: u32,
        origin: [u32; 3],
        size: [u32; 3],
        dst: Handle,
        offset: u64,
        row: u32,
        image: u32,
    },
    /// `size` is the source's texels. Between formats of one element size
    /// whose blocks differ (`via`, the element's bytes, is not 0: plain
    /// texels into compressed blocks or back, as D3D12 copies them), the
    /// copy goes through a buffer (`textures::blocks_copy`), and
    /// `dst_size` is the destination's texels.
    TextureToTexture {
        src: Handle,
        src_level: u32,
        src_slice: u32,
        src_origin: [u32; 3],
        size: [u32; 3],
        dst: Handle,
        dst_level: u32,
        dst_slice: u32,
        dst_origin: [u32; 3],
        via: u32,
        src_block: u32,
        dst_size: [u32; 3],
    },
    /// Resource barriers; `aliasing` where one of them is an aliasing
    /// barrier (two resources in the same memory).
    Barrier {
        aliasing: bool,
        /// The buffers its transitions and unordered-access barriers name
        /// (`resource::Resource` addresses), for what looks ahead past it
        /// (`TARPON_D3D12_GROUPS_AHEAD`): only they may hold other bytes
        /// behind it than a reader ahead of it would find.
        buffers: Vec<usize>,
        /// An unordered-access barrier naming no resource: any of them.
        every: bool,
        /// Whether one of them is behind what a shader may have written
        /// through an unordered view: an unordered-access barrier, an
        /// aliasing one, a transition out of `UNORDERED_ACCESS` or out of
        /// `COMMON` (buffers are written from there without a transition),
        /// or half of a split one. Only such a barrier stands between two
        /// dispatches of one encoder (`TARPON_D3D12_BARRIER_SCOPE`).
        after_writes: bool,
        /// Where every barrier of the call that stands beside unordered
        /// writes (an unordered-access barrier, a transition out of or into
        /// `UNORDERED_ACCESS` or `COMMON`, half of a split one) names a
        /// buffer, whole, and none is of everything or aliasing: those
        /// buffers' address ranges `[from, to)` and Metal buffers
        /// (`TARPON_D3D12_NAMED_BARRIERS`). Empty otherwise, and where no
        /// barrier of the call stands beside unordered writes.
        named: Vec<(u64, u64, Handle)>,
        /// The call's transitions, where every barrier of it is a whole
        /// transition of a texture with a known state on a side
        /// (`order::known_state`), for `TARPON_D3D12_ENCODER_ORDER=exact`
        /// and `TARPON_D3D12_DISPATCHES_AHEAD=2`; empty otherwise (a
        /// barrier of everything), and without either switch.
        transitions: Vec<order::Transition>,
        /// Whether every barrier of the call names a buffer (a transition
        /// of one or an unordered-access barrier of one), whole or not, and
        /// the call is no aliasing barrier nor one of everything: it orders
        /// nothing about a texture (`TARPON_D3D12_DISPATCHES_AHEAD=3`).
        buffers_only: bool,
    },
    /// `DiscardResource` of a whole texture (its own Metal texture): what it
    /// holds is undefined until written again (`TARPON_D3D12_DISCARDS`,
    /// `TARPON_D3D12_DISCARD_STORES`; recorded only with either, or where
    /// passes are counted).
    Discard {
        texture: Handle,
    },
    /// A title's heap translated into a heap of ours on the GPU
    /// (`heaps::TarponTranslateHeap`).
    Translate(Box<heaps::Translate>),
    /// Host work on Metal (`TarponMetalRecord`), on a command buffer of
    /// its own.
    Metal(std::sync::Arc<external::Recorded>),
    /// What follows in the list is the title's work of this queue type
    /// (`queues`, `TARPON_QUEUE_TIMES`).
    Queue(u8),
    /// The title's PIX event (`labels`, `TARPON_ENCODER_LABELS=1`): what
    /// the Metal encoders after it are named under.
    Event(labels::Event),
}

/// A command list's recorded commands plus metadata captured during recording.
#[derive(Clone, Default)]
pub(crate) struct Recorded {
    pub cmds: Vec<Cmd>,
    /// Whether any `Cmd::Pipeline` in `cmds` binds a geometry pipeline, letting
    /// `exec::run` skip `geometry_groups` lookahead scans for non-geometry lists.
    pub has_geometry: bool,
}

#[implement(ID3D12GraphicsCommandList6)]
pub struct List {
    pub(crate) device: ID3D12Device2,
    pub(crate) kind: D3D12_COMMAND_LIST_TYPE,
    /// Shared with the `ExecuteCommandLists` encoding them, where
    /// `submit::lean` (copied for it otherwise); recording again after
    /// that copies them only if that is still going on.
    pub(crate) cmds: Mutex<std::sync::Arc<Recorded>>,
    /// The epoch the recorded commands hold open from the first until the
    /// list is executed, reset or dropped (`TARPON_GPU_RELEASE_EXACT=1`):
    /// they name objects by raw handles, which nothing keeps alive until the
    /// `ExecuteCommandLists` that encodes them (`epochs`). Not for bundles.
    pub(crate) epoch: Mutex<epochs::Scope>,
}

impl Drop for List {
    fn drop(&mut self) {
        private::drop_all(std::ptr::from_ref(self) as usize);
    }
}

#[implement(ID3D12Fence)]
pub struct Fence {
    pub(crate) device: ID3D12Device2,
    pub(crate) value: Mutex<(u64, Vec<(u64, HANDLE)>)>,
    /// The highest value a queue or the CPU asked it to reach, for the
    /// stall report (`submit::watch`).
    pub(crate) asked: std::sync::atomic::AtomicU64,
    /// Its side on the GPU between lanes (`lanes`).
    pub(crate) gpu: Mutex<lanes::FenceGpu>,
    /// `value.0` for `GetCompletedValue` without the lock
    /// (`TARPON_FENCE_EARLY=poll`), set once a reach has set its events;
    /// while `reaching`, the lock is taken instead.
    pub(crate) completed: std::sync::atomic::AtomicU64,
    pub(crate) reaching: std::sync::atomic::AtomicBool,
    /// `TARPON_FENCE_LATENCY`: when the last reach that raised it set its
    /// events (`fencetime::qpc_ns`), and the highest value a
    /// `GetCompletedValue` has seen since.
    pub(crate) set_ns: std::sync::atomic::AtomicU64,
    pub(crate) polled: std::sync::atomic::AtomicU64,
}

#[implement(ID3D12DescriptorHeap)]
pub struct Heap {
    pub(crate) device: ID3D12Device2,
    pub(crate) desc: D3D12_DESCRIPTOR_HEAP_DESC,
    /// The Metal buffer of a shader-visible heap (0 for CPU-only ones).
    pub(crate) buffer: Handle,
    pub(crate) gpu: u64,
    pub(crate) slots: &'static Slots,
}

impl Drop for Heap {
    fn drop(&mut self) {
        private::drop_all(std::ptr::from_ref(self) as usize);
    }
}

#[implement(ID3D12Resource, ID3DDestructionNotifier)]
pub struct Resource {
    pub(crate) device: ID3D12Device2,
    pub(crate) desc: D3D12_RESOURCE_DESC,
    pub(crate) buffer: Handle,
    pub(crate) gpu: u64,
    pub(crate) cpu: *mut u8,
    /// A texture's Metal texture and resource ID, mip levels, array slices
    /// and Metal pixel format (0 for buffers).
    pub(crate) texture: Handle,
    pub(crate) texture_id: u64,
    pub(crate) mips: u32,
    pub(crate) slices: u32,
    pub(crate) format: u32,
    /// A buffer placed in existing memory: its wrapped range's key
    /// (`memheap`), which owns the Metal buffer; 0 otherwise.
    pub(crate) wrapped: usize,
    /// Where the resource starts in its Metal buffer (nonzero for a buffer
    /// placed inside a range already wrapped): every offset into the
    /// resource is this much further into `buffer`.
    pub(crate) base: u64,
    /// A resource of [`tiles`] (a buffer placed in a heap, a reserved
    /// buffer): what it holds, released when it goes; `None` otherwise.
    pub(crate) tiles: Option<tiles::Held>,
    /// The destruction callback a counted buffer (`tarpon-gpu`'s `memtel`)
    /// registers, with its data; fired as the resource drops, whoever let it
    /// go last. D3D12 registers one per resource; the first registration
    /// stands.
    pub(crate) destroyed: std::sync::OnceLock<(PFN_DESTRUCTION_CALLBACK, *const c_void)>,
}

#[implement(ID3D12RootSignature)]
pub struct RootSignature {
    pub(crate) device: ID3D12Device2,
    pub(crate) parsed: root::Parsed,
}

#[implement(ID3D12PipelineState)]
pub struct Pipeline {
    pub(crate) device: ID3D12Device2,
    pub(crate) pso: Handle,
    /// A compute pipeline's twin that an indirect command buffer's commands
    /// may run (`TARPON_D3D12_ICB=1`, `icb`); 0 where there is none.
    pub(crate) icb_pso: Handle,
    pub(crate) threads: [u64; 3],
    /// The top-level argument buffer's entries, one per root parameter in
    /// order: (byte offset, size).
    pub(crate) args: Vec<(u64, u64)>,
    pub(crate) args_len: u64,
    /// The table of the root signature's static samplers and where the
    /// argument buffer points to it: (byte offset, GPU address, buffer).
    pub(crate) static_samplers: Option<(u64, u64, Handle)>,
    /// What its root signature lets a dispatch reach (`g2`).
    pub(crate) access: g2::RootAccess,
    /// Its stages by DXIL digest (`cs 0123…`, `vs … ps …`), for the log.
    pub(crate) name: String,
    /// A graphics pipeline's drawing state (`None` for compute).
    pub(crate) graphics: Option<Box<graphics::Graphics>>,
}

/// A blob: what `D3D12SerializeVersionedRootSignature` hands out.
#[implement(ID3DBlob)]
pub struct Blob(pub Vec<u8>);

impl ID3DBlob_Impl for Blob_Impl {
    fn GetBufferPointer(&self) -> *mut c_void {
        self.0.as_ptr().cast_mut().cast()
    }
    fn GetBufferSize(&self) -> usize {
        self.0.len()
    }
}

mod ab;
pub use ab::TarponAbSetPhase;
mod actions;
mod alias;
pub mod archive;
mod cache;
mod cmds;
mod debug;
mod draw;
pub mod dxgi;
mod entry;
mod exact;
mod exec;
mod external;
pub use external::TarponMetalRecord;
mod features;
pub mod fencetime;
mod fencewake;
mod formats;
mod frametimes;
mod depgraph;
mod g2;
pub mod gpu_views;
mod graphics;
pub mod hand;
pub mod heaps;
pub mod hud;
mod icb;
mod indirect;
mod keeper;
mod kernels;
mod labels;
mod lanes;
mod memheap;
mod msvc;
mod mtl4;
mod order;
mod parallel;
mod preencode;
mod rtprobe;
pub use rtprobe::{TarponRtProbe, TarponRtProbeRegister};
pub use preencode::{
    TarponInPreEncode, TarponPreEncode, TarponPreEncodeTaint, TarponRtPieceCount, TarponRtTxRegister, preencode_buffers, preencode_counts, preencode_outstanding,
};
pub mod patches;
mod pipeline;
mod pool_gate;
mod private;
mod prof;
pub mod queues;
mod recycle;
mod repeat;
mod residency;
mod resource;
pub mod root;
mod shader2;
mod submit;
pub mod swapchain;
mod textures;
mod tiles;
pub mod timeline;
mod views;
mod waitsites;

/// Hands `object` out as the interface `riid` names into `out`.
pub(crate) fn hand_out<I: Interface>(
    object: I,
    riid: *const GUID,
    out: *mut *mut c_void,
) -> windows_core::Result<()> {
    if out.is_null() {
        return Err(E_POINTER.into());
    }
    // Methods returning structures return their buffer, as MSVC-built
    // callers read them (`msvc`).
    msvc::fit(object.as_raw(), &I::IID);
    // SAFETY: a valid interface and the caller's out-pointer.
    unsafe { object.query(riid, out) }.ok()
}

/// Writes the Metal pipelines added to the pipeline archive since its last
/// write (`TARPON_D3D12_PIPELINE_ARCHIVE`, [`archive`]); nothing without
/// it. Tarpon calls it where it saves its pipeline cache, as a run or a
/// pre-build ends.
#[unsafe(no_mangle)]
pub extern "system" fn TarponPipelineArchiveWrite() {
    archive::write_at_end();
}

/// `TarponExecuteHeld`: `ExecuteCommandLists` of `count` lists on `queue`
/// (none: only the hold begins), encoded now and held uncommitted, with the
/// signals after them and whatever is submitted after them on any queue,
/// until [`TarponRelease`] (or a watchdog after 2 s from the hold's start,
/// with an error line). It begins once an encoding under way has finished,
/// so nothing submitted before it is held. Work submitted during the hold
/// that must see the GPU done with what came before (records read on the
/// CPU, a buffer UAV clear on the CPU, a tile mapping waited for on the
/// CPU) and presents wait for the release, in the call that submitted them
/// ([`TarponHoldState`] 2): never from the thread that releases. `S_FALSE`
/// (nothing executed) where holds do not work here (`TARPON_D3D12_SYNC`,
/// no `MTLFence`, the profile, the trace, one list at a time) or one lasts
/// already.
///
/// # Safety
/// `queue` is a live `ID3D12CommandQueue` of ours; `lists` holds `count`
/// entries (or is null where `count` is 0).
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponExecuteHeld(
    queue: *mut c_void,
    lists: *const Option<ID3D12CommandList>,
    count: u32,
) -> HRESULT {
    let Some(gpu) = gpu() else {
        return E_FAIL;
    };
    if queue.is_null() || (lists.is_null() && count > 0) {
        return E_POINTER;
    }
    // SAFETY: by the caller.
    let Some(q) = (unsafe { ID3D12CommandQueue::from_raw_borrowed(&queue) }) else {
        return E_POINTER;
    };
    let lists: &[Option<ID3D12CommandList>] = if count == 0 {
        &[]
    } else {
        // SAFETY: by the caller.
        unsafe { std::slice::from_raw_parts(lists, count as usize) }
    };
    let at = q.cast_object_ref::<Queue>().map_or(0, |o| std::ptr::from_ref(o) as usize);
    // SAFETY: lists of the caller's, on our queue.
    let held = submit::execute_held(gpu, false, at, || unsafe { q.ExecuteCommandLists(lists) });
    if held { S_OK } else { S_FALSE }
}

/// `TarponEpochBegin`: an epoch (`epochs`) for work of the layer above
/// that is prepared but not yet handed to `ExecuteCommandLists`
/// (`TARPON_GPU_RELEASE_EXACT=1`). An object let go while it is open
/// waits for it to end, then for the work sent by then. 0 where the layer
/// above's release is not exact: nothing to end.
#[unsafe(no_mangle)]
pub extern "system" fn TarponEpochBegin() -> u64 {
    epochs::begin_external()
}

/// `TarponEpochEnd`: ends the epoch `TarponEpochBegin` returned (0 is
/// ignored).
#[unsafe(no_mangle)]
pub extern "system" fn TarponEpochEnd(epoch: u64) {
    epochs::end_external(epoch);
}

/// `TarponRelease`: commits what is held, in order, after the residency
/// set took in what was made since; `S_FALSE` if nothing was held (the
/// watchdog released it).
///
/// # Safety
/// `queue` is null or a live `ID3D12CommandQueue` of ours (holds are one
/// for all queues).
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponRelease(queue: *mut c_void) -> HRESULT {
    let _ = queue;
    let Some(gpu) = gpu() else {
        return E_FAIL;
    };
    if submit::release_held(gpu) {
        S_OK
    } else {
        S_FALSE
    }
}

/// `TarponExecuteHeldParked`: as [`TarponExecuteHeld`] with no lists, for a
/// flight parked behind a landing (`TARPON_PARK_HELD=1`): the hold begins,
/// the staging queue's batches and signals go past it, and the other
/// batches leave the view and heap writes queued before their head to
/// [`TarponReleaseParked`].
///
/// # Safety
/// `queue` is a live `ID3D12CommandQueue` of ours.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponExecuteHeldParked(queue: *mut c_void) -> HRESULT {
    let Some(gpu) = gpu() else {
        return E_FAIL;
    };
    if queue.is_null() {
        return E_POINTER;
    }
    // SAFETY: by the caller.
    let Some(q) = (unsafe { ID3D12CommandQueue::from_raw_borrowed(&queue) }) else {
        return E_POINTER;
    };
    let at = q.cast_object_ref::<Queue>().map_or(0, |o| std::ptr::from_ref(o) as usize);
    // SAFETY: no lists.
    let held = submit::execute_held(gpu, true, at, || unsafe { q.ExecuteCommandLists(&[]) });
    if held { S_OK } else { S_FALSE }
}

/// `TarponReleaseParked`: the release of a hold begun by
/// [`TarponExecuteHeldParked`], after the view and heap writes queued since
/// reached the GPU ahead of the held work. `S_FALSE` if nothing was held.
///
/// # Safety
/// `queue` is a live `ID3D12CommandQueue` of ours.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponReleaseParked(queue: *mut c_void) -> HRESULT {
    let Some(gpu) = gpu() else {
        return E_FAIL;
    };
    if queue.is_null() {
        return E_POINTER;
    }
    // SAFETY: by the caller.
    let Some(q) = (unsafe { ID3D12CommandQueue::from_raw_borrowed(&queue) }) else {
        return E_POINTER;
    };
    let Ok(ours) = q.cast_object_ref::<Queue>() else {
        return E_INVALIDARG;
    };
    let at = std::ptr::from_ref(ours) as usize;
    if submit::release_parked(gpu, at, ours.lane) {
        S_OK
    } else {
        S_FALSE
    }
}

/// `TarponReleaseParkedRecover`: [`TarponReleaseParked`] for a watchdog of
/// the layer above: what other queues sent during the hold (the landing's
/// staging copies) commits first, then the held flight, so the order is the
/// one the old flow had. Counted and logged as an error.
///
/// # Safety
/// `queue` is a live `ID3D12CommandQueue` of ours.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponReleaseParkedRecover(queue: *mut c_void) -> HRESULT {
    let Some(gpu) = gpu() else {
        return E_FAIL;
    };
    if queue.is_null() {
        return E_POINTER;
    }
    // SAFETY: by the caller.
    let Some(q) = (unsafe { ID3D12CommandQueue::from_raw_borrowed(&queue) }) else {
        return E_POINTER;
    };
    let Ok(ours) = q.cast_object_ref::<Queue>() else {
        return E_INVALIDARG;
    };
    let at = std::ptr::from_ref(ours) as usize;
    if submit::release_parked_recover(gpu, at, ours.lane, "the tarpon-gpu park watchdog") {
        S_OK
    } else {
        S_FALSE
    }
}

/// `TarponBypassBegin`: from now on this thread's batches commit past a
/// parked hold, and it may borrow the encoder lock of a holder waiting for
/// the release (the release path's mapping and copies, in their old place
/// ahead of the held flight). Returns what [`TarponBypassEnd`] takes.
#[unsafe(no_mangle)]
pub extern "system" fn TarponBypassBegin() -> u32 {
    let g = submit::bypass();
    let prev = g.was();
    std::mem::forget(g);
    u32::from(prev)
}

/// `TarponBypassEnd`: ends [`TarponBypassBegin`].
#[unsafe(no_mangle)]
pub extern "system" fn TarponBypassEnd(prev: u32) {
    drop(submit::Bypass::restore(prev != 0));
}

/// `TarponSetStagingQueue`: registers `queue` as tarpon-gpu's texture
/// staging queue, whether or not `SetName` is acted on by the layer above
/// (it is only with DRED on). Without it a park hold holds the landing's own
/// staging copies and their signal back. `E_INVALIDARG` if `queue` is not ours.
///
/// # Safety
/// `queue` is a live `ID3D12CommandQueue`.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponSetStagingQueue(queue: *mut c_void) -> HRESULT {
    if queue.is_null() {
        return E_POINTER;
    }
    // SAFETY: by the caller.
    let Some(q) = (unsafe { ID3D12CommandQueue::from_raw_borrowed(&queue) }) else {
        return E_POINTER;
    };
    let Ok(ours) = q.cast_object_ref::<Queue>() else {
        return E_INVALIDARG;
    };
    ours.register_staging();
    S_OK
}

/// `TarponIsStagingQueue`: 1 if `queue` is the queue registered as
/// tarpon-gpu's texture staging queue (`TarponSetStagingQueue`), else 0.
/// For tests and the report.
///
/// # Safety
/// `queue` is a live `ID3D12CommandQueue`.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponIsStagingQueue(queue: *mut c_void) -> u32 {
    if queue.is_null() {
        return 0;
    }
    // SAFETY: by the caller.
    let Some(q) = (unsafe { ID3D12CommandQueue::from_raw_borrowed(&queue) }) else {
        return 0;
    };
    let Ok(ours) = q.cast_object_ref::<Queue>() else {
        return 0;
    };
    let registered = submit::STAGING_QUEUE.load(std::sync::atomic::Ordering::Acquire);
    u32::from(registered != 0 && registered == std::ptr::from_ref(ours) as usize)
}

/// `TarponParkHeldReady`: 0 where a flight may be encoded ahead under a
/// parked hold; else why not (1: the residency set is off, so encodes read
/// the heaps' resource lists; 2: `TARPON_D3D12_CLEARS_RUNS` reads them for
/// the kept clears; 3: the staging queue is not registered
/// (`TarponSetStagingQueue`), so a hold would hold the landing's own copies).
#[unsafe(no_mangle)]
pub extern "system" fn TarponParkHeldReady() -> u32 {
    if submit::STAGING_QUEUE.load(std::sync::atomic::Ordering::Acquire) == 0 {
        return 3;
    }
    if !residency::active() {
        return 1;
    }
    if submit::clears_runs() != submit::ClearsRuns::Off {
        return 2;
    }
    0
}

/// `TarponParkHeldCounts`: fills `out[0..26]` with the parked-hold counters
/// (`submit::pc`), each reset by the call.
///
/// # Safety
/// `out` points to 26 writable `u64` (`submit::PARK_COUNTERS`).
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponParkHeldCounts(out: *mut u64) {
    for (i, c) in submit::PARK_COUNTS.iter().enumerate() {
        // SAFETY: by the caller.
        unsafe { out.add(i).write(c.swap(0, std::sync::atomic::Ordering::Relaxed)) };
    }
}

/// `TarponParkPoolCounts`: fills `out[0..32]` with the counters of the held encode's wait for the pre-encode
/// pool, its loans (`TARPON_PARK_LEND_POOL`, `TARPON_PARK_STREAM`) and the pool's own time
/// (`submit::pl`), each reset by the call.
///
/// # Safety
/// `out` points to 32 writable `u64` (`submit::POOL_COUNTERS`).
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponParkPoolCounts(out: *mut u64) {
    for (i, c) in submit::POOL_COUNTS.iter().enumerate() {
        // SAFETY: by the caller.
        unsafe { out.add(i).write(c.swap(0, std::sync::atomic::Ordering::Relaxed)) };
    }
}

/// Both exports of the queue wait for a CPU-signalled fence.
unsafe fn queue_wait_cpu(queue: *mut c_void, fence: *mut c_void, value: u64, own_lane: bool) -> HRESULT {
    let Some(gpu) = gpu() else {
        return E_FAIL;
    };
    if queue.is_null() || fence.is_null() {
        return E_POINTER;
    }
    // SAFETY: by the caller.
    let (Some(q), Some(f)) = (
        unsafe { ID3D12CommandQueue::from_raw_borrowed(&queue) },
        unsafe { ID3D12Fence::from_raw_borrowed(&fence) },
    ) else {
        return E_POINTER;
    };
    let Ok(ours) = q.cast_object_ref::<Queue>() else {
        return E_INVALIDARG;
    };
    let at = std::ptr::from_ref(ours) as usize;
    match lanes::wait_cpu(gpu, ours.lane, at, f, value, own_lane) {
        Ok(true) => S_OK,
        Ok(false) => S_FALSE,
        Err(e) => e.code(),
    }
}

/// `TarponQueueWaitCpu`: the queue's work submitted from now on waits on
/// the GPU until `fence` reaches `value`, where the fence is one only the
/// CPU signals (`ID3D12Fence::Signal`). D3D12's `Wait` does nothing on the
/// GPU for such a fence on one lane (the queues' work runs in submission
/// order); this one holds the queue's later work on the GPU, so it can be
/// encoded and committed before the CPU signals. `S_OK` where the wait holds
/// on the GPU (or the fence reached the value already); `S_FALSE` where it
/// cannot (no shared events, work waited for piece by piece): the caller
/// waits on the CPU before it submits. tarpon-gpu's flights behind a
/// landing (`TARPON_FLIGHTS_OVERLAP=1`) use it.
///
/// # Safety
/// `queue` is a live `ID3D12CommandQueue` of ours and `fence` a live
/// `ID3D12Fence` of ours.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponQueueWaitCpu(
    queue: *mut c_void,
    fence: *mut c_void,
    value: u64,
) -> HRESULT {
    // SAFETY: by the caller.
    unsafe { queue_wait_cpu(queue, fence, value, false) }
}

/// `TarponQueueWaitCpuOwnLane`: as [`TarponQueueWaitCpu`], holding the
/// queue's own lane alone; the other lane's later work does not wait for
/// `fence` (what `TARPON_D3D12_CPU_WAIT_ALL_LANES=1` adds to the plain
/// call). The caller commits nothing to the other lane until `fence`
/// reaches `value`, other than the copies the CPU waits for before it
/// signals it (tarpon-gpu: `TARPON_STAGE_WAIT_OWN_LANE=1`: a landing's
/// texture staging); waits on the other lane for work behind this wait that
/// our own commits would make (the lane markers of a heap write) are held
/// back until then.
///
/// # Safety
/// As [`TarponQueueWaitCpu`].
#[unsafe(no_mangle)]
pub unsafe extern "system" fn TarponQueueWaitCpuOwnLane(
    queue: *mut c_void,
    fence: *mut c_void,
    value: u64,
) -> HRESULT {
    // SAFETY: by the caller.
    unsafe { queue_wait_cpu(queue, fence, value, true) }
}

/// `TarponSetMappingGate`: tarpon-gpu's gate for tile mappings
/// (`TARPON_PIPELAND=mapwait`, `tiles::reserved`): called with 1 before a
/// mapping takes the encoder lock (returns once it may go), with 0 under it
/// (only looks: 0 lets the lock go and asks again). None takes it back.
/// Returns 1.
#[unsafe(no_mangle)]
pub extern "system" fn TarponSetMappingGate(
    gate: Option<unsafe extern "system" fn(u32) -> u32>,
) -> u32 {
    tiles::reserved::set_gate(gate);
    1
}

/// `TarponHangReport`: prints what our D3D12 holds and waits for now (the
/// encoder lock, a hold, each lane's work in flight, the stall report):
/// tarpon-gpu's hang watchdog (`TARPON_HANG_DUMP=1`) calls it.
#[unsafe(no_mangle)]
pub extern "system" fn TarponHangReport() {
    submit::hang_report();
}

/// `TarponStagingLane`: 1 where the staging lane is made
/// (`TARPON_STAGING_LANE=1`, `lanes::STAGING`): the texture staging copies
/// of tarpon-gpu's staging queue run on a Metal queue of their own that no
/// wait on the other lanes stands ahead of.
#[unsafe(no_mangle)]
pub extern "system" fn TarponStagingLane() -> u32 {
    u32::from(lanes::staging_active())
}

/// `TarponHoldState`: 0 where no hold lasts, 1 while one does, 2 while one
/// does and an encoding waits for its release (the `ExecuteCommandLists` or
/// present it is in returns only after the release).
#[unsafe(no_mangle)]
pub extern "system" fn TarponHoldState() -> u32 {
    submit::hold_state()
}

/// `D3D12CreateDevice`: a device on the Mac's GPU, whatever adapter is named.
///
/// # Safety
/// `out` is null or valid for writing an interface pointer.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn D3D12CreateDevice(
    _adapter: *mut c_void,
    _level: D3D_FEATURE_LEVEL,
    riid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    let Some(gpu) = gpu() else {
        return E_FAIL;
    };
    if out.is_null() {
        // Asked only whether a device can be made.
        return S_FALSE;
    }
    let device: ID3D12Device3 = Device { gpu }.into();
    archive::device_made();
    match hand_out(device, riid, out) {
        Ok(()) => S_OK,
        Err(e) => e.code(),
    }
}

/// `D3D12SerializeVersionedRootSignature`: the description in our own format
/// ([`root`]).
///
/// # Safety
/// `desc` is a valid description; `blob` and `error` are null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn D3D12SerializeVersionedRootSignature(
    desc: *const D3D12_VERSIONED_ROOT_SIGNATURE_DESC,
    blob: *mut Option<ID3DBlob>,
    error: *mut Option<ID3DBlob>,
) -> HRESULT {
    if !error.is_null() {
        // SAFETY: by the caller.
        unsafe { error.write(None) };
    }
    if desc.is_null() || blob.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: by the caller.
    match unsafe { root::serialize(&*desc) } {
        Some(bytes) => {
            // SAFETY: by the caller.
            unsafe { blob.write(Some(Blob(bytes).into())) };
            S_OK
        }
        None => E_INVALIDARG,
    }
}

/// `D3D12SerializeRootSignature` (version 1.0).
///
/// # Safety
/// As [`D3D12SerializeVersionedRootSignature`].
#[unsafe(no_mangle)]
pub unsafe extern "system" fn D3D12SerializeRootSignature(
    desc: *const D3D12_ROOT_SIGNATURE_DESC,
    _version: D3D_ROOT_SIGNATURE_VERSION,
    blob: *mut Option<ID3DBlob>,
    error: *mut Option<ID3DBlob>,
) -> HRESULT {
    if desc.is_null() {
        return E_INVALIDARG;
    }
    let versioned = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_0,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            // SAFETY: by the caller.
            Desc_1_0: unsafe { *desc },
        },
    };
    // SAFETY: a valid description; the caller's out-pointers.
    unsafe { D3D12SerializeVersionedRootSignature(&versioned, blob, error) }
}

/// `D3D12GetDebugInterface`: no debug layer.
///
/// # Safety
/// `out` is null or writable.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn D3D12GetDebugInterface(
    _riid: *const GUID,
    out: *mut *mut c_void,
) -> HRESULT {
    if !out.is_null() {
        // SAFETY: by the caller.
        unsafe { out.write(std::ptr::null_mut()) };
    }
    E_NOINTERFACE
}

/// The LUID of DXGI's first adapter: the Mac's GPU as Wine's DXGI names it,
/// so that callers can find the adapter of this device by its LUID.
pub(crate) fn adapter_luid() -> LUID {
    static LUID_OF: OnceLock<LUID> = OnceLock::new();
    *LUID_OF.get_or_init(|| {
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIFactory1};
        // SAFETY: plain DXGI queries.
        unsafe {
            CreateDXGIFactory1::<IDXGIFactory1>()
                .and_then(|f| f.EnumAdapters1(0))
                .and_then(|a| a.GetDesc1())
                .map(|d| d.AdapterLuid)
                .unwrap_or_default()
        }
    })
}

/// Tile mappings (`UpdateTileMappings`, `CopyTileMappings`) whose command
/// buffers are done since the last call: how many, the milliseconds each was
/// at the head of our queue on average and at most, and how many took
/// `TARPON_D3D12_TILES_SLOW_MS` (100) or more, each of which was told
/// (`tiles::reserved::trace`). For tests and reports.
pub fn tile_mapping_times() -> (u64, f64, f64, u64) {
    tiles::reserved::trace::times()
}

/// `TARPON_D3D12_INDIRECT_SCOPE=1` (off by default; it matters with
/// `TARPON_D3D12_INDIRECT_ENCODERS=0` and
/// `TARPON_D3D12_DISPATCH_BARRIERS=d3d12`): an indirect dispatch in the open
/// compute encoder goes behind a memory barrier only where a resource
/// barrier came since the last dispatch, or a kernel of ours wrote its
/// records, not always. D3D12 lets a dispatch read as arguments what earlier
/// work wrote only behind a barrier of that buffer (a transition to
/// `INDIRECT_ARGUMENT`, or an unordered-access barrier), and Tarpon's own
/// kernels that rewrite records put one behind them. Grand Theft Auto VI
/// dispatches about 960 times a frame from records, each behind a memory
/// barrier of its own without the switch.
pub(crate) fn indirect_scope() -> bool {
    static SW: ab::Switch = ab::Switch::new("TARPON_D3D12_INDIRECT_SCOPE");
    note_scope_switch("TARPON_D3D12_INDIRECT_SCOPE", "an indirect dispatch goes behind a memory barrier only where a barrier came");
    SW.on()
}

/// Says once that a scope switch is asked for (in the environment or named in `TARPON_AB`).
fn note_scope_switch(name: &str, what: &str) {
    static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.iter().any(|n| n == name) {
        return;
    }
    said.push(name.to_string());
    let listed = std::env::var("TARPON_AB").is_ok_and(|v| v.split(',').any(|n| n.trim().split(':').next() == Some(name)));
    if listed || std::env::var(name).is_ok_and(|v| v == "1") {
        let line = format!("tarpon-d3d12: {what} ({name}{})", if listed { ", toggled by TARPON_AB" } else { "=1" });
        tracing::info!("{line}");
        eprintln!("{line}");
    }
}

/// The memory barriers put between two dispatches of one compute encoder so
/// far, by cause: behind a kernel of ours, a resource barrier, a UAV clear,
/// an indirect dispatch's own (for its records), a list's start, a barrier
/// naming a buffer the dispatch binds (`TARPON_D3D12_NAMED_BARRIERS`),
/// every dispatch (`TARPON_D3D12_DISPATCH_BARRIERS` other than `d3d12`).
/// For tests.
pub fn dispatch_barriers_by_cause() -> [u64; 7] {
    submit::dispatch_barriers_ever()
}

/// The G2 counters since the start (`TARPON_G2_COUNT=1`), for tests, in
/// the order of `g2::C`; [`G2_INDEX`] names the ones tests read.
pub fn g2_counts() -> Vec<u64> {
    g2::snapshot()
}

/// Indices into [`g2_counts`]: compute encoders ended, dispatches in them,
/// dispatches after the first of an encoder, barriers called for and not,
/// none before and called for, none before and not called for, dispatches
/// that overlap the one before, encoders opened concurrent.
pub const G2_INDEX: [usize; 9] = [
    g2::C::Encoders as usize,
    g2::C::Dispatches as usize,
    g2::C::Second as usize,
    g2::C::Needed as usize,
    g2::C::Unneeded as usize,
    g2::C::Missing as usize,
    g2::C::Independent as usize,
    g2::C::Overlapped as usize,
    g2::C::ConcurrentEncoders as usize,
];

/// The render passes' counts so far, for tests: clear-only passes, clears a
/// pass took as its load action and kept clears made passes that share them
/// (`TARPON_D3D12_CLEARS_AHEAD`), kernel runs for geometry pipelines'
/// groups (`TARPON_D3D12_GROUPS_AHEAD`), draw passes opened again on the
/// targets of the pass before, and those of them behind compute.
#[doc(hidden)]
pub fn test_pass_counts() -> [u64; 6] {
    use submit::{S, ever};
    [
        ever(S::ClearPasses),
        ever(S::ClearsFolded),
        ever(S::ClearsMerged),
        ever(S::GeometryGroupRuns),
        ever(S::PassesReopened),
        ever(S::ReopenedAfterCompute),
    ]
}

/// Tests: clears dropped so far because the lists replace what they clear
/// before anything reads it (`TARPON_PASS_ACTIONS=1`).
#[doc(hidden)]
pub fn test_clears_dropped() -> u64 {
    actions::dropped_ever()
}

/// Tests: the render passes that ended so far, by cause: other, barrier,
/// compute, copy, next pass, next clear, clear done, our kernel, submit,
/// external (`TARPON_G3_COUNT=1`).
#[doc(hidden)]
pub fn test_pass_ends() -> [u64; 10] {
    actions::ends_ever()
}

/// Tests: attachments of passes so far that nothing read before a discard
/// or clear replaced them, and of them those left unstored
/// (`TARPON_D3D12_DISCARD_STORES`; counted where it or
/// `TARPON_FRAME_BUDGET` is on).
#[doc(hidden)]
pub fn test_stores_unneeded() -> (u64, u64) {
    actions::totals()
}

/// Tests: `ExecuteIndirect` runs so far taken as an indirect command buffer
/// and their records (`TARPON_D3D12_ICB=1`).
#[doc(hidden)]
pub fn test_icb_runs() -> (u64, u64) {
    (
        submit::ever(submit::S::IcbRuns),
        submit::ever(submit::S::IcbRecords),
    )
}

/// Tests: dispatches so far encoded ahead of the pass they stood in
/// (`TARPON_D3D12_DISPATCHES_AHEAD`).
#[doc(hidden)]
pub fn test_dispatches_hoisted() -> u64 {
    submit::ever(submit::S::DispatchesHoisted)
}

/// Tests: attachments so far that were memoryless candidates and, of them,
/// those left unstored (`TARPON_D3D12_MEMORYLESS=1`; counted where it is on).
#[doc(hidden)]
pub fn test_memoryless() -> (u64, u64) {
    actions::memoryless_totals()
}

/// Tests: nanoseconds the GPU ran our command buffers so far (those whose
/// completion was seen).
#[doc(hidden)]
pub fn test_gpu_busy_ns() -> u64 {
    submit::ever(submit::S::GpuBusyNs)
}

/// Committed buffers taken again from the pool so far
/// (`TARPON_D3D12_BUFFER_POOL`). For tests.
pub fn buffers_taken_again() -> u64 {
    recycle::TAKEN_TOTAL.load(std::sync::atomic::Ordering::Relaxed)
}

/// Committed buffers made and taken again so far, in words. For benches.
pub fn buffer_counts() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    format!(
        "{} committed buffers made, {} taken again, {:.0} MB zeroed beside in {:.1} ms",
        recycle::MADE_TOTAL.load(Relaxed),
        recycle::TAKEN_TOTAL.load(Relaxed),
        recycle::ZEROED_BYTES_TOTAL.load(Relaxed) as f64 / (1 << 20) as f64,
        recycle::ZEROED_NS_TOTAL.load(Relaxed) as f64 / 1e6
    )
}

/// Tests: so far, barriers of named buffers taken per buffer
/// (`TARPON_D3D12_NAMED_BARRIERS=1`), those of them whose buffers no
/// dispatch since the encoder's last memory barrier had bound, and the
/// dispatches such a barrier put behind a memory barrier; and whether the
/// switch is on.
#[doc(hidden)]
/// Memory barriers left out since the start by `TARPON_D3D12_INDIRECT_SCOPE` and `TARPON_D3D12_BARRIER_SCOPE`
/// (for tests and reports).
pub fn scope_skipped() -> (u64, u64) {
    use submit::{S, ever};
    (ever(S::IndirectScopeSkipped), ever(S::BarrierScopeSkipped))
}

pub fn test_named_barriers() -> ([u64; 3], bool) {
    use submit::{S, ever};
    (
        [
            ever(S::NamedBarriers),
            ever(S::NamedBarriersApart),
            ever(S::NamedWaits),
        ],
        named_barriers(),
    )
}

/// Metal buffers a descriptor was ever written over ([`views::write`]), as
/// bits by a hash of the handle: a buffer whose bit is clear is reached by
/// shaders only through root views and as indirect arguments. Bits are
/// never cleared and two buffers may share one, which only makes a buffer
/// count as viewed that is not.
static VIEWED: [std::sync::atomic::AtomicU64; 1 << 14] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 1 << 14];

fn viewed_bit(buffer: Handle) -> (usize, u64) {
    let h = (buffer >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 44;
    ((h >> 6) as usize & ((1 << 14) - 1), 1 << (h & 63))
}

/// A descriptor names `buffer` from now on.
pub(crate) fn note_viewed(buffer: Handle) {
    if buffer != 0 {
        let (word, bit) = viewed_bit(buffer);
        if VIEWED[word].load(std::sync::atomic::Ordering::Relaxed) & bit == 0 {
            VIEWED[word].fetch_or(bit, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Whether a descriptor may name `buffer` ([`VIEWED`]).
pub(crate) fn maybe_viewed(buffer: Handle) -> bool {
    let (word, bit) = viewed_bit(buffer);
    VIEWED[word].load(std::sync::atomic::Ordering::Relaxed) & bit != 0
}

/// `TARPON_D3D12_NAMED_BARRIERS=1` (off by default): a resource barrier
/// that names buffers (their transitions, or unordered-access barriers of
/// them, and nothing else beside unordered writes) orders only the
/// dispatches that bind one of those buffers, where no descriptor was ever
/// written over them: such a buffer is reached only through root views and
/// as indirect arguments, both of which a dispatch names by address. The
/// barrier then puts a memory barrier before the next dispatch that binds
/// one of the buffers, and only if a dispatch since the last memory
/// barrier of the encoder bound it; every other dispatch goes on beside
/// the ones before. So two dispatches that touch a named buffer still have
/// the barrier between them, as D3D12 orders them; the host layer's own
/// kernels (indirect clamp passes), whose buffers no title shader reaches,
/// no longer end the run of the title's dispatches. Only where every
/// encoder waits for the one before (`order::Mode::Chain`), and not where
/// heap entries are also written on the GPU (`patches::on`), which are not
/// seen here.
pub(crate) fn named_barriers() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_D3D12_NAMED_BARRIERS").is_ok_and(|v| v == "1")
            && order::mode() == order::Mode::Chain
            && !patches::on();
        if on {
            let line = "tarpon-d3d12: a barrier naming buffers no descriptor names orders only the dispatches that bind them (TARPON_D3D12_NAMED_BARRIERS=1)";
            tracing::info!("{line}");
            eprintln!("{line}");
        }
        on
    })
}

/// Parts of submissions encoded on threads of ours so far
/// (`TARPON_D3D12_ENCODE_THREADS`). For tests.
pub fn encoded_parts() -> u64 {
    parallel::PARTS_ON_WORKERS.load(std::sync::atomic::Ordering::Relaxed)
}

/// `TARPON_D3D12_UNTRACKED=1` (off by default; after Zebeast's 99664e5f5):
/// every buffer and texture made here is left out of Metal's hazard
/// tracking. Metal's tracking orders encoders that touch one tracked
/// resource; ours already orders every encoder behind the one before
/// through the fence each waits for and updates (`order`, Chain), so no
/// read overtakes a write D3D12 ordered. With
/// `TARPON_D3D12_ENCODER_ORDER=d3d12` only D3D12's barriers order
/// encoders, and the tracking that still held encoders of one resource
/// apart goes with this switch: those two together are not shown exact.
/// The options bit ([`tarpon_metal::HAZARD_UNTRACKED`]), or 0.
pub(crate) fn untracked() -> u64 {
    static BIT: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *BIT.get_or_init(|| {
        if std::env::var("TARPON_D3D12_UNTRACKED").is_ok_and(|v| v == "1") {
            let line = "tarpon-d3d12: buffers and textures made untracked by Metal (TARPON_D3D12_UNTRACKED=1)";
            tracing::info!("{line}");
            eprintln!("{line}");
            tarpon_metal::HAZARD_UNTRACKED
        } else {
            0
        }
    })
}

/// `TARPON_D3D12_BARRIER_SCOPE=1` (off by default): in a compute encoder
/// whose dispatches overlap (`TARPON_D3D12_DISPATCH_BARRIERS=d3d12`), a
/// resource barrier puts a memory barrier before the next dispatch only
/// where it is behind something a dispatch may have written: an
/// unordered-access or aliasing barrier, or a transition out of
/// `UNORDERED_ACCESS` or `COMMON` (`Cmd::Barrier::after_writes`). A
/// transition out of any other state (render target, depth, copy
/// destination, shader resource) names a resource no dispatch of the
/// encoder wrote: what wrote it ran in an earlier encoder, which the fence
/// already puts first. Without the switch every barrier ends the run of
/// overlapping dispatches: in Grand Theft Auto VI 4,750 dispatches a frame
/// run in 1,540 such runs (run mt343), and compute is 32 of the GPU's 44
/// profiled ms.
pub(crate) fn barrier_scope() -> bool {
    static SW: ab::Switch = ab::Switch::new("TARPON_D3D12_BARRIER_SCOPE");
    note_scope_switch("TARPON_D3D12_BARRIER_SCOPE", "only barriers behind unordered writes stand between dispatches");
    SW.on()
}

#[cfg(test)]
mod viewed_tests {
    /// A buffer a descriptor was written over counts as viewed from then
    /// on; one that was not does not (unless it shares the other's bit).
    #[test]
    fn a_buffer_a_descriptor_names_counts_as_viewed() {
        let (a, b) = (0x7f00_1234_5670u64, 0x7f00_9abc_def0u64);
        assert_ne!(super::viewed_bit(a), super::viewed_bit(b));
        assert!(!super::maybe_viewed(a));
        super::note_viewed(a);
        assert!(super::maybe_viewed(a));
        assert!(!super::maybe_viewed(b));
        super::note_viewed(0);
    }
}

#[cfg(test)]
mod queue_depth_tests {
    use super::parse_queue_depth;

    #[test]
    fn depth_defaults_to_64_and_is_clamped() {
        assert_eq!(parse_queue_depth(None), 64);
        assert_eq!(parse_queue_depth(Some("junk")), 64);
        assert_eq!(parse_queue_depth(Some("512")), 512);
        assert_eq!(parse_queue_depth(Some("1")), 16);
        assert_eq!(parse_queue_depth(Some("99999")), 4096);
    }
}
