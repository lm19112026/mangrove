//! Tiles (#1013): Metal 4 placement heaps and
//! placement sparse buffers, for D3D12's CPU-visible heaps, placed and
//! reserved buffers and `UpdateTileMappings` in `mangrove-d3d12`
//! (`MANGROVE_D3D12_TILES=1`). winemetal has none of it.
//!
//! - A heap is an `MTLHeap` of type placement, shared storage, untracked,
//!   whose `maxCompatiblePlacementSparsePageSize` is the page asked for,
//!   with one buffer placed over all of it at offset 0. That buffer is how
//!   the CPU (`contents`) and the GPU (`gpuAddress`) reach the heap's
//!   memory: a placed D3D12 buffer is a window into it, never a second
//!   Metal buffer over the same pages (#221).
//! - A sparse buffer (`newBufferWithLength:options:placementSparsePageSize:`,
//!   private storage: shared storage asserts and aborts the process) has no
//!   memory of its own: its pages are mapped onto heap pages with
//!   `updateBufferMappings:heap:operations:count:` on an
//!   `MTL4CommandQueue`. Pages never mapped read zero.
//! - An unmap is never a Metal unmap: after one, the GPU went on reading
//!   and writing the old heap page in later command buffers (the spike on
//!   #1013, B5). Unmapped pages are mapped over onto a zero
//!   page instead: one placement heap of [`ZERO_PAGES`] zeroed pages per
//!   device and page size, kept for good and made resident on every queue
//!   that unmaps (a residency set of its own added to the queue). The zero
//!   pages are mapped at many places at once, which is safe for reads only:
//!   work that WRITES through an unmapped range (D3D12 drops such writes)
//!   would write into them.
//! - Every queue of ours that maps (an `id<MTLCommandQueue>`) gets one
//!   `MTL4CommandQueue` and one `MTLSharedEvent`, made on first use. A
//!   mapping waits on that event for the work before it and signals it for
//!   the work after it; our queue's command buffers signal and wait on the
//!   same event ([`MAP`] commits a command buffer of its own that does
//!   both; [`MAP_ORDERED`] leaves it to the caller's command buffers,
//!   [`CMDBUF_SIGNAL`] and [`CMDBUF_WAIT`]). Both waits are needed: with
//!   only "the work after waits for the mapping", a later remap overtook
//!   earlier reads (the spike: 18,832 of 25,600 reads stale).
//! - The signal the mapping waits for has to come after every earlier
//!   piece of work that reaches the remapped pages has COMPLETED, not only
//!   after it was encoded: command buffers of one queue with untracked
//!   resources may overlap. [`MAP`]'s own command buffer signals only after
//!   everything committed before it completed (tested here with work still
//!   running when the mapping is asked for); a caller of [`CMDBUF_SIGNAL`]
//!   places the signal where that holds for its own work, as our D3D12
//!   does by ending the command buffer behind its chain fence.
//! - A mapping keeps the sparse buffer and the heaps it names until the
//!   event reaches its signal, so the caller may release its own references
//!   at once. They are let go on a later call for the same queue, or when
//!   the queue's state goes ([`QUEUE_RELEASE`]).
//!
//! Nothing here blocks on the GPU except [`WAIT`] and [`QUEUE_RELEASE`].

use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::sync::{LazyLock, Mutex};

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_getClass};

/// One request, as both sides lay it out (`mangrove_metal::TilesParams`).
#[repr(C)]
pub struct TilesParams {
    /// In: what to do ([`HEAP_CREATE`] and on).
    pub op: u32,
    /// In: the sparse page in bytes (16 KiB, 64 KiB or 256 KiB), for
    /// creations.
    pub page: u32,
    /// In: `id<MTLDevice>`, for creations.
    pub device: u64,
    /// In: bytes asked for; out: bytes made (rounded up to the page).
    pub size: u64,
    /// In and out: `id<MTLHeap>`.
    pub heap: u64,
    /// In and out: `id<MTLBuffer>`: the buffer over a whole heap, or a
    /// sparse buffer.
    pub buffer: u64,
    /// Out: the buffer's `gpuAddress`.
    pub gpu: u64,
    /// Out: the heap buffer's `contents`.
    pub cpu: u64,
    /// In: our `id<MTLCommandQueue>`.
    pub queue: u64,
    /// In: our `id<MTLCommandBuffer>`, with no encoder open.
    pub cmdbuf: u64,
    /// Out ([`EVENT`]): the queue's `id<MTLSharedEvent>`.
    pub event: u64,
    /// In ([`MAP_ORDERED`]): the value the mapping waits for (0: none).
    pub after: u64,
    /// In: the value signalled or waited for; out ([`MAP`]): the value the
    /// mapping signals; out ([`EVENT`]): the event's `signaledValue`.
    pub value: u64,
    /// In ([`WAIT`]): how long to wait.
    pub timeout_ms: u64,
    /// In: pages to map, in order, after the unmaps.
    pub ops: *const TileOp,
    pub op_count: u64,
    /// In: pages to unmap, first.
    pub unmaps: *const TileUnmap,
    pub unmap_count: u64,
    /// Out: why it failed, NUL-terminated.
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<TilesParams>() == 392);

impl TilesParams {
    /// A request for `op` with nothing else set.
    pub fn zeroed(op: u32) -> TilesParams {
        TilesParams {
            op,
            page: 0,
            device: 0,
            size: 0,
            heap: 0,
            buffer: 0,
            gpu: 0,
            cpu: 0,
            queue: 0,
            cmdbuf: 0,
            event: 0,
            after: 0,
            value: 0,
            timeout_ms: 0,
            ops: std::ptr::null(),
            op_count: 0,
            unmaps: std::ptr::null(),
            unmap_count: 0,
            error: [0; 256],
        }
    }
}

/// `count` pages of a sparse buffer from `buffer_page` on, mapped onto as
/// many pages of `heap` (an `id<MTLHeap>` of [`HEAP_CREATE`]) from
/// `heap_page` on (`mangrove_metal::TileOp`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TileOp {
    pub buffer_page: u64,
    pub heap: u64,
    pub heap_page: u64,
    pub count: u64,
}

/// `count` pages of a sparse buffer from `buffer_page` on, unmapped
/// (`mangrove_metal::TileUnmap`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct TileUnmap {
    pub buffer_page: u64,
    pub count: u64,
}

/// A placement heap of `size` bytes and the buffer over it: fills `heap`,
/// `buffer`, `gpu`, `cpu` and `size`.
pub const HEAP_CREATE: u32 = 0;
/// Releases `buffer` and `heap` of [`HEAP_CREATE`].
pub const HEAP_RELEASE: u32 = 1;
/// A placement sparse buffer of `size` bytes: fills `buffer`, `gpu` and
/// `size`.
pub const BUFFER_CREATE: u32 = 2;
/// Releases the sparse `buffer`.
pub const BUFFER_RELEASE: u32 = 3;
/// Maps `buffer`'s pages, ordered against `queue` by a command buffer of
/// its own committed there (it signals the work before, then waits for the
/// mapping): fills `value`, the value the mapping signals.
pub const MAP: u32 = 4;
/// Maps `buffer`'s pages after the queue's event reaches `after` (0: at
/// once), then signals `value`; commits nothing on `queue`.
pub const MAP_ORDERED: u32 = 5;
/// `encodeSignalEvent:value:` of the event of `cmdbuf`'s queue.
pub const CMDBUF_SIGNAL: u32 = 6;
/// `encodeWaitForEvent:value:` of the event of `cmdbuf`'s queue.
pub const CMDBUF_WAIT: u32 = 7;
/// Waits on the CPU, up to `timeout_ms`, for `queue`'s event to reach
/// `value`; fails on a timeout.
pub const WAIT: u32 = 8;
/// Fills `event` and `value` (its `signaledValue`) of `queue`.
pub const EVENT: u32 = 9;
/// Waits (up to 5 s) for `queue`'s last mapping, then lets its MTL4 queue,
/// event and kept objects go.
pub const QUEUE_RELEASE: u32 = 10;
/// As [`WAIT`], and while the event is late (not at `value` after `after`
/// ms, 50 if 0) tries the kicks `size` names ([`KICK_HEARTBEAT`] and on),
/// one every [`KICK_STAGE_MS`], and tells on stderr when each was made and
/// when the event got there: which of them, if any, gets a mapping going
/// that the MTL4 queue leaves lying (in a GTA run, mappings that wait for
/// nothing not made for 0.5 to 5 s, never reproduced natively).
pub const WAIT_KICKED: u32 = 11;

/// Kick: an empty command buffer committed on our queue.
pub const KICK_HEARTBEAT: u64 = 1;
/// Kick: an empty MTL4 command buffer committed on the MTL4 queue (nothing
/// else is ever committed there: only queue-level mappings and signals).
pub const KICK_MTL4_COMMIT: u64 = 2;
/// Kick (told only, changes nothing): one page of a sparse buffer of its
/// own mapped on a second MTL4 queue with an event of its own: whether
/// sparse mapping as such is held up, or the first MTL4 queue.
pub const KICK_SECOND_QUEUE: u64 = 4;
/// Kick: the late mapping's operations made again on the second MTL4 queue
/// (the same pages onto the same heap pages: whichever queue comes first,
/// the pages show the same).
pub const KICK_AGAIN: u64 = 8;
/// What a kick is given before the next.
pub const KICK_STAGE_MS: u64 = 100;

/// `MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked`.
const SHARED_UNTRACKED: u64 = 0x100;
/// `MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked`:
/// placement sparse buffers take nothing else.
const PRIVATE_UNTRACKED: u64 = 0x120;
/// Zeroed pages per zero heap: an unmapped run is mapped over onto up to
/// this many at a time.
pub const ZERO_PAGES: u64 = 16;
/// `MTLHeapTypePlacement`.
const HEAP_TYPE_PLACEMENT: i64 = 1;
/// `MTLSparseTextureMappingMode`.
const MODE_MAP: u64 = 0;

/// `MTL4UpdateSparseBufferMappingOperation`.
#[repr(C)]
#[derive(Clone, Copy)]
struct MappingOp {
    mode: u64,
    /// `NSRange` in pages: location, length.
    location: u64,
    length: u64,
    heap_offset: u64,
}

/// What one of our queues has here: its MTL4 queue and event, the last
/// value given out or seen, the objects kept for mappings in flight, and
/// the zero heaps' residency sets added to it.
/// A mapping asked for: the value it signals, its buffer, and its
/// operations by heap ([`Queue::asked`]).
type Asked = (u64, u64, Vec<(u64, Vec<MappingOp>)>);

struct Queue {
    mtl4: u64,
    event: u64,
    last: u64,
    kept: VecDeque<(u64, Vec<u64>)>,
    zeros: Vec<u64>,
    /// The last mapping asked for: the value it signals, its buffer, and
    /// its operations by heap ([`KICK_AGAIN`]; alive while `kept` has it).
    asked: Option<Asked>,
    /// What the kicks use, made at the first late mapping.
    kicks: Option<Kicks>,
    /// Late mappings so far: the kicks take turns going first.
    late: u64,
}

/// What [`WAIT_KICKED`]'s kicks use: an MTL4 command allocator and command
/// buffer (0: this Metal makes none), and a second MTL4 queue with its own
/// event, sparse page and heap page.
struct Kicks {
    allocator: u64,
    cmdbuf: u64,
    mtl4: u64,
    event: u64,
    value: u64,
    sparse: u64,
    heap: u64,
}

/// Our queues by `id<MTLCommandQueue>`.
static QUEUES: LazyLock<Mutex<HashMap<u64, Queue>>> = LazyLock::new(Default::default);

/// The page size of each sparse buffer made here, by `id<MTLBuffer>`.
static PAGES: LazyLock<Mutex<HashMap<u64, u32>>> = LazyLock::new(Default::default);

/// A heap of [`ZERO_PAGES`] zeroed pages and the residency set holding it.
#[derive(Clone, Copy)]
struct Zero {
    heap: u64,
    set: u64,
}

/// Zero heaps by device and page size, kept for good.
static ZEROS: LazyLock<Mutex<HashMap<(u64, u32), Zero>>> = LazyLock::new(Default::default);

/// `MTLSparsePageSize` for a page of `bytes`.
fn page_size(bytes: u32) -> Result<i64, String> {
    match bytes {
        16_384 => Ok(101),
        65_536 => Ok(102),
        262_144 => Ok(103),
        _ => Err(format!(
            "a sparse page of {bytes} bytes (16 KiB, 64 KiB or 256 KiB)"
        )),
    }
}

/// Runs `p`.
///
/// # Safety
/// `p`'s Metal objects are live and of the kinds its op names, and its
/// arrays hold as many as their counts say.
pub unsafe fn run(p: &mut TilesParams) -> Result<(), String> {
    // SAFETY: Objective-C messages with their methods' signatures, on the
    // caller's objects; the pool takes what is autoreleased.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let result = match p.op {
            HEAP_CREATE => heap_create(p),
            HEAP_RELEASE => {
                release(p.buffer);
                release(p.heap);
                Ok(())
            }
            BUFFER_CREATE => buffer_create(p),
            BUFFER_RELEASE => {
                PAGES
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&p.buffer);
                release(p.buffer);
                Ok(())
            }
            MAP => map(p, true),
            MAP_ORDERED => map(p, false),
            CMDBUF_SIGNAL | CMDBUF_WAIT => encode(p),
            WAIT => wait(p),
            WAIT_KICKED => wait_kicked(p),
            EVENT => event(p),
            QUEUE_RELEASE => queue_release(p),
            op => Err(format!("an unknown tiles op {op}")),
        };
        objc_autoreleasePoolPop(pool);
        result
    }
}

/// # Safety
/// `object` is nil or an object whose reference the caller gives up.
unsafe fn release(object: u64) {
    if object != 0 {
        // SAFETY: by the caller.
        unsafe { send!(object as Id, c"release"; -> ()) };
    }
}

/// # Safety
/// `p.device` is a live `id<MTLDevice>`.
unsafe fn heap_create(p: &mut TilesParams) -> Result<(), String> {
    let page_kind = page_size(p.page)?;
    if p.device == 0 || p.size == 0 {
        return Err("no device or no size".into());
    }
    let page = u64::from(p.page);
    let size = p.size.div_ceil(page) * page;
    // SAFETY: MTLHeapDescriptor's and MTLHeap's methods with their
    // signatures; the descriptor is ours to release.
    unsafe {
        let class = objc_getClass(c"MTLHeapDescriptor".as_ptr());
        let desc = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
        send!(desc, c"setType:", HEAP_TYPE_PLACEMENT => i64; -> ());
        send!(desc, c"setResourceOptions:", SHARED_UNTRACKED => u64; -> ());
        send!(desc, c"setSize:", size => u64; -> ());
        send!(desc, c"setMaxCompatiblePlacementSparsePageSize:", page_kind => i64; -> ());
        let heap = send!(p.device as Id, c"newHeapWithDescriptor:", desc => Id; -> Id);
        send!(desc, c"release"; -> ());
        if heap.is_null() {
            return Err(format!("Metal made no placement heap of {size} bytes"));
        }
        let buffer = send!(
            heap,
            c"newBufferWithLength:options:offset:",
            size => u64,
            SHARED_UNTRACKED => u64,
            0u64 => u64;
            -> Id
        );
        if buffer.is_null() {
            send!(heap, c"release"; -> ());
            return Err(format!(
                "Metal placed no buffer over a heap of {size} bytes"
            ));
        }
        p.heap = heap as u64;
        p.buffer = buffer as u64;
        p.gpu = send!(buffer, c"gpuAddress"; -> u64);
        p.cpu = send!(buffer, c"contents"; -> *mut c_void) as u64;
        p.size = size;
        Ok(())
    }
}

/// # Safety
/// `p.device` is a live `id<MTLDevice>`.
unsafe fn buffer_create(p: &mut TilesParams) -> Result<(), String> {
    let page_kind = page_size(p.page)?;
    if p.device == 0 || p.size == 0 {
        return Err("no device or no size".into());
    }
    let page = u64::from(p.page);
    let size = p.size.div_ceil(page) * page;
    // SAFETY: MTLDevice's and MTLBuffer's methods with their signatures.
    unsafe {
        let buffer = send!(
            p.device as Id,
            c"newBufferWithLength:options:placementSparsePageSize:",
            size => u64,
            PRIVATE_UNTRACKED => u64,
            page_kind => i64;
            -> Id
        );
        if buffer.is_null() {
            return Err(format!("Metal made no sparse buffer of {size} bytes"));
        }
        PAGES
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(buffer as u64, p.page);
        p.buffer = buffer as u64;
        p.gpu = send!(buffer, c"gpuAddress"; -> u64);
        p.size = size;
        Ok(())
    }
}

/// The state of our queue `queue`, made on first use.
///
/// # Safety
/// `queue` is a live `id<MTLCommandQueue>`.
unsafe fn state(queues: &mut HashMap<u64, Queue>, queue: u64) -> Result<&mut Queue, String> {
    if queue == 0 {
        return Err("no queue".into());
    }
    if let std::collections::hash_map::Entry::Vacant(e) = queues.entry(queue) {
        // SAFETY: MTLCommandQueue's and MTLDevice's methods with their
        // signatures.
        unsafe {
            let device = send!(queue as Id, c"device"; -> Id);
            let mtl4 = send!(device, c"newMTL4CommandQueue"; -> Id);
            if mtl4.is_null() {
                return Err("this Metal makes no MTL4 command queue".into());
            }
            let event = send!(device, c"newSharedEvent"; -> Id);
            if event.is_null() {
                send!(mtl4, c"release"; -> ());
                return Err("Metal made no shared event".into());
            }
            e.insert(Queue {
                mtl4: mtl4 as u64,
                event: event as u64,
                last: 0,
                kept: VecDeque::new(),
                zeros: Vec::new(),
                asked: None,
                kicks: None,
                late: 0,
            });
        }
    }
    Ok(queues.get_mut(&queue).expect("made above"))
}

/// The `MTL4CommandQueue` and the event of Metal queue `queue`'s tile
/// mappings (made if it has none yet): what the Metal 4 run ([`super::mtl4`])
/// is ordered against, in both directions, by events (two MTL4 queues have
/// no order between them).
///
/// # Safety
/// `queue` is a live `id<MTLCommandQueue>`.
pub(crate) unsafe fn mapping_queue(queue: u64) -> Result<(u64, u64), String> {
    let mut queues = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: by the caller.
    unsafe { state(&mut queues, queue) }.map(|q| (q.mtl4, q.event))
}

/// The zero heap for `buffer`'s device and page size, made on first use.
///
/// # Safety
/// `buffer` is a live sparse buffer.
unsafe fn zero_for(buffer: u64) -> Result<Zero, String> {
    let Some(page) = PAGES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get(&buffer)
        .copied()
    else {
        return Err("an unmap in a sparse buffer not made here".into());
    };
    // SAFETY: MTLResource's property with its signature.
    let device = unsafe { send!(buffer as Id, c"device"; -> Id) } as u64;
    let mut zeros = ZEROS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(z) = zeros.get(&(device, page)) {
        return Ok(*z);
    }
    let mut p = TilesParams {
        op: HEAP_CREATE,
        page,
        device,
        size: ZERO_PAGES * u64::from(page),
        heap: 0,
        buffer: 0,
        gpu: 0,
        cpu: 0,
        queue: 0,
        cmdbuf: 0,
        event: 0,
        after: 0,
        value: 0,
        timeout_ms: 0,
        ops: std::ptr::null(),
        op_count: 0,
        unmaps: std::ptr::null(),
        unmap_count: 0,
        error: [0; 256],
    };
    // SAFETY: the buffer's live device; the heap's buffer is written
    // through its contents (shared storage), then the set holds the heap.
    unsafe {
        heap_create(&mut p)?;
        std::ptr::write_bytes(p.cpu as *mut u8, 0, p.size as usize);
        let class = objc_getClass(c"MTLResidencySetDescriptor".as_ptr());
        let desc = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
        let mut error: Id = std::ptr::null_mut();
        let set = send!(
            device as Id,
            c"newResidencySetWithDescriptor:error:",
            desc => Id,
            &raw mut error => *mut Id;
            -> Id
        );
        send!(desc, c"release"; -> ());
        if set.is_null() {
            release(p.buffer);
            release(p.heap);
            return Err("Metal made no residency set for the zero page".into());
        }
        send!(set, c"addAllocation:", p.heap as Id => Id; -> ());
        send!(set, c"commit"; -> ());
        let z = Zero {
            heap: p.heap,
            set: set as u64,
        };
        zeros.insert((device, page), z);
        Ok(z)
    }
}

/// The event's `signaledValue`.
///
/// # Safety
/// `event` is a live `id<MTLSharedEvent>`.
unsafe fn signaled(event: u64) -> u64 {
    // SAFETY: MTLSharedEvent's property with its signature.
    unsafe { send!(event as Id, c"signaledValue"; -> u64) }
}

/// Lets go of what mappings the event has passed kept.
///
/// # Safety
/// `q`'s event is live, and its kept objects are references it owns.
unsafe fn let_go(q: &mut Queue) {
    if q.kept.is_empty() {
        return;
    }
    // SAFETY: by the caller.
    let reached = unsafe { signaled(q.event) };
    while q.kept.front().is_some_and(|(v, _)| *v <= reached) {
        let (_, objects) = q.kept.pop_front().expect("checked");
        for o in objects {
            // SAFETY: retained by `map`.
            unsafe { release(o) };
        }
    }
}

/// [`MAP`] (`commit` true) and [`MAP_ORDERED`].
///
/// # Safety
/// As [`run`].
unsafe fn map(p: &mut TilesParams, commit: bool) -> Result<(), String> {
    if p.buffer == 0 {
        return Err("no sparse buffer".into());
    }
    if (p.op_count > 0 && p.ops.is_null()) || (p.unmap_count > 0 && p.unmaps.is_null()) {
        return Err("no operations behind a count".into());
    }
    // SAFETY: the caller's arrays, as long as their counts.
    let (ops, unmaps) = unsafe {
        (
            if p.op_count == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(p.ops, p.op_count as usize)
            },
            if p.unmap_count == 0 {
                &[][..]
            } else {
                std::slice::from_raw_parts(p.unmaps, p.unmap_count as usize)
            },
        )
    };
    if ops.iter().any(|o| o.heap == 0) {
        return Err("a mapping onto no heap".into());
    }
    let zero = if unmaps.is_empty() {
        Zero { heap: 0, set: 0 }
    } else {
        // SAFETY: the caller's live sparse buffer.
        unsafe { zero_for(p.buffer) }?
    };
    let mut queues = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the caller's live queue.
    let q = unsafe { state(&mut queues, p.queue) }?;
    if zero.set != 0 && !q.zeros.contains(&zero.set) {
        // SAFETY: our live queue and the zero heap's set.
        unsafe { send!(p.queue as Id, c"addResidencySet:", zero.set as Id => Id; -> ()) };
        q.zeros.push(zero.set);
    }
    // SAFETY: the queue's own event and kept objects.
    unsafe { let_go(q) };
    let (after, value) = if commit {
        (q.last + 1, q.last + 2)
    } else {
        if p.value <= p.after {
            return Err(format!(
                "a mapping that signals {} after waiting for {}",
                p.value, p.after
            ));
        }
        (p.after, p.value)
    };
    q.last = q.last.max(value);
    // SAFETY: Objective-C messages with their methods' signatures (macOS
    // 26's MTL4CommandQueue), on the caller's live objects; what is kept is
    // retained here and released by `let_go`.
    unsafe {
        let event = q.event as Id;
        let mtl4 = q.mtl4 as Id;
        if commit {
            let cmdbuf = send!(p.queue as Id, c"commandBufferWithUnretainedReferences"; -> Id);
            if cmdbuf.is_null() {
                return Err("our queue gave no command buffer".into());
            }
            send!(cmdbuf, c"encodeSignalEvent:value:", event => Id, after => u64; -> ());
            send!(cmdbuf, c"encodeWaitForEvent:value:", event => Id, value => u64; -> ());
            send!(cmdbuf, c"commit"; -> ());
        }
        if after != 0 {
            send!(mtl4, c"waitForEvent:value:", event => Id, after => u64; -> ());
        }
        let buffer = p.buffer as Id;
        let mut kept = vec![p.buffer];
        let mut asked: Vec<(u64, Vec<MappingOp>)> = Vec::new();
        if !unmaps.is_empty() {
            // Mapped over onto the zero pages, never unmapped.
            let mut batch = Vec::new();
            for u in unmaps {
                let mut at = u.buffer_page;
                while at < u.buffer_page + u.count {
                    let n = (u.buffer_page + u.count - at).min(ZERO_PAGES);
                    batch.push(MappingOp {
                        mode: MODE_MAP,
                        location: at,
                        length: n,
                        heap_offset: 0,
                    });
                    at += n;
                }
            }
            send!(
                mtl4,
                c"updateBufferMappings:heap:operations:count:",
                buffer => Id,
                zero.heap as Id => Id,
                batch.as_ptr() => *const MappingOp,
                batch.len() as u64 => u64;
                -> ()
            );
            asked.push((zero.heap, batch));
        }
        for run in ops.chunk_by(|a, b| a.heap == b.heap) {
            let batch: Vec<MappingOp> = run
                .iter()
                .map(|o| MappingOp {
                    mode: MODE_MAP,
                    location: o.buffer_page,
                    length: o.count,
                    heap_offset: o.heap_page,
                })
                .collect();
            send!(
                mtl4,
                c"updateBufferMappings:heap:operations:count:",
                buffer => Id,
                run[0].heap as Id => Id,
                batch.as_ptr() => *const MappingOp,
                batch.len() as u64 => u64;
                -> ()
            );
            if !kept.contains(&run[0].heap) {
                kept.push(run[0].heap);
            }
            asked.push((run[0].heap, batch));
        }
        q.asked = Some((value, p.buffer, asked));
        send!(mtl4, c"signalEvent:value:", event => Id, value => u64; -> ());
        for &o in &kept {
            send!(o as Id, c"retain"; -> Id);
        }
        q.kept.push_back((value, kept));
    }
    p.value = value;
    Ok(())
}

/// [`CMDBUF_SIGNAL`] and [`CMDBUF_WAIT`].
///
/// # Safety
/// `p.cmdbuf` is a live command buffer of ours with no encoder open.
unsafe fn encode(p: &mut TilesParams) -> Result<(), String> {
    if p.cmdbuf == 0 {
        return Err("no command buffer".into());
    }
    // SAFETY: MTLCommandBuffer's methods with their signatures.
    unsafe {
        let queue = send!(p.cmdbuf as Id, c"commandQueue"; -> Id) as u64;
        let mut queues = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
        let q = state(&mut queues, queue)?;
        let event = q.event as Id;
        if p.op == CMDBUF_SIGNAL {
            q.last = q.last.max(p.value);
            send!(p.cmdbuf as Id, c"encodeSignalEvent:value:", event => Id, p.value => u64; -> ());
        } else {
            send!(p.cmdbuf as Id, c"encodeWaitForEvent:value:", event => Id, p.value => u64; -> ());
        }
    }
    Ok(())
}

/// The event of `queue` (made if it has none yet).
///
/// # Safety
/// `queue` is a live `id<MTLCommandQueue>`.
unsafe fn event_of(queue: u64) -> Result<u64, String> {
    let mut queues = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: by the caller.
    unsafe { state(&mut queues, queue) }.map(|q| q.event)
}

/// # Safety
/// `p.queue` is a live `id<MTLCommandQueue>`.
unsafe fn wait(p: &mut TilesParams) -> Result<(), String> {
    // SAFETY: by the caller; MTLSharedEvent's method with its signature
    // (`BOOL` comes back in the low byte on both architectures).
    unsafe {
        let event = event_of(p.queue)?;
        let reached = send!(
            event as Id,
            c"waitUntilSignaledValue:timeoutMS:",
            p.value => u64,
            p.timeout_ms => u64;
            -> u8
        ) != 0;
        if !reached {
            return Err(format!(
                "the tiles event stayed at {} below {}",
                signaled(event),
                p.value
            ));
        }
        let mut queues = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(q) = queues.get_mut(&p.queue) {
            let_go(q);
        }
    }
    Ok(())
}

/// Whether `object` answers the message named `name`.
///
/// # Safety
/// `object` is a live Objective-C object.
unsafe fn responds(object: Id, name: &std::ffi::CStr) -> bool {
    // SAFETY: NSObject's method with its signature.
    unsafe {
        send!(object, c"respondsToSelector:", crate::objc::sel(name) => crate::objc::Sel; -> u8)
            != 0
    }
}

/// Waits up to `ms` for `event` to reach `value`: whether it has.
///
/// # Safety
/// `event` is a live `id<MTLSharedEvent>`.
unsafe fn reaches(event: u64, value: u64, ms: u64) -> bool {
    // SAFETY: MTLSharedEvent's method with its signature.
    unsafe {
        send!(
            event as Id,
            c"waitUntilSignaledValue:timeoutMS:",
            value => u64,
            ms => u64;
            -> u8
        ) != 0
    }
}

/// What the kicks of our queue `queue` use, made once.
///
/// # Safety
/// `queue` is a live `id<MTLCommandQueue>` whose state is `q`.
unsafe fn kicks_of(q: &mut Queue, queue: u64) -> &mut Kicks {
    if q.kicks.is_none() {
        // SAFETY: Metal's methods with their signatures, asked for first
        // where macOS 26's Metal 4 names might not be there.
        let made = unsafe {
            let device = send!(queue as Id, c"device"; -> Id);
            let (mut allocator, mut cmdbuf) = (0u64, 0u64);
            if responds(device, c"newCommandAllocator") && responds(device, c"newCommandBuffer") {
                allocator = send!(device, c"newCommandAllocator"; -> Id) as u64;
                cmdbuf = send!(device, c"newCommandBuffer"; -> Id) as u64;
                if allocator == 0
                    || cmdbuf == 0
                    || !responds(cmdbuf as Id, c"beginCommandBufferWithAllocator:")
                    || !responds(cmdbuf as Id, c"endCommandBuffer")
                    || !responds(q.mtl4 as Id, c"commit:count:")
                {
                    release(allocator);
                    release(cmdbuf);
                    (allocator, cmdbuf) = (0, 0);
                }
            }
            let mtl4 = send!(device, c"newMTL4CommandQueue"; -> Id) as u64;
            let event = send!(device, c"newSharedEvent"; -> Id) as u64;
            let mut b = TilesParams::zeroed(BUFFER_CREATE);
            b.device = device as u64;
            b.page = 65_536;
            b.size = 65_536;
            let mut h = TilesParams::zeroed(HEAP_CREATE);
            h.device = device as u64;
            h.page = 65_536;
            h.size = 65_536;
            let (sparse, heap) = match (buffer_create(&mut b), heap_create(&mut h)) {
                (Ok(()), Ok(())) => {
                    // The heap's own buffer is not needed: the heap keeps
                    // the memory.
                    release(h.buffer);
                    (b.buffer, h.heap)
                }
                _ => (0, 0),
            };
            Kicks {
                allocator,
                cmdbuf,
                mtl4,
                event,
                value: 0,
                sparse,
                heap,
            }
        };
        q.kicks = Some(made);
    }
    q.kicks.as_mut().expect("made above")
}

/// At the first three late mappings, with `MANGROVE_TILES_SAMPLE=1` (off by
/// default) and `MANGROVE_TILES_SAMPLE_DIR` set: starts `/usr/bin/sample` on
/// this process for two seconds, writing `tiles-late-<pid>-<n>.txt` there
/// (not waited for): what every thread of ours is in while the MTL4 queue
/// leaves a mapping lying.
///
/// The directory alone does not sample: a sample of a game walks its whole
/// memory map (in one, 12.8 GB of footprint and over a hundred GB of
/// reserved windows), which can hold the whole Mac up while it loads.
fn sample(n: u64, told: &mut String) {
    use std::fmt::Write;
    if n >= 3 || !std::env::var("MANGROVE_TILES_SAMPLE").is_ok_and(|v| v == "1") {
        return;
    }
    let Some(dir) = std::env::var_os("MANGROVE_TILES_SAMPLE_DIR") else {
        return;
    };
    let pid = std::process::id();
    let file = std::path::Path::new(&dir).join(format!("tiles-late-{pid}-{n}.txt"));
    let spawned = std::process::Command::new("/usr/bin/sample")
        .arg(pid.to_string())
        .arg("2")
        .arg("-file")
        .arg(&file)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn();
    let _ = match spawned {
        Ok(_) => write!(told, "; sampling this process into {}", file.display()),
        Err(e) => write!(told, "; no sample ({e})"),
    };
}

/// [`WAIT_KICKED`].
///
/// # Safety
/// `p.queue` is a live `id<MTLCommandQueue>`.
unsafe fn wait_kicked(p: &mut TilesParams) -> Result<(), String> {
    use std::fmt::Write;
    let started = std::time::Instant::now();
    let ms = |t: std::time::Instant| t.elapsed().as_secs_f64() * 1e3;
    // SAFETY: by the caller; Metal's methods with their signatures; the
    // queues' lock is never held across a wait.
    unsafe {
        let event = event_of(p.queue)?;
        let patience = if p.after == 0 { 50 } else { p.after };
        let mut reached = reaches(event, p.value, patience.min(p.timeout_ms));
        if !reached && patience < p.timeout_ms {
            let mut told = format!(
                "mangrovemsc tiles: the tiles event of queue {:#x} is at {} below {} after {:.0} ms",
                p.queue,
                signaled(event),
                p.value,
                ms(started)
            );
            let mask = p.size;
            let turn = {
                let mut queues = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
                let q = state(&mut queues, p.queue)?;
                q.late += 1;
                q.late - 1
            };
            sample(turn, &mut told);
            let all = [
                KICK_HEARTBEAT,
                KICK_MTL4_COMMIT,
                KICK_SECOND_QUEUE,
                KICK_AGAIN,
            ];
            let mut again: Option<(u64, u64)> = None;
            for i in 0..all.len() {
                let kick = all[(i + turn as usize) % all.len()];
                if mask & kick == 0 || reached {
                    continue;
                }
                let left = p
                    .timeout_ms
                    .saturating_sub(started.elapsed().as_millis() as u64);
                if left == 0 {
                    break;
                }
                let at = ms(started);
                // What is watched besides the tiles event: a command buffer
                // of ours (its status), or the second queue's event (value).
                let (mut heartbeat, mut second): (Id, Option<(u64, u64)>) =
                    (std::ptr::null_mut(), None);
                {
                    let mut queues = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
                    let q = state(&mut queues, p.queue)?;
                    let mtl4 = q.mtl4;
                    let asked = q.asked.clone();
                    let k = kicks_of(q, p.queue);
                    match kick {
                        KICK_HEARTBEAT => {
                            heartbeat = send!(p.queue as Id, c"commandBuffer"; -> Id);
                            if !heartbeat.is_null() {
                                send!(heartbeat, c"commit"; -> ());
                            }
                            let _ = write!(
                                told,
                                "; at {at:.0} ms an empty command buffer committed on our queue"
                            );
                        }
                        KICK_MTL4_COMMIT => {
                            if k.cmdbuf == 0 {
                                let _ = write!(told, "; no MTL4 command buffer to commit");
                                continue;
                            }
                            send!(k.cmdbuf as Id, c"beginCommandBufferWithAllocator:", k.allocator as Id => Id; -> ());
                            send!(k.cmdbuf as Id, c"endCommandBuffer"; -> ());
                            let list = [k.cmdbuf as Id];
                            send!(mtl4 as Id, c"commit:count:", list.as_ptr() => *const Id, 1u64 => u64; -> ());
                            let _ = write!(
                                told,
                                "; at {at:.0} ms an empty MTL4 command buffer committed on the MTL4 queue"
                            );
                        }
                        KICK_SECOND_QUEUE | KICK_AGAIN => {
                            if k.mtl4 == 0 || k.event == 0 || k.sparse == 0 {
                                let _ = write!(told, "; no second MTL4 queue");
                                continue;
                            }
                            k.value += 1;
                            if kick == KICK_SECOND_QUEUE {
                                let op = [MappingOp {
                                    mode: MODE_MAP,
                                    location: 0,
                                    length: 1,
                                    heap_offset: 0,
                                }];
                                send!(
                                    k.mtl4 as Id,
                                    c"updateBufferMappings:heap:operations:count:",
                                    k.sparse as Id => Id,
                                    k.heap as Id => Id,
                                    op.as_ptr() => *const MappingOp,
                                    1u64 => u64;
                                    -> ()
                                );
                                let _ = write!(
                                    told,
                                    "; at {at:.0} ms a page of another sparse buffer mapped on a second MTL4 queue"
                                );
                            } else {
                                let Some((value, buffer, runs)) = asked.filter(|a| a.0 == p.value)
                                else {
                                    let _ = write!(
                                        told,
                                        "; the late mapping is not the last asked for: not made again"
                                    );
                                    continue;
                                };
                                let _ = value;
                                for (heap, batch) in &runs {
                                    send!(
                                        k.mtl4 as Id,
                                        c"updateBufferMappings:heap:operations:count:",
                                        buffer as Id => Id,
                                        *heap as Id => Id,
                                        batch.as_ptr() => *const MappingOp,
                                        batch.len() as u64 => u64;
                                        -> ()
                                    );
                                }
                                let _ = write!(
                                    told,
                                    "; at {at:.0} ms the mapping made again on a second MTL4 queue"
                                );
                            }
                            send!(k.mtl4 as Id, c"signalEvent:value:", k.event as Id => Id, k.value => u64; -> ());
                            second = Some((k.event, k.value));
                        }
                        _ => {}
                    }
                }
                // The stage: the tiles event in slices, the other between.
                let stage = std::time::Instant::now();
                let mut other_at = None;
                while !reached && (stage.elapsed().as_millis() as u64) < KICK_STAGE_MS.min(left) {
                    reached = reaches(event, p.value, 4);
                    if other_at.is_none() {
                        let done = match second {
                            Some((e, v)) => signaled(e) >= v,
                            // MTLCommandBufferStatusCompleted and Error.
                            None => {
                                !heartbeat.is_null() && send!(heartbeat, c"status"; -> u64) >= 4
                            }
                        };
                        if done {
                            other_at = Some(ms(started));
                        }
                    }
                }
                if second.is_some() || !heartbeat.is_null() {
                    let _ = match other_at {
                        Some(t) => write!(told, " (done at {t:.0} ms)"),
                        None => write!(told, " (not done by {:.0} ms)", ms(started)),
                    };
                }
                if kick == KICK_AGAIN && other_at.is_none() {
                    again = second;
                }
                if reached {
                    let _ = write!(told, "; the event got there at {:.0} ms", ms(started));
                }
            }
            // The rest of the wait: the tiles event in slices, and the
            // second queue's copy of the mapping, each told when it came.
            let mut again_at = None;
            let left = |started: std::time::Instant| {
                p.timeout_ms
                    .saturating_sub(started.elapsed().as_millis() as u64)
            };
            while !reached && left(started) > 0 {
                reached = reaches(event, p.value, 4.min(left(started)));
                if again_at.is_none()
                    && let Some((e, v)) = again
                    && signaled(e) >= v
                {
                    again_at = Some(ms(started));
                }
                if reached {
                    let _ = write!(told, "; the event got there at {:.0} ms", ms(started));
                }
            }
            if !reached {
                let _ = write!(
                    told,
                    "; GIVEN UP, the event still below at {:.0} ms",
                    ms(started)
                );
            }
            if let Some((e, v)) = again {
                // The second queue must have made it before the first may go
                // on to later mappings of these pages.
                let _ = match again_at {
                    Some(t) => write!(told, "; the second queue made it at {t:.0} ms"),
                    None if reaches(e, v, left(started).max(100)) => {
                        write!(
                            told,
                            "; the second queue made it only at {:.0} ms",
                            ms(started)
                        )
                    }
                    None => write!(
                        told,
                        "; the second queue had NOT made it at {:.0} ms",
                        ms(started)
                    ),
                };
            }
            eprintln!("{told}");
        }
        if !reached {
            return Err(format!(
                "the tiles event stayed at {} below {}",
                signaled(event),
                p.value
            ));
        }
        let mut queues = QUEUES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(q) = queues.get_mut(&p.queue) {
            let_go(q);
        }
    }
    Ok(())
}

/// # Safety
/// `p.queue` is a live `id<MTLCommandQueue>`.
unsafe fn event(p: &mut TilesParams) -> Result<(), String> {
    // SAFETY: by the caller.
    unsafe {
        let event = event_of(p.queue)?;
        p.event = event;
        p.value = signaled(event);
    }
    Ok(())
}

/// # Safety
/// `p.queue` was a queue of ours; no mapping of it is still to be made.
unsafe fn queue_release(p: &mut TilesParams) -> Result<(), String> {
    let Some(mut q) = QUEUES
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .remove(&p.queue)
    else {
        return Ok(());
    };
    // SAFETY: the queue's own MTL4 queue, event and kept objects.
    unsafe {
        let last = q.kept.back().map_or(0, |(v, _)| *v);
        let reached = last == 0
            || send!(
                q.event as Id,
                c"waitUntilSignaledValue:timeoutMS:",
                last => u64,
                5000u64 => u64;
                -> u8
            ) != 0;
        if reached {
            let_go(&mut q);
        }
        // Still in flight after 5 s: what it kept is left alive rather
        // than freed under the GPU.
        send!(q.mtl4 as Id, c"release"; -> ());
        if q.kept.is_empty() {
            send!(q.event as Id, c"release"; -> ());
        }
        if reached {
            Ok(())
        } else {
            Err(format!("the tiles event stayed below {last}"))
        }
    }
}
