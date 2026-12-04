//! Native tests of the tiles call (unix call 11), through Wine's call table
//! as the DLL reaches it: heaps and sparse buffers are made with addresses,
//! pages map in any order and onto several heaps, the CPU and the GPU see
//! each other's writes through the heap's CPU address and the sparse
//! buffer, and mappings are ordered against our queue's work both ways
//! (committed by the call, and by the caller's own command buffers, held
//! until after the mapping was asked for).
//!
//! Run natively and as the Wine process runs (x86_64 under Rosetta):
//! `cargo test -p mangrovemsc-unix` and
//! `cargo test -p mangrovemsc-unix --target x86_64-apple-darwin`.
//! Without a Metal device, MTL4 queues or placement sparse buffers they are
//! skipped, unless `MANGROVE_TEST_NO_SKIP=1`. Unmapped pages are never read:
//! a GPU fault restarts the GPU, which makes the whole display flicker.

use std::ffi::{CStr, c_char, c_void};
use std::time::Instant;

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_getClass};
use crate::residency::ResidencyParams;
use crate::tiles::*;

const PAGE: u64 = 65_536;
const WORDS: usize = (PAGE / 4) as usize;

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

const KERNEL: &CStr = cr#"
#include <metal_stdlib>
using namespace metal;
struct Args {
    device uint* dst;
    device const uint* src;
    uint count;
    uint value;
    uint spin;
    uint mask;
};
// dst[i] = src[i] (or value + i without src), after `spin` steps whose
// result the write depends on (mask is 0), so it lands at the end.
kernel void work(constant Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.count) return;
    uint acc = i;
    for (uint k = 0; k < a.spin; k++) {
        acc = acc * 1664525u + 1013904223u;
    }
    uint v = a.src != nullptr ? a.src[i] : a.value + i;
    a.dst[i] = v + (acc & a.mask);
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Args {
    dst: u64,
    src: u64,
    count: u32,
    value: u32,
    spin: u32,
    mask: u32,
}

#[repr(C)]
struct Size {
    w: u64,
    h: u64,
    d: u64,
}

fn no_skip() -> bool {
    std::env::var("MANGROVE_TEST_NO_SKIP").is_ok_and(|v| v == "1")
}

fn skip(why: &str) {
    assert!(!no_skip(), "MANGROVE_TEST_NO_SKIP=1 but {why}");
    eprintln!("{why}: skipped");
}

/// Unix call 11 as Wine makes it.
fn call(p: &mut TilesParams) -> Result<(), String> {
    let f = crate::__wine_unix_call_funcs[crate::TILES_CALL];
    // SAFETY: the tests pass live objects and arrays.
    if unsafe { f((&raw mut *p).cast()) } == 0 {
        return Ok(());
    }
    let end = p.error.iter().position(|&b| b == 0).unwrap_or(256);
    Err(String::from_utf8_lossy(&p.error[..end]).into_owned())
}

fn params(op: u32) -> TilesParams {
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

struct Heap {
    heap: u64,
    buffer: u64,
    cpu: *mut u32,
    gpu: u64,
    size: u64,
}

impl Heap {
    /// Word `w` of page `page`.
    fn at(&self, page: u64, w: usize) -> *mut u32 {
        assert!(page * PAGE < self.size && w < WORDS);
        // SAFETY: inside the heap, as checked.
        unsafe { self.cpu.add(page as usize * WORDS + w) }
    }
}

struct Sparse {
    buffer: u64,
    gpu: u64,
}

/// A device, one queue of ours with a residency set, and the test kernel.
struct Gpu {
    device: Id,
    queue: Id,
    pso: Id,
    set: u64,
}

impl Gpu {
    fn get() -> Option<Gpu> {
        // SAFETY: Metal calls with their methods' signatures; the objects
        // made live for the test.
        unsafe {
            let device = MTLCreateSystemDefaultDevice();
            if device.is_null() {
                skip("no Metal device");
                return None;
            }
            let pool = objc_autoreleasePoolPush();
            let source = send!(
                objc_getClass(c"NSString".as_ptr()),
                c"stringWithUTF8String:",
                KERNEL.as_ptr() => *const c_char;
                -> Id
            );
            let mut error: Id = std::ptr::null_mut();
            let library = send!(
                device,
                c"newLibraryWithSource:options:error:",
                source => Id,
                std::ptr::null_mut::<c_void>() => Id,
                &raw mut error => *mut Id;
                -> Id
            );
            assert!(!library.is_null(), "the test kernel compiles");
            let name = send!(
                objc_getClass(c"NSString".as_ptr()),
                c"stringWithUTF8String:",
                c"work".as_ptr() => *const c_char;
                -> Id
            );
            let function = send!(library, c"newFunctionWithName:", name => Id; -> Id);
            let pso = send!(
                device,
                c"newComputePipelineStateWithFunction:error:",
                function => Id,
                &raw mut error => *mut Id;
                -> Id
            );
            assert!(!pso.is_null(), "the test kernel's pipeline");
            objc_autoreleasePoolPop(pool);
            let queue = send!(device, c"newCommandQueue"; -> Id);
            let gpu = Gpu {
                device,
                queue,
                pso,
                set: 0,
            };
            // Placement sparse buffers and MTL4 queues, or skip.
            let mut p = params(BUFFER_CREATE);
            p.device = device as u64;
            p.page = PAGE as u32;
            p.size = PAGE;
            if let Err(why) = call(&mut p) {
                skip(&format!("no placement sparse buffers ({why})"));
                return None;
            }
            send!(p.buffer as Id, c"release"; -> ());
            let mut p = params(EVENT);
            p.queue = queue as u64;
            if let Err(why) = call(&mut p) {
                skip(&format!("no MTL4 queue ({why})"));
                return None;
            }
            Some(gpu)
        }
    }

    /// Adds allocations to the queue's residency set, as our D3D12 does.
    fn resident(&mut self, add: &[u64]) {
        let mut p = ResidencyParams {
            device: self.device as u64,
            queue: self.queue as u64,
            set: self.set,
            add: add.as_ptr(),
            adds: add.len() as u64,
            remove: std::ptr::null(),
            removes: 0,
            error: [0; 256],
        };
        // SAFETY: live objects and arrays.
        unsafe { crate::residency::apply(&mut p) }.expect("residency");
        self.set = p.set;
    }

    fn heap(&mut self, size: u64) -> Heap {
        let mut p = params(HEAP_CREATE);
        p.device = self.device as u64;
        p.page = PAGE as u32;
        p.size = size;
        call(&mut p).expect("a placement heap");
        assert!(p.heap != 0 && p.buffer != 0 && p.cpu != 0 && p.gpu != 0);
        self.resident(&[p.heap]);
        Heap {
            heap: p.heap,
            buffer: p.buffer,
            cpu: p.cpu as *mut u32,
            gpu: p.gpu,
            size: p.size,
        }
    }

    fn sparse(&mut self, len: u64) -> Sparse {
        let mut p = params(BUFFER_CREATE);
        p.device = self.device as u64;
        p.page = PAGE as u32;
        p.size = len;
        call(&mut p).expect("a sparse buffer");
        assert!(p.buffer != 0 && p.gpu != 0);
        self.resident(&[p.buffer]);
        Sparse {
            buffer: p.buffer,
            gpu: p.gpu,
        }
    }

    /// A plain shared buffer of `words`, its CPU and GPU addresses.
    fn plain(&mut self, words: usize) -> (Id, *mut u32, u64) {
        // SAFETY: Metal calls with their methods' signatures.
        unsafe {
            let b = send!(
                self.device,
                c"newBufferWithLength:options:",
                (words * 4) as u64 => u64,
                0x100u64 => u64;
                -> Id
            );
            assert!(!b.is_null());
            self.resident(&[b as u64]);
            (
                b,
                send!(b, c"contents"; -> *mut c_void).cast(),
                send!(b, c"gpuAddress"; -> u64),
            )
        }
    }

    /// A command buffer of our queue, retained (released by [`Gpu::done`]).
    fn cmdbuf(&self) -> Id {
        // SAFETY: Metal calls with their methods' signatures.
        unsafe {
            let c = send!(self.queue, c"commandBufferWithUnretainedReferences"; -> Id);
            send!(c, c"retain"; -> Id)
        }
    }

    /// Encodes one dispatch of the test kernel into `cmdbuf`.
    fn dispatch(&self, cmdbuf: Id, args: Args) {
        // SAFETY: Metal calls with their methods' signatures; the bytes are
        // copied by `setBytes`.
        unsafe {
            let e = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
            send!(e, c"setComputePipelineState:", self.pso => Id; -> ());
            send!(
                e,
                c"setBytes:length:atIndex:",
                (&raw const args).cast::<c_void>() => *const c_void,
                size_of::<Args>() as u64 => u64,
                0u64 => u64;
                -> ()
            );
            send!(
                e,
                c"dispatchThreads:threadsPerThreadgroup:",
                Size { w: u64::from(args.count), h: 1, d: 1 } => Size,
                Size { w: 64, h: 1, d: 1 } => Size;
                -> ()
            );
            send!(e, c"endEncoding"; -> ());
        }
    }

    fn commit(&self, cmdbuf: Id) {
        // SAFETY: a command buffer of ours.
        unsafe { send!(cmdbuf, c"commit"; -> ()) };
    }

    /// Waits for `cmdbuf`, checks it completed, and releases it.
    fn done(&self, cmdbuf: Id) {
        // SAFETY: a committed command buffer of ours.
        unsafe {
            send!(cmdbuf, c"waitUntilCompleted"; -> ());
            let status = send!(cmdbuf, c"status"; -> u64);
            assert_eq!(status, 4, "the command buffer completed");
            send!(cmdbuf, c"release"; -> ());
        }
    }

    /// One dispatch in a command buffer of its own, waited for.
    fn run(&self, args: Args) {
        let c = self.cmdbuf();
        self.dispatch(c, args);
        self.commit(c);
        self.done(c);
    }

    fn map(&self, sparse: &Sparse, ops: &[TileOp], unmaps: &[TileUnmap]) -> u64 {
        let mut p = params(MAP);
        p.queue = self.queue as u64;
        p.buffer = sparse.buffer;
        p.ops = ops.as_ptr();
        p.op_count = ops.len() as u64;
        p.unmaps = unmaps.as_ptr();
        p.unmap_count = unmaps.len() as u64;
        call(&mut p).expect("a mapping");
        p.value
    }

    fn map_ordered(
        &self,
        sparse: &Sparse,
        ops: &[TileOp],
        unmaps: &[TileUnmap],
        after: u64,
        signal: u64,
    ) {
        let mut p = params(MAP_ORDERED);
        p.queue = self.queue as u64;
        p.buffer = sparse.buffer;
        p.ops = ops.as_ptr();
        p.op_count = ops.len() as u64;
        p.unmaps = unmaps.as_ptr();
        p.unmap_count = unmaps.len() as u64;
        p.after = after;
        p.value = signal;
        call(&mut p).expect("an ordered mapping");
    }

    fn encode(&self, op: u32, cmdbuf: Id, value: u64) {
        let mut p = params(op);
        p.cmdbuf = cmdbuf as u64;
        p.value = value;
        call(&mut p).expect("a signal or wait in our command buffer");
    }

    fn wait(&self, value: u64, timeout_ms: u64) -> Result<(), String> {
        let mut p = params(WAIT);
        p.queue = self.queue as u64;
        p.value = value;
        p.timeout_ms = timeout_ms;
        call(&mut p)
    }

    fn event(&self) -> (u64, u64) {
        let mut p = params(EVENT);
        p.queue = self.queue as u64;
        call(&mut p).expect("the queue's event");
        (p.event, p.value)
    }

    fn release_heap(&self, h: Heap) {
        let mut p = params(HEAP_RELEASE);
        p.heap = h.heap;
        p.buffer = h.buffer;
        call(&mut p).expect("heap released");
    }

    fn release_sparse(&self, s: Sparse) {
        let mut p = params(BUFFER_RELEASE);
        p.buffer = s.buffer;
        call(&mut p).expect("buffer released");
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        let mut p = params(QUEUE_RELEASE);
        p.queue = self.queue as u64;
        let _ = call(&mut p);
    }
}

fn op(buffer_page: u64, heap: &Heap, heap_page: u64, count: u64) -> TileOp {
    TileOp {
        buffer_page,
        heap: heap.heap,
        heap_page,
        count,
    }
}

/// The word the CPU puts at word `w` of heap page `page` (`tag` tells heaps apart).
fn pattern(tag: u32, page: u64, w: usize) -> u32 {
    (tag << 28) | ((page as u32) << 20) | w as u32
}

fn read(p: *mut u32) -> u32 {
    // SAFETY: the tests read words of their own live buffers.
    unsafe { p.read_volatile() }
}

fn write(p: *mut u32, v: u32) {
    // SAFETY: the tests write words of their own live buffers.
    unsafe { p.write_volatile(v) }
}

#[test]
fn heaps_and_sparse_buffers_are_made_with_addresses() {
    let Some(mut gpu) = Gpu::get() else { return };
    let h = gpu.heap(PAGE * 16 + 1);
    assert_eq!(h.size, PAGE * 17, "rounded up to the page");
    assert_eq!(h.gpu % PAGE, 0, "the heap's buffer starts on a page");
    for page in 0..17 {
        write(h.at(page, 7), pattern(1, page, 7));
    }
    for page in 0..17 {
        assert_eq!(read(h.at(page, 7)), pattern(1, page, 7));
    }
    let s = gpu.sparse(1 << 30);
    assert_eq!(s.gpu % PAGE, 0, "the sparse buffer starts on a page");
    // SAFETY: a live buffer.
    let len = unsafe { send!(s.buffer as Id, c"length"; -> u64) };
    assert_eq!(len, 1 << 30);
    // Sizes the D3D12 side and the arena would ask for (reported only).
    for gib in [4u64, 64, 128] {
        let mut p = params(BUFFER_CREATE);
        p.device = gpu.device as u64;
        p.page = PAGE as u32;
        p.size = gib << 30;
        match call(&mut p) {
            Ok(()) => {
                eprintln!("a sparse buffer of {gib} GiB: made");
                gpu.release_sparse(Sparse {
                    buffer: p.buffer,
                    gpu: p.gpu,
                });
            }
            Err(why) => eprintln!("a sparse buffer of {gib} GiB: {why}"),
        }
    }
    // Refusals say why.
    let mut p = params(HEAP_CREATE);
    p.device = gpu.device as u64;
    p.page = 4096;
    p.size = PAGE;
    assert!(call(&mut p).unwrap_err().contains("sparse page"));
    let mut p = params(MAP_ORDERED);
    p.queue = gpu.queue as u64;
    p.buffer = s.buffer;
    p.after = 5;
    p.value = 5;
    assert!(call(&mut p).is_err(), "a signal not above its wait");
    gpu.release_sparse(s);
    gpu.release_heap(h);
}

#[test]
fn the_gpu_reads_cpu_writes_through_pages_mapped_in_any_order() {
    let Some(mut gpu) = Gpu::get() else { return };
    let h = gpu.heap(PAGE * 4);
    let s = gpu.sparse(PAGE * 8);
    for page in 0..4 {
        for w in 0..WORDS {
            write(h.at(page, w), pattern(1, page, w));
        }
    }
    // Buffer pages 2..6 onto heap pages 3, 1, 2, 0.
    let order = [3u64, 1, 2, 0];
    let ops: Vec<TileOp> = order
        .iter()
        .enumerate()
        .map(|(i, &hp)| op(2 + i as u64, &h, hp, 1))
        .collect();
    let v = gpu.map(&s, &ops, &[]);
    assert!(v > 0);
    let (_, out, out_gpu) = gpu.plain(WORDS * 4);
    gpu.run(Args {
        dst: out_gpu,
        src: s.gpu + 2 * PAGE,
        count: (WORDS * 4) as u32,
        ..Args::default()
    });
    for (i, &hp) in order.iter().enumerate() {
        for w in (0..WORDS).step_by(97).chain([WORDS - 1]) {
            // SAFETY: inside `out`.
            let got = read(unsafe { out.add(i * WORDS + w) });
            assert_eq!(got, pattern(1, hp, w), "buffer page {} word {w}", 2 + i);
        }
    }
    // The CPU writes again, between submissions: the GPU sees it, no copy.
    write(h.at(1, 5), 0xdead_beef);
    gpu.run(Args {
        dst: out_gpu,
        src: s.gpu + 3 * PAGE,
        count: WORDS as u32,
        ..Args::default()
    });
    // SAFETY: inside `out`.
    assert_eq!(read(unsafe { out.add(5) }), 0xdead_beef);
    gpu.release_sparse(s);
    gpu.release_heap(h);
}

#[test]
fn the_cpu_reads_gpu_writes_at_the_heap_address() {
    let Some(mut gpu) = Gpu::get() else { return };
    let h = gpu.heap(PAGE * 4);
    let s = gpu.sparse(PAGE * 4);
    for page in 0..4 {
        for w in 0..WORDS {
            write(h.at(page, w), 0);
        }
    }
    // Buffer pages 0..4 onto heap pages 2, 0, 3, 1, in two runs.
    gpu.map(&s, &[op(0, &h, 2, 1), op(1, &h, 0, 1)], &[]);
    gpu.map(&s, &[op(2, &h, 3, 1), op(3, &h, 1, 1)], &[]);
    gpu.run(Args {
        dst: s.gpu,
        count: (WORDS * 4) as u32,
        value: 1000,
        ..Args::default()
    });
    for (bp, hp) in [(0usize, 2u64), (1, 0), (2, 3), (3, 1)] {
        for w in (0..WORDS).step_by(101).chain([WORDS - 1]) {
            assert_eq!(
                read(h.at(hp, w)),
                1000 + (bp * WORDS + w) as u32,
                "heap page {hp} word {w}"
            );
        }
    }
    // Through the heap's own buffer too: the GPU address of the heap.
    let (_, out, out_gpu) = gpu.plain(WORDS);
    gpu.run(Args {
        dst: out_gpu,
        src: h.gpu + 2 * PAGE,
        count: WORDS as u32,
        ..Args::default()
    });
    // SAFETY: inside `out`.
    let got = read(unsafe { out.add(9) });
    assert_eq!(got, 1009, "heap page 2 = buffer page 0");
    gpu.release_sparse(s);
    gpu.release_heap(h);
}

#[test]
fn unmaps_come_before_maps_and_remaps_reach_the_next_work() {
    let Some(mut gpu) = Gpu::get() else { return };
    let a = gpu.heap(PAGE * 2);
    let b = gpu.heap(PAGE * 2);
    let s = gpu.sparse(PAGE * 4);
    for page in 0..2 {
        for w in 0..WORDS {
            write(a.at(page, w), pattern(1, page, w));
            write(b.at(page, w), pattern(2, page, w));
        }
    }
    let (_, out, out_gpu) = gpu.plain(WORDS * 2);
    let read_pages = |at: u64, pages: u32| {
        gpu.run(Args {
            dst: out_gpu,
            src: s.gpu + at * PAGE,
            count: pages * WORDS as u32,
            ..Args::default()
        });
    };
    gpu.map(&s, &[op(0, &a, 0, 2)], &[]);
    read_pages(0, 2);
    // SAFETY: inside `out`.
    assert_eq!(read(unsafe { out.add(WORDS + 3) }), pattern(1, 1, 3));
    // Unmap both, then map page 1 onto b's page 0 in the same call: the
    // unmap comes first, so the map stands.
    gpu.map(
        &s,
        &[op(1, &b, 0, 1)],
        &[TileUnmap {
            buffer_page: 0,
            count: 2,
        }],
    );
    read_pages(1, 1);
    // SAFETY: inside `out`.
    assert_eq!(read(unsafe { out.add(3) }), pattern(2, 0, 3));
    // A run of pages mapped by one op: buffer pages 2..4 onto b's 0..2.
    gpu.map(&s, &[op(2, &b, 0, 2)], &[]);
    read_pages(2, 2);
    // SAFETY: inside `out`.
    unsafe {
        assert_eq!(read(out.add(4)), pattern(2, 0, 4));
        assert_eq!(read(out.add(WORDS + 4)), pattern(2, 1, 4));
    }
    gpu.release_sparse(s);
    gpu.release_heap(a);
    gpu.release_heap(b);
}

#[test]
fn one_call_maps_pages_of_several_heaps() {
    let Some(mut gpu) = Gpu::get() else { return };
    let a = gpu.heap(PAGE * 2);
    let b = gpu.heap(PAGE * 2);
    let s = gpu.sparse(PAGE * 4);
    for page in 0..2 {
        for w in 0..WORDS {
            write(a.at(page, w), pattern(1, page, w));
            write(b.at(page, w), pattern(2, page, w));
        }
    }
    // a, a, b, a: three runs by heap in one call.
    let plan = [(1u32, 1u64), (1, 0), (2, 1), (1, 1)];
    let ops: Vec<TileOp> = plan
        .iter()
        .enumerate()
        .map(|(i, &(tag, hp))| op(i as u64, if tag == 1 { &a } else { &b }, hp, 1))
        .collect();
    gpu.map(&s, &ops, &[]);
    let (_, out, out_gpu) = gpu.plain(WORDS * 4);
    gpu.run(Args {
        dst: out_gpu,
        src: s.gpu,
        count: (WORDS * 4) as u32,
        ..Args::default()
    });
    for (i, &(tag, hp)) in plan.iter().enumerate() {
        for w in [0, 1234, WORDS - 1] {
            // SAFETY: inside `out`.
            let got = read(unsafe { out.add(i * WORDS + w) });
            assert_eq!(got, pattern(tag, hp, w), "buffer page {i} word {w}");
        }
    }
    gpu.release_sparse(s);
    gpu.release_heap(a);
    gpu.release_heap(b);
}

/// Steps of the test kernel's loop that make a dispatch take tens of
/// milliseconds, so work and mappings would overlap if they were not
/// ordered.
const SPIN: u32 = 8_000_000;

/// What heap pages hold where no round wrote.
const SENTINEL: u32 = 0x05e4_71e1;

/// Words a spinning dispatch writes (each iteration its own word).
const SLOW_WORDS: u32 = 256;

/// After the work, heap page `k % 2` holds iteration k's words and the
/// other page still holds its sentinel there.
fn check_alternation(h: &Heap, rounds: u32) {
    for k in 0..rounds {
        let base = (k * SLOW_WORDS) as usize;
        let page = u64::from(k % 2);
        for w in [0, SLOW_WORDS as usize - 1] {
            assert_eq!(
                read(h.at(page, base + w)),
                k * 1000 + w as u32,
                "round {k}: its write reached the page mapped when it ran"
            );
            assert_eq!(
                read(h.at(1 - page, base + w)),
                SENTINEL,
                "round {k}: nothing reached the page mapped before or after it"
            );
        }
    }
}

#[test]
fn a_mapping_waits_for_the_work_before_it_and_the_work_after_waits_for_it() {
    let Some(mut gpu) = Gpu::get() else { return };
    let h = gpu.heap(PAGE * 2);
    let s = gpu.sparse(PAGE);
    for page in 0..2 {
        for w in 0..WORDS {
            write(h.at(page, w), SENTINEL);
        }
    }
    let scratch = gpu.plain(SLOW_WORDS as usize).2;
    let start = Instant::now();
    gpu.run(Args {
        dst: scratch,
        count: SLOW_WORDS,
        spin: SPIN,
        ..Args::default()
    });
    eprintln!("one spinning dispatch: {:?}", start.elapsed());
    gpu.map(&s, &[op(0, &h, 0, 1)], &[]);
    // Round k writes through buffer page 0 while it is mapped onto heap
    // page k % 2; the remap after it is asked for at once, with no wait on
    // the CPU, and the next round is committed right behind it.
    let rounds = 8;
    let mut cmdbufs = Vec::new();
    let mut last = 0;
    for k in 0..rounds {
        let c = gpu.cmdbuf();
        gpu.dispatch(
            c,
            Args {
                dst: s.gpu + u64::from(k * SLOW_WORDS) * 4,
                count: SLOW_WORDS,
                value: k * 1000,
                spin: SPIN,
                ..Args::default()
            },
        );
        gpu.commit(c);
        cmdbufs.push(c);
        last = gpu.map(&s, &[op(0, &h, u64::from((k + 1) % 2), 1)], &[]);
    }
    for c in cmdbufs {
        gpu.done(c);
    }
    gpu.wait(last, 5000).expect("the last mapping");
    check_alternation(&h, rounds);
    gpu.release_sparse(s);
    gpu.release_heap(h);
}

/// As above, with the order made by our own command buffers' signals and
/// waits ([`MAP_ORDERED`], [`CMDBUF_SIGNAL`], [`CMDBUF_WAIT`]); with
/// `held`, every command buffer is committed only after all the mappings
/// were asked for (held launches).
fn ordered_by_our_command_buffers(held: bool) {
    let Some(mut gpu) = Gpu::get() else { return };
    let h = gpu.heap(PAGE * 2);
    let s = gpu.sparse(PAGE);
    for page in 0..2 {
        for w in 0..WORDS {
            write(h.at(page, w), SENTINEL);
        }
    }
    // Values continue from wherever the queue's event is.
    let (_, base) = gpu.event();
    let first = base + 1;
    gpu.map_ordered(&s, &[op(0, &h, 0, 1)], &[], 0, first);
    let rounds = 8u64;
    let after = |k: u64| first + 1 + 2 * k;
    let signal = |k: u64| first + 2 + 2 * k;
    let mut cmdbufs = Vec::new();
    for k in 0..rounds {
        let c = gpu.cmdbuf();
        gpu.encode(CMDBUF_WAIT, c, if k == 0 { first } else { signal(k - 1) });
        gpu.dispatch(
            c,
            Args {
                dst: s.gpu + k * u64::from(SLOW_WORDS) * 4,
                count: SLOW_WORDS,
                value: k as u32 * 1000,
                spin: SPIN,
                ..Args::default()
            },
        );
        gpu.encode(CMDBUF_SIGNAL, c, after(k));
        if !held {
            gpu.commit(c);
        }
        cmdbufs.push(c);
        gpu.map_ordered(&s, &[op(0, &h, (k + 1) % 2, 1)], &[], after(k), signal(k));
    }
    if held {
        for &c in &cmdbufs {
            gpu.commit(c);
        }
    }
    for c in cmdbufs {
        gpu.done(c);
    }
    gpu.wait(signal(rounds - 1), 5000)
        .expect("the last mapping");
    assert_eq!(gpu.event().1, signal(rounds - 1));
    check_alternation(&h, rounds as u32);
    gpu.release_sparse(s);
    gpu.release_heap(h);
}

#[test]
fn ordered_mappings_follow_our_command_buffers() {
    ordered_by_our_command_buffers(false);
}

#[test]
fn ordered_mappings_follow_held_command_buffers() {
    ordered_by_our_command_buffers(true);
}

#[test]
fn a_late_mapping_is_kicked_and_told_and_still_waited_for() {
    let Some(mut gpu) = Gpu::get() else { return };
    let h = gpu.heap(4 * PAGE);
    let s = gpu.sparse(4 * PAGE);
    let (_, at) = gpu.event();
    // A mapping behind a value nobody signals yet: late by construction.
    let (after, signal) = (at + 1, at + 2);
    gpu.map_ordered(&s, &[op(0, &h, 2, 2)], &[], after, signal);
    let queue = gpu.queue as u64;
    let kicked = |timeout_ms: u64| {
        let mut p = params(WAIT_KICKED);
        p.queue = queue;
        p.value = signal;
        p.timeout_ms = timeout_ms;
        p.after = 5;
        p.size = KICK_HEARTBEAT | KICK_MTL4_COMMIT | KICK_SECOND_QUEUE | KICK_AGAIN;
        call(&mut p)
    };
    let start = Instant::now();
    assert!(
        kicked(600).is_err(),
        "no kick may signal what the mapping waits for"
    );
    assert!(start.elapsed().as_millis() >= 600);
    assert_eq!(gpu.event().1, at);
    // Signalled by a command buffer of ours: the mapping is made, and the
    // pages read the heap's (also where a second queue mapped them first).
    let c = gpu.cmdbuf();
    gpu.encode(CMDBUF_SIGNAL, c, after);
    gpu.commit(c);
    kicked(5000).expect("the mapping once its wait is over");
    for w in 0..4 {
        write(h.at(2, w), 0xabc0 + w as u32);
    }
    let (_, out, out_gpu) = gpu.plain(4);
    gpu.run(Args {
        dst: out_gpu,
        src: s.gpu,
        count: 4,
        ..Args::default()
    });
    for w in 0..4 {
        // SAFETY: the plain buffer's four words.
        assert_eq!(read(unsafe { out.add(w) }), 0xabc0 + w as u32);
    }
    // A wait that is not late says nothing and kicks nothing.
    kicked(1000).expect("already there");
}

#[test]
fn waits_time_out_and_mappings_keep_what_they_name() {
    let Some(mut gpu) = Gpu::get() else { return };
    let (event, at) = gpu.event();
    assert_ne!(event, 0);
    let start = Instant::now();
    assert!(gpu.wait(at + 1000, 20).is_err(), "a value nobody signals");
    assert!(start.elapsed().as_millis() < 2000);
    // The caller lets go of the heap and the buffer right after asking for
    // the mapping; the mapping keeps them until it is done.
    let h = gpu.heap(PAGE);
    let s = gpu.sparse(PAGE);
    let (heap, buffer) = (h.heap, s.buffer);
    // SAFETY: live objects; retain counts only compared, never relied on.
    let before = unsafe { send!(heap as Id, c"retainCount"; -> u64) };
    let v = gpu.map(&s, &[op(0, &h, 0, 1)], &[]);
    // SAFETY: as above.
    let during = unsafe { send!(heap as Id, c"retainCount"; -> u64) };
    assert!(during > before, "the mapping keeps the heap");
    gpu.wait(v, 5000).expect("the mapping");
    // SAFETY: as above.
    let after = unsafe { send!(heap as Id, c"retainCount"; -> u64) };
    assert!(after < during, "and lets go once it is done");
    let v = gpu.map(&s, &[op(0, &h, 0, 1)], &[]);
    gpu.release_sparse(s);
    gpu.release_heap(h);
    let _ = (heap, buffer);
    gpu.wait(v, 5000).expect("the mapping of released objects");
    // The queue's state goes with what it kept (Drop).
}

#[test]
fn unmapped_pages_read_zero_and_never_reach_their_old_heap_page() {
    let Some(mut gpu) = Gpu::get() else { return };
    let h = gpu.heap(PAGE * 2);
    let s = gpu.sparse(PAGE * 20);
    for page in 0..2 {
        for w in 0..WORDS {
            write(h.at(page, w), pattern(1, page, w));
        }
    }
    let (_, out, out_gpu) = gpu.plain(WORDS * 18);
    let read_pages = |at: u64, pages: u32| {
        gpu.run(Args {
            dst: out_gpu,
            src: s.gpu + at * PAGE,
            count: pages * WORDS as u32,
            ..Args::default()
        });
    };
    gpu.map(&s, &[op(0, &h, 0, 1), op(1, &h, 1, 1)], &[]);
    read_pages(0, 2);
    // SAFETY: inside `out`.
    assert_eq!(read(unsafe { out.add(WORDS + 8) }), pattern(1, 1, 8));
    gpu.map(
        &s,
        &[],
        &[TileUnmap {
            buffer_page: 0,
            count: 1,
        }],
    );
    // Later command buffers, some well after the unmap, read zero where
    // the old heap page now holds other data.
    for round in 0..5u32 {
        for w in 0..WORDS {
            write(h.at(0, w), 0x7700_0000 | round << 16 | w as u32);
        }
        read_pages(0, 2);
        for w in [0, 77, WORDS - 1] {
            // SAFETY: inside `out`.
            assert_eq!(read(unsafe { out.add(w) }), 0, "round {round} word {w}");
            // SAFETY: inside `out`.
            assert_eq!(read(unsafe { out.add(WORDS + w) }), pattern(1, 1, w));
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    // A run longer than the zero heap: pages 1..19 (with 1 mapped before).
    gpu.map(
        &s,
        &[],
        &[TileUnmap {
            buffer_page: 1,
            count: 18,
        }],
    );
    for w in 0..WORDS {
        write(h.at(1, w), 0x6600_0000 | w as u32);
    }
    read_pages(1, 18);
    // SAFETY: inside `out`.
    let all = unsafe { std::slice::from_raw_parts(out, WORDS * 18) };
    assert!(all.iter().all(|&v| v == 0), "18 unmapped pages read zero");
    // The zero pages stay zero: mapped again, the heap page reads as the CPU wrote it.
    gpu.map(&s, &[op(1, &h, 1, 1)], &[]);
    read_pages(1, 1);
    // SAFETY: inside `out`.
    assert_eq!(read(unsafe { out.add(5) }), 0x6600_0005);
    gpu.release_sparse(s);
    gpu.release_heap(h);
}

/// Words each pipelined read copies.
const READ_WORDS: usize = 1024;

/// Page 0 of a sparse buffer cycles through heap page 0, heap page 1 and
/// unmapped, remapped after every read with no wait on the CPU; every read
/// must see exactly the page mapped when it was committed. `ordered` takes
/// [`MAP_ORDERED`] with the signal at the end of each read's command
/// buffer and the wait at the start of the next; else [`MAP`].
fn remaps_between_pipelined_reads(ordered: bool) {
    let Some(mut gpu) = Gpu::get() else { return };
    let h = gpu.heap(PAGE * 2);
    let s = gpu.sparse(PAGE);
    for page in 0..2 {
        for w in 0..WORDS {
            write(h.at(page, w), 0xA000_0000 | (page as u32) << 24 | w as u32);
        }
    }
    let expect = |k: usize, w: usize| match k % 3 {
        0 => 0xA000_0000 | w as u32,
        1 => 0xA100_0000 | w as u32,
        _ => 0,
    };
    let rounds = 300usize;
    let (_, out, out_gpu) = gpu.plain(READ_WORDS * rounds);
    let (_, base) = gpu.event();
    let mut value = base;
    let mut next = || {
        value += 1;
        value
    };
    let first = next();
    gpu.map_ordered(&s, &[op(0, &h, 0, 1)], &[], 0, first);
    let mut waited = first;
    let mut cmdbufs = Vec::new();
    let mut last = first;
    let start = Instant::now();
    for k in 0..rounds {
        let c = gpu.cmdbuf();
        if ordered {
            gpu.encode(CMDBUF_WAIT, c, waited);
        }
        gpu.dispatch(
            c,
            Args {
                dst: out_gpu + (k * READ_WORDS * 4) as u64,
                src: s.gpu,
                count: READ_WORDS as u32,
                // Every seventh read lingers, so reads and remaps overlap at
                // different points.
                spin: if k % 7 == 3 { 200_000 } else { 0 },
                ..Args::default()
            },
        );
        let (ops, unmaps): (Vec<TileOp>, Vec<TileUnmap>) = match (k + 1) % 3 {
            0 => (vec![op(0, &h, 0, 1)], vec![]),
            1 => (vec![op(0, &h, 1, 1)], vec![]),
            _ => (
                vec![],
                vec![TileUnmap {
                    buffer_page: 0,
                    count: 1,
                }],
            ),
        };
        if ordered {
            let after = next();
            gpu.encode(CMDBUF_SIGNAL, c, after);
            gpu.commit(c);
            let signal = next();
            gpu.map_ordered(&s, &ops, &unmaps, after, signal);
            waited = signal;
            last = signal;
        } else {
            gpu.commit(c);
            last = gpu.map(&s, &ops, &unmaps);
        }
        cmdbufs.push(c);
    }
    for c in cmdbufs {
        gpu.done(c);
    }
    gpu.wait(last, 5000).expect("the last mapping");
    eprintln!(
        "{rounds} reads with a remap after each ({}): {:?}",
        if ordered { "ordered" } else { "self-ordered" },
        start.elapsed()
    );
    // SAFETY: inside `out`.
    let all = unsafe { std::slice::from_raw_parts(out, READ_WORDS * rounds) };
    let stale = (0..rounds)
        .flat_map(|k| (0..READ_WORDS).map(move |w| (k, w)))
        .filter(|&(k, w)| all[k * READ_WORDS + w] != expect(k, w))
        .count();
    assert_eq!(stale, 0, "stale words of {}", rounds * READ_WORDS);
    gpu.release_sparse(s);
    gpu.release_heap(h);
}

#[test]
fn remaps_between_pipelined_reads_are_never_stale() {
    remaps_between_pipelined_reads(false);
}

#[test]
fn ordered_remaps_between_pipelined_reads_are_never_stale() {
    remaps_between_pipelined_reads(true);
}

/// D3D12's `D3D12_TILE_RANGE_FLAG_REUSE_SINGLE_TILE`: many buffer pages onto
/// one heap page, sent as one op of count 1 per buffer page (Metal's map
/// mode always walks the heap in step with the buffer, so a repeat is split
/// into such ops in any case; they are cheap). Reads only: GPU writes to
/// one heap page through two buffer pages are not coherent (spike B4).
#[test]
fn many_buffer_pages_read_one_heap_page() {
    let Some(mut gpu) = Gpu::get() else { return };
    let h = gpu.heap(PAGE * 2);
    let pages = 4096u64;
    let s = gpu.sparse(PAGE * pages);
    for w in 0..WORDS {
        write(h.at(1, w), pattern(3, 1, w));
    }
    let ops: Vec<TileOp> = (0..pages).map(|bp| op(bp, &h, 1, 1)).collect();
    let start = Instant::now();
    let v = gpu.map(&s, &ops, &[]);
    let asked = start.elapsed();
    gpu.wait(v, 5000).expect("the mapping");
    eprintln!(
        "{pages} one-page ops onto one heap page: {asked:?} to ask, {:?} until done",
        start.elapsed()
    );
    let (_, out, out_gpu) = gpu.plain(WORDS * 8);
    for at in [0, 1, 2, 777, pages - 8] {
        gpu.run(Args {
            dst: out_gpu,
            src: s.gpu + at * PAGE,
            count: (WORDS * 8) as u32,
            ..Args::default()
        });
        for i in 0..8 {
            for w in [0, 4321, WORDS - 1] {
                // SAFETY: inside `out`.
                let got = read(unsafe { out.add(i * WORDS + w) });
                assert_eq!(
                    got,
                    pattern(3, 1, w),
                    "buffer page {} word {w}",
                    at as usize + i
                );
            }
        }
    }
    gpu.release_sparse(s);
    gpu.release_heap(h);
}

/// Asks for a mapping at once (no wait for work before) and waits for it on
/// the CPU: (ms to ask, ms until done).
fn timed_map(gpu: &Gpu, s: &Sparse, ops: &[TileOp], value: &mut u64) -> (f64, f64) {
    *value += 2;
    let start = Instant::now();
    gpu.map_ordered(s, ops, &[], 0, *value);
    let asked = start.elapsed().as_secs_f64() * 1e3;
    gpu.wait(*value, 60_000).expect("the mapping");
    (asked, start.elapsed().as_secs_f64() * 1e3)
}

/// Probe (tile-mapping stall in two GTA runs): what a mapping
/// costs by how many buffer pages one heap page already shows at, by which
/// of them are remapped, by the ops' shape, and with work in flight.
#[test]
#[ignore = "a probe: prints times"]
fn probe_mapping_times() {
    let Some(mut gpu) = Gpu::get() else { return };
    let z = gpu.heap(PAGE * 2);
    let h = gpu.heap(PAGE * 64);
    let per = 32_768u64;
    let buffers: u64 = std::env::var("PROBE_BUFFERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4);
    let sparse: Vec<Sparse> = (0..buffers).map(|_| gpu.sparse(PAGE * per)).collect();
    let mut value = gpu.event().1;
    // 1. Every page of every buffer onto zero page 0, 1024 one-page ops a call.
    for (b, s) in sparse.iter().enumerate() {
        let (mut worst, mut sum, mut n) = (0f64, 0f64, 0u32);
        for first in (0..per).step_by(1024) {
            let ops: Vec<TileOp> = (first..first + 1024).map(|p| op(p, &z, 0, 1)).collect();
            let (_, done) = timed_map(&gpu, s, &ops, &mut value);
            worst = worst.max(done);
            sum += done;
            n += 1;
        }
        eprintln!(
            "buffer {b}: {} pages already on the zero page: 1024 one-page ops onto it take {:.2} ms a call, at most {worst:.2}",
            b as u64 * per,
            sum / f64::from(n)
        );
    }
    // 2. Pages off the zero page onto the heap, the oldest and the newest,
    // as one-page ops (scattered) and as one op.
    for (what, b, first) in [
        ("oldest", 0usize, 0u64),
        ("newest", sparse.len() - 1, per - 2048),
        ("middle", sparse.len() / 2, 9000),
    ] {
        let s = &sparse[b];
        let ops: Vec<TileOp> = (0..1024).map(|k| op(first + k, &h, k % 64, 1)).collect();
        let (_, single) = timed_map(&gpu, s, &ops, &mut value);
        let ops: Vec<TileOp> = (0..16)
            .map(|k| op(first + 1024 + k * 64, &h, 0, 64))
            .collect();
        let (_, runs) = timed_map(&gpu, s, &ops, &mut value);
        // And back onto the zero page.
        let ops: Vec<TileOp> = (0..2048).map(|k| op(first + k, &z, 0, 1)).collect();
        let (_, back) = timed_map(&gpu, s, &ops, &mut value);
        eprintln!(
            "{what} pages off the zero page: 1024 one-page ops {single:.2} ms, 16 runs of 64 {runs:.2} ms; 2048 back onto it {back:.2} ms"
        );
    }
    // 3. The same with a dispatch in flight that reads the buffer's page 0
    // (mapped onto the heap first) for a while.
    let s = &sparse[0];
    timed_map(&gpu, s, &[op(0, &h, 0, 1)], &mut value);
    let (_, _, out) = gpu.plain(SLOW_WORDS as usize);
    for round in 0..3 {
        let c = gpu.cmdbuf();
        gpu.dispatch(
            c,
            Args {
                dst: out,
                src: s.gpu,
                count: SLOW_WORDS.min(WORDS as u32),
                spin: SPIN * 8,
                ..Args::default()
            },
        );
        let start = Instant::now();
        gpu.commit(c);
        let ops: Vec<TileOp> = (0..1024).map(|k| op(4096 + k, &h, k % 64, 1)).collect();
        let (_, other) = timed_map(&gpu, s, &ops, &mut value);
        let ops: Vec<TileOp> = (0..1024).map(|k| op(4096 + k, &z, 0, 1)).collect();
        let (_, zeros) = timed_map(&gpu, s, &ops, &mut value);
        let mapped = start.elapsed().as_secs_f64() * 1e3;
        gpu.done(c);
        eprintln!(
            "round {round}, a dispatch reading the buffer in flight ({:.0} ms): 1024 other pages mapped in {other:.2} ms, onto zeros {zeros:.2} ms (both done {mapped:.0} ms after its commit)",
            start.elapsed().as_secs_f64() * 1e3
        );
    }
    for s in sparse {
        gpu.release_sparse(s);
    }
    gpu.release_heap(h);
    gpu.release_heap(z);
}

#[repr(C)]
struct NsRange {
    location: u64,
    length: u64,
}

/// A blit encoder in `cmdbuf` that waits for `fence`, fills four bytes of
/// `scratch` and updates the fence, as our D3D12's fence encoders do.
fn fence_blit(cmdbuf: Id, fence: Id, scratch: Id) {
    // SAFETY: Metal calls with their methods' signatures.
    unsafe {
        let e = send!(cmdbuf, c"blitCommandEncoder"; -> Id);
        send!(e, c"waitForFence:", fence => Id; -> ());
        send!(
            e,
            c"fillBuffer:range:value:",
            scratch => Id,
            NsRange { location: 0, length: 4 } => NsRange,
            0u8 => u8;
            -> ()
        );
        send!(e, c"updateFence:", fence => Id; -> ());
        send!(e, c"endEncoding"; -> ());
    }
}

/// Probe (the same two GTA runs): after `PROBE_IDLE_MS` (a list) with
/// nothing committed, `PROBE_CHAIN` mappings in a row as our D3D12 submits
/// them (a command buffer each: fence, signal, the mapping on the MTL4
/// queue, wait, fence), with nothing else on the GPU, and then nothing more
/// committed. Prints when each command buffer ended after its commit and
/// its GPU times. `PROBE_HAZARD` 1 (default): every mapping waits for the
/// work before it; 0: none does; 2: every other one.
#[test]
#[ignore = "a probe: prints times"]
fn probe_chain_after_idle() {
    let Some(mut gpu) = Gpu::get() else { return };
    let h = gpu.heap(PAGE * 64);
    let s = gpu.sparse(PAGE * 4096);
    let (scratch, _, _) = gpu.plain(16);
    // SAFETY: a Metal call with its method's signature.
    let fence = unsafe { send!(gpu.device, c"newFence"; -> Id) };
    assert!(!fence.is_null());
    let env =
        |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.to_string());
    let idles: Vec<u64> = env("PROBE_IDLE_MS", "0,1000,3000,5000")
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    let chain: u64 = env("PROBE_CHAIN", "20").parse().expect("PROBE_CHAIN");
    let hazard: u32 = env("PROBE_HAZARD", "1").parse().expect("PROBE_HAZARD");
    let per: u64 = env("PROBE_OPS", "64").parse().expect("PROBE_OPS");
    let mut value = gpu.event().1;
    let mut flip = 0u64;
    for idle in idles {
        std::thread::sleep(std::time::Duration::from_millis(idle));
        let start = Instant::now();
        let mut cmdbufs = Vec::new();
        for k in 0..chain {
            let waits = match hazard {
                0 => false,
                1 => true,
                _ => k % 2 == 1,
            };
            let (after, signal) = (value + 1, value + 2);
            value += 2;
            flip += 1;
            let ops: Vec<TileOp> = (0..per)
                .map(|p| op(k * per + p, &h, (p + flip) % 64, 1))
                .collect();
            let c = gpu.cmdbuf();
            if waits {
                fence_blit(c, fence, scratch);
                gpu.encode(CMDBUF_SIGNAL, c, after);
            }
            gpu.map_ordered(&s, &ops, &[], if waits { after } else { 0 }, signal);
            gpu.encode(CMDBUF_WAIT, c, signal);
            fence_blit(c, fence, scratch);
            gpu.commit(c);
            cmdbufs.push((c, start.elapsed().as_secs_f64() * 1e3, waits));
        }
        let committed = start.elapsed().as_secs_f64() * 1e3;
        let mut line = String::new();
        let (mut worst, mut prev) = (0f64, committed);
        for (k, (c, at, waits)) in cmdbufs.into_iter().enumerate() {
            // SAFETY: a committed command buffer of ours; the properties
            // are doubles.
            let (gs, ge) = unsafe {
                send!(c, c"waitUntilCompleted"; -> ());
                assert_eq!(
                    send!(c, c"status"; -> u64),
                    4,
                    "the command buffer completed"
                );
                let t = (
                    send!(c, c"GPUStartTime"; -> f64),
                    send!(c, c"GPUEndTime"; -> f64),
                );
                send!(c, c"release"; -> ());
                t
            };
            let done = start.elapsed().as_secs_f64() * 1e3;
            worst = worst.max(done - prev.max(at));
            prev = done;
            if k < 6 || done - at > 50.0 {
                line += &format!(
                    " #{k}{} +{:.1}ms(gpu {:.2})",
                    if waits { "h" } else { "n" },
                    done - at,
                    (ge - gs) * 1e3
                );
            }
        }
        eprintln!(
            "idle {idle} ms, then {chain} mappings of {per} one-page ops (hazard mode {hazard}) committed in {committed:.1} ms: all done after {:.1} ms, the longest step {worst:.1} ms;{line}",
            start.elapsed().as_secs_f64() * 1e3
        );
    }
    // SAFETY: our fence.
    unsafe { send!(fence, c"release"; -> ()) };
    gpu.release_sparse(s);
    gpu.release_heap(h);
}

/// Probe (a GTA run: a mapping of 3 tiles that waits for nothing took
/// 464 ms and one of 1024 tiles 4 s on the MTL4 queue while a fill on
/// another queue took 0.6 ms; the title's heaps are up to 6 GiB, the tests'
/// 4 MiB): what a mapping of one page costs by the size of the heap it maps
/// from (`PROBE_HEAP_MB`, a list; every page of the heap written first, as
/// title memory is), again after `PROBE_IDLE_MS` with nothing committed,
/// and with `PROBE_WORK=1` right after a dispatch that reads the heap
/// through our queue. One heap at a time, released before the next.
#[test]
#[ignore = "a probe: prints times"]
fn probe_mapping_by_heap_size() {
    let Some(mut gpu) = Gpu::get() else { return };
    let env =
        |name: &str, default: &str| std::env::var(name).unwrap_or_else(|_| default.to_string());
    let sizes: Vec<u64> = env("PROBE_HEAP_MB", "4,64,1024")
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .collect();
    let idle: u64 = env("PROBE_IDLE_MS", "3000").parse().expect("PROBE_IDLE_MS");
    let work = env("PROBE_WORK", "0") == "1";
    let s = gpu.sparse(PAGE * 32_768);
    let (_, _, out) = gpu.plain(SLOW_WORDS as usize);
    let mut value = gpu.event().1;
    for mb in sizes {
        let made = Instant::now();
        let h = gpu.heap(mb << 20);
        let pages = h.size / PAGE;
        // SAFETY: the heap's own memory, all of it.
        unsafe { std::ptr::write_bytes(h.cpu.cast::<u8>(), 0x5a, h.size as usize) };
        let made = made.elapsed().as_secs_f64() * 1e3;
        let mut line = format!("heap of {mb} MB (made and written in {made:.0} ms):");
        let round = |what: &str, n: u64, gpu: &Gpu, value: &mut u64, from: u64| {
            let mut times = Vec::new();
            for k in 0..n {
                let page = (from + k * 97) % pages;
                let (_, done) = timed_map(gpu, &s, &[op(from + k, &h, page, 1)], value);
                times.push(done);
            }
            let most = times.iter().copied().fold(0f64, f64::max);
            format!(
                " {what}: first {:.2} ms, then at most {:.2} ms;",
                times[0],
                times[1..].iter().copied().fold(0f64, f64::max).min(most)
            )
        };
        line += &round("8 mappings of one page", 8, &gpu, &mut value, 0);
        if work {
            gpu.run(Args {
                dst: out,
                src: s.gpu,
                count: SLOW_WORDS,
                ..Args::default()
            });
            line += &round("after a dispatch read it", 4, &gpu, &mut value, 100);
        }
        std::thread::sleep(std::time::Duration::from_millis(idle));
        line += &round(&format!("after {idle} ms idle"), 4, &gpu, &mut value, 200);
        // 1024 pages in 177 runs, as that run's 337th mapping.
        let ops: Vec<TileOp> = (0..177)
            .map(|k| {
                op(
                    1000 + k * 8,
                    &h,
                    (k * 131) % (pages - 8),
                    if k < 121 { 7 } else { 3 },
                )
            })
            .collect();
        let (_, done) = timed_map(&gpu, &s, &ops, &mut value);
        line += &format!(" 1015 pages in 177 runs: {done:.2} ms");
        eprintln!("{line}");
        // Onto pages that show nothing of the heap any more, then let go.
        let z = gpu.heap(PAGE * 2);
        let ops: Vec<TileOp> = (0..2500).map(|p| op(p, &z, 0, 1)).collect();
        timed_map(&gpu, &s, &ops, &mut value);
        gpu.release_heap(h);
        gpu.release_heap(z);
    }
    gpu.release_sparse(s);
}

/// Probe (a GTA run: 40 reserved buffers of 66 GiB in all, 11.7 GiB of
/// heaps, about 240,000 tiles mapped when small mappings began to take
/// 0.2 to 4 s): what a mapping of three pages costs with `PROBE_BUFFERS`
/// sparse buffers of 2 GiB (40), each with `PROBE_MAPPED` pages (6000)
/// mapped onto a heap of `PROBE_HEAP_MB` (2048), all resident on our queue,
/// alone and with a dispatch reading a sparse buffer between each two; and
/// 1024 pages in 177 runs; and the same mappings while the count of mapped
/// pages grows.
#[test]
#[ignore = "a probe: prints times"]
fn probe_mapping_at_the_titles_scale() {
    let Some(mut gpu) = Gpu::get() else { return };
    let env = |name: &str, default: u64| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let (buffers, mapped, mb) = (
        env("PROBE_BUFFERS", 40),
        env("PROBE_MAPPED", 6000),
        env("PROBE_HEAP_MB", 2048),
    );
    let h = gpu.heap(mb << 20);
    // SAFETY: the heap's own memory, all of it.
    unsafe { std::ptr::write_bytes(h.cpu.cast::<u8>(), 0x5a, h.size as usize) };
    let pages = h.size / PAGE;
    let (_, _, out) = gpu.plain(SLOW_WORDS as usize);
    let mut value = gpu.event().1;
    let mut sparse: Vec<Sparse> = Vec::new();
    let small = |gpu: &Gpu, sparse: &[Sparse], value: &mut u64, work: bool| -> (f64, f64) {
        let (mut sum, mut most) = (0f64, 0f64);
        for k in 0..20u64 {
            let s = &sparse[(k as usize * 7) % sparse.len()];
            if work {
                gpu.run(Args {
                    dst: out,
                    src: s.gpu,
                    count: SLOW_WORDS,
                    ..Args::default()
                });
            }
            let ops = [op(20_000 + k * 3, &h, (k * 911) % (pages - 3), 3)];
            let (_, done) = timed_map(gpu, s, &ops, value);
            sum += done;
            most = most.max(done);
        }
        (sum / 20.0, most)
    };
    for b in 0..buffers {
        let s = gpu.sparse(PAGE * 32_768);
        let started = Instant::now();
        for first in (0..mapped).step_by(1024) {
            let n = (mapped - first).min(1024);
            let ops = [op(first, &h, (first + b * 1543) % (pages - n), n)];
            timed_map(&gpu, &s, &ops, &mut value);
        }
        let filled = started.elapsed().as_secs_f64() * 1e3;
        sparse.push(s);
        if (b + 1).is_power_of_two() || b + 1 == buffers {
            let (mean, most) = small(&gpu, &sparse, &mut value, false);
            eprintln!(
                "{} buffers, {} pages mapped (the last buffer's {mapped} in {filled:.1} ms): a mapping of 3 pages takes {mean:.2} ms, at most {most:.2} ms",
                b + 1,
                (b + 1) * mapped
            );
        }
    }
    let (mean, most) = small(&gpu, &sparse, &mut value, true);
    eprintln!("with a dispatch reading the buffer before each: {mean:.2} ms, at most {most:.2} ms");
    let s = &sparse[sparse.len() / 2];
    let ops: Vec<TileOp> = (0..177)
        .map(|k| {
            op(
                10_000 + k * 8,
                &h,
                (k * 131) % (pages - 8),
                if k < 121 { 7 } else { 3 },
            )
        })
        .collect();
    let (_, done) = timed_map(&gpu, s, &ops, &mut value);
    eprintln!("1015 pages in 177 runs in one call: {done:.2} ms");
    let started = Instant::now();
    for o in &ops {
        timed_map(
            &gpu,
            s,
            &[TileOp {
                heap_page: (o.heap_page + 9) % (pages - 8),
                ..*o
            }],
            &mut value,
        );
    }
    eprintln!(
        "the same 177 runs a call each, one after the other: {:.2} ms",
        started.elapsed().as_secs_f64() * 1e3
    );
    for s in sparse {
        gpu.release_sparse(s);
    }
    gpu.release_heap(h);
}

/// Mappings of three pages, timed, while another thread adds allocations to
/// the queue's residency set and removes them again, each with a commit (as
/// our D3D12 does for every resource the title makes and frees while it
/// loads), and with a present-like second queue left out: the game's
/// stalls (in two runs, a mapping that waits for nothing not made for up
/// to 5 s) against what a quiet process sees (0.03 to 1.9 ms).
/// `PROBE_BUFFERS` sparse buffers of 2 GiB (20), `PROBE_HEAP_MB` (64),
/// `PROBE_CHURN` what the other thread makes: 0 nothing, 1 buffers of
/// 64 KiB, 2 heaps of 16 MB (wired whole once resident), 3 sparse buffers
/// of 2 GiB.
#[test]
#[ignore = "a probe: prints times"]
fn probe_mapping_under_residency_churn() {
    let Some(mut gpu) = Gpu::get() else { return };
    let env = |name: &str, default: u64| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let (buffers, mb, rounds) = (
        env("PROBE_BUFFERS", 20),
        env("PROBE_HEAP_MB", 64),
        env("PROBE_ROUNDS", 300),
    );
    let h = gpu.heap(mb << 20);
    let pages = h.size / PAGE;
    let mut value = gpu.event().1;
    let mut sparse: Vec<Sparse> = Vec::new();
    for b in 0..buffers {
        let s = gpu.sparse(PAGE * 32_768);
        let ops = [op(0, &h, (b * 37) % (pages - 512), 512)];
        timed_map(&gpu, &s, &ops, &mut value);
        sparse.push(s);
    }
    // The set exists now (the heap and the buffers are in it).
    let (device, queue, set) = (gpu.device as u64, gpu.queue as u64, gpu.set);
    // `PROBE_EXCLUDE=1`: a lock keeps a change of the set and a mapping in
    // flight apart, as our D3D12 does (`residency::hold`).
    let exclude = env("PROBE_EXCLUDE", 0) == 1;
    let apart = std::sync::Mutex::new(());
    for churn in [0u64, 1, 2, 3, 0] {
        if churn != 0 && env("PROBE_CHURN", churn) != churn {
            continue;
        }
        let stop = std::sync::atomic::AtomicBool::new(false);
        let churned = std::sync::atomic::AtomicU64::new(0);
        let (mut sum, mut most, mut late) = (0f64, 0f64, 0u32);
        std::thread::scope(|scope| {
            if churn != 0 {
                scope.spawn(|| {
                    let change = |add: &[u64], remove: &[u64]| {
                        let _apart = exclude.then(|| apart.lock().unwrap());
                        let mut p = ResidencyParams {
                            device,
                            queue,
                            set,
                            add: add.as_ptr(),
                            adds: add.len() as u64,
                            remove: remove.as_ptr(),
                            removes: remove.len() as u64,
                            error: [0; 256],
                        };
                        // SAFETY: live objects and arrays.
                        unsafe { crate::residency::apply(&mut p) }.expect("residency");
                    };
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        // SAFETY: Metal calls with their methods' signatures
                        // and the tiles calls, on objects made here.
                        unsafe {
                            match churn {
                                1 => {
                                    let b = send!(
                                        device as Id,
                                        c"newBufferWithLength:options:",
                                        PAGE => u64,
                                        0x100u64 => u64;
                                        -> Id
                                    );
                                    change(&[b as u64], &[]);
                                    change(&[], &[b as u64]);
                                    send!(b, c"release"; -> ());
                                }
                                2 => {
                                    let mut p = params(HEAP_CREATE);
                                    p.device = device;
                                    p.page = PAGE as u32;
                                    p.size = 16 << 20;
                                    call(&mut p).expect("a heap");
                                    change(&[p.heap], &[]);
                                    change(&[], &[p.heap]);
                                    let mut r = params(HEAP_RELEASE);
                                    r.heap = p.heap;
                                    r.buffer = p.buffer;
                                    call(&mut r).expect("released");
                                }
                                _ => {
                                    let mut p = params(BUFFER_CREATE);
                                    p.device = device;
                                    p.page = PAGE as u32;
                                    p.size = PAGE * 32_768;
                                    call(&mut p).expect("a sparse buffer");
                                    change(&[p.buffer], &[]);
                                    change(&[], &[p.buffer]);
                                    let mut r = params(BUFFER_RELEASE);
                                    r.buffer = p.buffer;
                                    call(&mut r).expect("released");
                                }
                            }
                        }
                        churned.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                });
            }
            for k in 0..rounds {
                let s = &sparse[(k as usize * 7) % sparse.len()];
                let ops = [op(20_000 + (k % 500) * 3, &h, (k * 911) % (pages - 3), 3)];
                let (_, done) = {
                    let _apart = exclude.then(|| apart.lock().unwrap());
                    timed_map(&gpu, s, &ops, &mut value)
                };
                sum += done;
                most = most.max(done);
                late += u32::from(done >= 50.0);
            }
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        eprintln!(
            "churn {churn}{} ({} rounds of it meanwhile): {rounds} mappings of 3 pages take {:.2} ms each, at most {most:.2} ms, {late} of 50 ms or more",
            if exclude { ", kept apart" } else { "" },
            churned.load(std::sync::atomic::Ordering::Relaxed),
            sum / rounds as f64
        );
    }
    for s in sparse {
        gpu.release_sparse(s);
    }
    gpu.release_heap(h);
}

/// Mappings of three pages, timed, while other threads make compute
/// pipeline states from sources Metal has not compiled before (the game's
/// stalls came while its pipeline workers were compiling: in one run the late
/// mappings followed its bursts of new pipelines). `PROBE_PIPELINE_THREADS`
/// (8), `PROBE_ROUNDS` (300), `PROBE_KERNEL_LINES` (400: how long a
/// compile takes).
#[test]
#[ignore = "a probe: prints times"]
fn probe_mapping_while_pipelines_are_made() {
    let Some(mut gpu) = Gpu::get() else { return };
    let env = |name: &str, default: u64| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let (threads, rounds, lines) = (
        env("PROBE_PIPELINE_THREADS", 8),
        env("PROBE_ROUNDS", 300),
        env("PROBE_KERNEL_LINES", 400),
    );
    let ahead = env("PROBE_LIBRARIES_AHEAD", 40);
    let h = gpu.heap(64 << 20);
    let pages = h.size / PAGE;
    let mut value = gpu.event().1;
    let sparse: Vec<Sparse> = (0..4).map(|_| gpu.sparse(PAGE * 32_768)).collect();
    for s in &sparse {
        timed_map(&gpu, s, &[op(0, &h, 0, 512)], &mut value);
    }
    let device = gpu.device as u64;
    let seed = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(1, |d| d.as_nanos() as u64);
    // A library of a kernel no cache holds (its constants are new), or 0.
    let library = move |t: u64, n: u64| -> u64 {
        let mut body = String::new();
        for k in 0..lines {
            body.push_str(&format!(
                "    acc = acc * {}u + {}u + (acc >> {});\n",
                1_664_525 + 2 * k,
                seed.wrapping_mul(t + 1).wrapping_add(n * 7919 + k) & 0x7fff_ffff,
                1 + k % 13
            ));
        }
        let source = format!(
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void work(device uint* dst [[buffer(0)]], uint i [[thread_position_in_grid]]) {{\n    uint acc = i;\n{body}    dst[i] = acc;\n}}\n"
        );
        let source = std::ffi::CString::new(source).expect("no NUL");
        // SAFETY: Metal calls with their methods' signatures.
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let text = send!(
                objc_getClass(c"NSString".as_ptr()),
                c"stringWithUTF8String:",
                source.as_ptr() => *const c_char;
                -> Id
            );
            let mut error: Id = std::ptr::null_mut();
            let library = send!(
                device as Id,
                c"newLibraryWithSource:options:error:",
                text => Id,
                std::ptr::null_mut::<c_void>() => Id,
                &raw mut error => *mut Id;
                -> Id
            );
            objc_autoreleasePoolPop(pool);
            library as u64
        }
    };
    // A pipeline state of `library`'s kernel, made and let go: whether made.
    let pipeline = move |library: u64| -> bool {
        // SAFETY: Metal calls with their methods' signatures.
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let name = send!(
                objc_getClass(c"NSString".as_ptr()),
                c"stringWithUTF8String:",
                c"work".as_ptr() => *const c_char;
                -> Id
            );
            let function = send!(library as Id, c"newFunctionWithName:", name => Id; -> Id);
            let mut error: Id = std::ptr::null_mut();
            let pso = send!(
                device as Id,
                c"newComputePipelineStateWithFunction:error:",
                function => Id,
                &raw mut error => *mut Id;
                -> Id
            );
            let made = !pso.is_null();
            if made {
                send!(pso, c"release"; -> ());
            }
            send!(function, c"release"; -> ());
            objc_autoreleasePoolPop(pool);
            made
        }
    };
    // What the other threads do meanwhile: nothing; libraries and their
    // pipeline states; libraries only; pipeline states only, of libraries
    // compiled before the mappings start.
    for making in [
        "nothing",
        "libraries and pipeline states",
        "libraries only",
        "pipeline states only",
        "nothing",
    ] {
        let stop = std::sync::atomic::AtomicBool::new(false);
        let made = std::sync::atomic::AtomicU64::new(0);
        let (mut sum, mut most, mut late) = (0f64, 0f64, 0u32);
        let ready: Vec<Vec<u64>> = if making == "pipeline states only" {
            std::thread::scope(|scope| {
                let hs: Vec<_> = (0..threads)
                    .map(|t| {
                        scope.spawn(move || {
                            (0..ahead)
                                .map(|n| library(t + 100, n))
                                .filter(|&l| l != 0)
                                .collect::<Vec<u64>>()
                        })
                    })
                    .collect();
                hs.into_iter()
                    .map(|h| h.join().expect("compiled"))
                    .collect()
            })
        } else {
            Vec::new()
        };
        let started = Instant::now();
        std::thread::scope(|scope| {
            if making != "nothing" {
                for t in 0..threads {
                    let (stop, made) = (&stop, &made);
                    let mine: Vec<u64> = ready.get(t as usize).cloned().unwrap_or_default();
                    scope.spawn(move || {
                        let mut n = 0u64;
                        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                            n += 1;
                            match making {
                                "pipeline states only" => {
                                    let Some(&l) = mine.get(n as usize - 1) else {
                                        break;
                                    };
                                    if pipeline(l) {
                                        made.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    }
                                }
                                _ => {
                                    let l = library(
                                        t,
                                        n + if making == "libraries only" {
                                            1 << 32
                                        } else {
                                            0
                                        },
                                    );
                                    if l == 0 {
                                        continue;
                                    }
                                    if making == "libraries only" || pipeline(l) {
                                        made.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    }
                                    // SAFETY: the library made above.
                                    unsafe { send!(l as Id, c"release"; -> ()) };
                                }
                            }
                        }
                    });
                }
                // Let them get going.
                std::thread::sleep(std::time::Duration::from_millis(300));
            }
            for k in 0..rounds {
                let s = &sparse[(k as usize * 7) % sparse.len()];
                let ops = [op(20_000 + (k % 500) * 3, &h, (k * 911) % (pages - 3), 3)];
                let (_, done) = timed_map(&gpu, s, &ops, &mut value);
                sum += done;
                most = most.max(done);
                late += u32::from(done >= 50.0);
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        eprintln!(
            "{threads} threads making {making} ({} made in {:.1} s): {rounds} mappings of 3 pages take {:.2} ms each, at most {most:.2} ms, {late} of 50 ms or more",
            made.load(std::sync::atomic::Ordering::Relaxed),
            started.elapsed().as_secs_f64(),
            sum / rounds as f64
        );
        for l in ready.into_iter().flatten() {
            // SAFETY: libraries made above.
            unsafe { send!(l as Id, c"release"; -> ()) };
        }
    }
    for s in sparse {
        gpu.release_sparse(s);
    }
    gpu.release_heap(h);
}

/// What shaders pay for reading through a sparse buffer: the test kernel
/// copies `PROBE_READ_MB` (48) from a placement heap's own buffer, from a
/// sparse buffer whose pages show that heap in order, and from one whose
/// pages show it scattered, into a plain buffer; GPU time of each
/// (`GPUEndTime - GPUStartTime`), the best of five.
#[test]
#[ignore = "a probe: prints times"]
fn probe_read_speed_through_sparse_and_heap_buffers() {
    let Some(mut gpu) = Gpu::get() else { return };
    let mb = std::env::var("PROBE_READ_MB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(48);
    let h = gpu.heap(mb << 20);
    let pages = h.size / PAGE;
    // SAFETY: the heap's own memory, all of it.
    unsafe { std::ptr::write_bytes(h.cpu.cast::<u8>(), 0x3c, h.size as usize) };
    let ordered = gpu.sparse(h.size);
    let scattered = gpu.sparse(h.size);
    let mut value = gpu.event().1;
    timed_map(&gpu, &ordered, &[op(0, &h, 0, pages)], &mut value);
    let ops: Vec<TileOp> = (0..pages)
        .map(|p| op(p, &h, (p * 7919) % pages, 1))
        .collect();
    for chunk in ops.chunks(1024) {
        timed_map(&gpu, &scattered, chunk, &mut value);
    }
    let words = (h.size / 4) as usize;
    let (_, _, out) = gpu.plain(words);
    let time = |src: u64| -> f64 {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let c = gpu.cmdbuf();
            gpu.dispatch(
                c,
                Args {
                    dst: out,
                    src,
                    count: words as u32,
                    ..Args::default()
                },
            );
            gpu.commit(c);
            // SAFETY: a committed command buffer of ours, released below.
            unsafe {
                send!(c, c"waitUntilCompleted"; -> ());
                let took = send!(c, c"GPUEndTime"; -> f64) - send!(c, c"GPUStartTime"; -> f64);
                best = best.min(took * 1e3);
                send!(c, c"release"; -> ());
            }
        }
        best
    };
    let (heap, sparse, scatter) = (time(h.gpu), time(ordered.gpu), time(scattered.gpu));
    eprintln!(
        "a kernel copying {mb} MB into a plain buffer: from the heap's own buffer {heap:.2} ms, from a sparse buffer showing the heap in order {sparse:.2} ms ({:.2}x), from one showing it scattered {scatter:.2} ms ({:.2}x)",
        sparse / heap,
        scatter / heap
    );
    gpu.release_sparse(ordered);
    gpu.release_sparse(scattered);
    gpu.release_heap(h);
}

/// The game's one stall a run comes at the first mapping after a batch that
/// maps a heap of 710 MB for the first time (3 to 10 s in five runs),
/// while the title starts to fill that memory. Here: a heap never touched
/// (`PROBE_HEAP_MB`, 192) is mapped whole into a sparse buffer, then
/// `PROBE_TOUCHERS` (8) threads write its pages for the first time while
/// mappings of three pages are timed; the same again with the heap's pages
/// written before it is mapped.
#[test]
#[ignore = "a probe: prints times"]
fn probe_mapping_while_a_fresh_heap_is_first_written() {
    let Some(mut gpu) = Gpu::get() else { return };
    let env = |name: &str, default: u64| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let (mb, touchers) = (env("PROBE_HEAP_MB", 192), env("PROBE_TOUCHERS", 8));
    let mut value = gpu.event().1;
    for touched_first in [false, true] {
        let h = gpu.heap(mb << 20);
        let pages = h.size / PAGE;
        let s = gpu.sparse(h.size + 64 * PAGE);
        let small = gpu.heap(64 * PAGE);
        if touched_first {
            // SAFETY: the heap's own memory, all of it.
            unsafe { std::ptr::write_bytes(h.cpu.cast::<u8>(), 0x11, h.size as usize) };
        }
        let started = Instant::now();
        for first in (0..pages).step_by(1024) {
            let n = (pages - first).min(1024);
            timed_map(&gpu, &s, &[op(first, &h, first, n)], &mut value);
        }
        let whole = started.elapsed().as_secs_f64() * 1e3;
        let (mut base, size) = (h.cpu as usize, h.size as usize);
        // `PROBE_REMAP=1`: the writers write through a second mapping of the
        // heap's pages (`mach_vm_remap`, shared), as a title writes its
        // memory through its own addresses remapped onto the heap.
        if env("PROBE_REMAP", 0) == 1 {
            unsafe extern "C" {
                static mach_task_self_: u32;
                fn mach_vm_remap(
                    target: u32,
                    address: *mut u64,
                    size: u64,
                    mask: u64,
                    flags: i32,
                    src_task: u32,
                    src_address: u64,
                    copy: i32,
                    cur: *mut i32,
                    max: *mut i32,
                    inherit: u32,
                ) -> i32;
            }
            let mut at = 0u64;
            let (mut cur, mut max) = (0i32, 0i32);
            // SAFETY: a new shared mapping of the heap's own pages, anywhere.
            let kr = unsafe {
                mach_vm_remap(
                    mach_task_self_,
                    &raw mut at,
                    size as u64,
                    0,
                    1,
                    mach_task_self_,
                    base as u64,
                    0,
                    &raw mut cur,
                    &raw mut max,
                    1,
                )
            };
            assert_eq!(kr, 0, "mach_vm_remap");
            base = at as usize;
        }
        let stop = std::sync::atomic::AtomicBool::new(false);
        let (mut sum, mut most, mut n) = (0f64, 0f64, 0u32);
        std::thread::scope(|scope| {
            for t in 0..touchers as usize {
                let stop = &stop;
                scope.spawn(move || {
                    // Each thread its share of the heap, a byte in every
                    // 16 KiB page, as a title's first writes fault them in.
                    let share = size / touchers as usize;
                    let mut at = t * share;
                    while at < (t + 1) * share && !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        // SAFETY: inside the heap's CPU mapping.
                        unsafe { ((base + at) as *mut u8).write_volatile(0x22) };
                        at += 16_384;
                    }
                });
            }
            let until = Instant::now() + std::time::Duration::from_millis(1500);
            while Instant::now() < until {
                let ops = [op(
                    pages + (u64::from(n) % 20) * 3,
                    &small,
                    u64::from(n) % 60,
                    3,
                )];
                let (_, done) = timed_map(&gpu, &s, &ops, &mut value);
                sum += done;
                most = most.max(done);
                n += 1;
            }
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        eprintln!(
            "a heap of {mb} MB {}{}: mapped whole in {whole:.1} ms; then {n} mappings of 3 pages while {touchers} threads write it take {:.2} ms each, at most {most:.2} ms",
            if touched_first {
                "written before it was mapped"
            } else {
                "never touched"
            },
            if env("PROBE_REMAP", 0) == 1 {
                ", written through a second mapping"
            } else {
                ""
            },
            sum / f64::from(n.max(1))
        );
        gpu.release_sparse(s);
        gpu.release_heap(small);
        gpu.release_heap(h);
    }
}
