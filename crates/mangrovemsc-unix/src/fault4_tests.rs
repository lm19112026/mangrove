//! FAULT4: does a compute dispatch on a SECOND queue fault when it reads,
//! by GPU address, a placement sparse buffer (or the heap behind its pages)
//! that only the FIRST queue's residency set holds? That is the shape of
//! `MANGROVE_ASYNC_QUEUE=1` in `mangrove-d3d12` when lane 1's own sets lag
//! behind lane 0's (`residency::flush_lane`).
//!
//! Each case is one `#[ignore]`d test, run alone (a GPU fault makes the
//! queue ignore later work and restarts the GPU, which makes the display
//! flicker): only through `scratch/alloc/hold.sh`, with
//! `MANGROVE_FAULT4_REPRO=1`, one case per process:
//!
//! `cargo test -p mangrovemsc-unix --lib fault4 -- --ignored --exact fault4_tests::<case>`
//!
//! Every case reports instead of asserting: the command buffer's status,
//! its error and how many words came through, one `FAULT4-REPRO` line.

use std::ffi::{CStr, c_char, c_void};

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_getClass};
use crate::residency::ResidencyParams;
use crate::tiles::*;

const PAGE: u64 = 65_536;
const WORDS: usize = (PAGE / 4) as usize;
const PAGES: u64 = 4;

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
};
kernel void copy(constant Args& a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i >= a.count) return;
    a.dst[i] = a.src[i];
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
struct Args {
    dst: u64,
    src: u64,
    count: u32,
    pad: u32,
}

#[repr(C)]
struct Size {
    w: u64,
    h: u64,
    d: u64,
}

fn asked() -> bool {
    let on = std::env::var("MANGROVE_FAULT4_REPRO").is_ok_and(|v| v == "1");
    if !on {
        eprintln!("FAULT4-REPRO skipped: MANGROVE_FAULT4_REPRO=1 (and hold.sh) asks for it");
    }
    on
}

fn call(p: &mut TilesParams) -> Result<(), String> {
    let f = crate::__wine_unix_call_funcs[crate::TILES_CALL];
    // SAFETY: live objects and arrays.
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

/// Two queues of ours, each with a residency set of its own (as
/// `mangrove-d3d12`'s lanes), and the copy kernel.
struct Two {
    device: Id,
    queues: [Id; 2],
    sets: [u64; 2],
    pso: Id,
}

impl Two {
    fn get() -> Option<Two> {
        // SAFETY: Metal calls with their methods' signatures.
        unsafe {
            let device = MTLCreateSystemDefaultDevice();
            if device.is_null() {
                eprintln!("FAULT4-REPRO skipped: no Metal device");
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
            assert!(!library.is_null(), "the kernel compiles");
            let name = send!(
                objc_getClass(c"NSString".as_ptr()),
                c"stringWithUTF8String:",
                c"copy".as_ptr() => *const c_char;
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
            assert!(!pso.is_null());
            objc_autoreleasePoolPop(pool);
            let queues = [
                send!(device, c"newCommandQueue"; -> Id),
                send!(device, c"newCommandQueue"; -> Id),
            ];
            let mut two = Two {
                device,
                queues,
                sets: [0; 2],
                pso,
            };
            // Both sets made (empty) and added to their queues up front.
            two.resident(0, &[]);
            two.resident(1, &[]);
            Some(two)
        }
    }

    fn resident(&mut self, q: usize, add: &[u64]) {
        let mut p = ResidencyParams {
            device: self.device as u64,
            queue: self.queues[q] as u64,
            set: self.sets[q],
            add: add.as_ptr(),
            adds: add.len() as u64,
            remove: std::ptr::null(),
            removes: 0,
            error: [0; 256],
        };
        // SAFETY: live objects and arrays.
        unsafe { crate::residency::apply(&mut p) }.expect("residency");
        self.sets[q] = p.set;
    }

    /// A placement heap of `PAGES` pages: (heap, its buffer, CPU address).
    fn heap(&self) -> (u64, u64, *mut u32) {
        let mut p = params(HEAP_CREATE);
        p.device = self.device as u64;
        p.page = PAGE as u32;
        p.size = PAGES * PAGE;
        call(&mut p).expect("a placement heap");
        (p.heap, p.buffer, p.cpu as *mut u32)
    }

    /// A sparse buffer of `PAGES` pages: (buffer, GPU address).
    fn sparse(&self) -> (u64, u64) {
        let mut p = params(BUFFER_CREATE);
        p.device = self.device as u64;
        p.page = PAGE as u32;
        p.size = PAGES * PAGE;
        call(&mut p).expect("a sparse buffer");
        (p.buffer, p.gpu)
    }

    /// Maps the sparse buffer's pages onto the heap's, on queue 0's MTL4
    /// queue, and waits for it.
    fn map(&self, sparse: u64, heap: u64) {
        let ops = [TileOp {
            buffer_page: 0,
            heap,
            heap_page: 0,
            count: PAGES,
        }];
        let mut p = params(MAP);
        p.queue = self.queues[0] as u64;
        p.buffer = sparse;
        p.ops = ops.as_ptr();
        p.op_count = 1;
        call(&mut p).expect("a mapping");
        let mut w = params(WAIT);
        w.queue = self.queues[0] as u64;
        w.value = p.value;
        w.timeout_ms = 5_000;
        call(&mut w).expect("the mapping done");
    }

    /// A shared buffer of `words` resident on both queues.
    fn plain(&mut self, words: usize) -> (*mut u32, u64) {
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
            self.resident(0, &[b as u64]);
            self.resident(1, &[b as u64]);
            (
                send!(b, c"contents"; -> *mut c_void).cast(),
                send!(b, c"gpuAddress"; -> u64),
            )
        }
    }

    /// One dispatch of the copy kernel on queue `q`, waited for: the
    /// command buffer's status and error text.
    fn run(&self, q: usize, args: Args) -> (u64, String) {
        // SAFETY: Metal calls with their methods' signatures.
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let c = send!(self.queues[q], c"commandBufferWithUnretainedReferences"; -> Id);
            let e = send!(c, c"computeCommandEncoder"; -> Id);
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
            send!(c, c"commit"; -> ());
            send!(c, c"waitUntilCompleted"; -> ());
            let status = send!(c, c"status"; -> u64);
            let error = send!(c, c"error"; -> Id);
            let text = if error.is_null() {
                String::new()
            } else {
                let d = send!(error, c"description"; -> Id);
                let s = send!(d, c"UTF8String"; -> *const c_char);
                if s.is_null() {
                    String::new()
                } else {
                    CStr::from_ptr(s).to_string_lossy().into_owned()
                }
            };
            objc_autoreleasePoolPop(pool);
            (status, text)
        }
    }
}

/// Which allocations queue 1 (the lane) holds besides the destination.
#[derive(Clone, Copy, Debug)]
enum Lane {
    /// The sparse buffer and the heap: the control.
    Both,
    /// The sparse buffer, not the heap.
    SparseOnly,
    /// Neither: only queue 0's set holds them.
    Neither,
}

fn case(lane: Lane, on_queue: usize) {
    if !asked() {
        return;
    }
    let Some(mut two) = Two::get() else { return };
    let (heap, heap_buffer, heap_cpu) = two.heap();
    let (sparse, sparse_gpu) = two.sparse();
    // Queue 0 holds both, as lane 0's tiles set does.
    two.resident(0, &[heap, sparse]);
    match lane {
        Lane::Both => two.resident(1, &[heap, sparse]),
        Lane::SparseOnly => two.resident(1, &[sparse]),
        Lane::Neither => {}
    }
    two.map(sparse, heap);
    let n = (PAGES as usize) * WORDS;
    for w in 0..n {
        // SAFETY: inside the heap's CPU mapping.
        unsafe { heap_cpu.add(w).write_volatile(0x5a00_0000 | w as u32) };
    }
    let (dst_cpu, dst_gpu) = two.plain(n);
    let (status, error) = two.run(
        on_queue,
        Args {
            dst: dst_gpu,
            src: sparse_gpu,
            count: n as u32,
            pad: 0,
        },
    );
    let mut same = 0usize;
    for w in 0..n {
        // SAFETY: inside the destination's CPU mapping.
        if unsafe { dst_cpu.add(w).read_volatile() } == 0x5a00_0000 | w as u32 {
            same += 1;
        }
    }
    println!(
        "FAULT4-REPRO lane={lane:?} queue={on_queue} sparse_gpu={sparse_gpu:#x} status={status} \
         (4 completed, 5 error) words_through={same}/{n} error={error:?}"
    );
    eprintln!(
        "FAULT4-REPRO lane={lane:?} queue={on_queue} status={status} words_through={same}/{n} error={error:?}"
    );
    let _ = heap_buffer;
}

#[test]
#[ignore = "GPU: run alone through hold.sh with MANGROVE_FAULT4_REPRO=1"]
fn lane_holds_both() {
    case(Lane::Both, 1);
}

#[test]
#[ignore = "GPU: run alone through hold.sh with MANGROVE_FAULT4_REPRO=1"]
fn first_queue_holds_both() {
    case(Lane::Neither, 0);
}

#[test]
#[ignore = "GPU: run alone through hold.sh with MANGROVE_FAULT4_REPRO=1; may fault"]
fn lane_lacks_the_heap() {
    case(Lane::SparseOnly, 1);
}

#[test]
#[ignore = "GPU: run alone through hold.sh with MANGROVE_FAULT4_REPRO=1; may fault"]
fn lane_lacks_both() {
    case(Lane::Neither, 1);
}

/// What the source of [`plain_case`] is.
#[derive(Clone, Copy, Debug)]
enum Plain {
    /// A shared buffer in no residency set.
    SharedNotResident,
    /// A private buffer in no residency set.
    PrivateNotResident,
    /// A shared buffer released before the read (the control that faults).
    Freed,
}

/// A plain Metal buffer (no sparse mapping) read by GPU address on queue 0,
/// whose set holds only the destination: does a non-resident ordinary
/// allocation fault, as the world-entry faults do in render passes over
/// freshly made textures (ft-X3)?
fn plain_case(what: Plain) {
    if !asked() {
        return;
    }
    let Some(mut two) = Two::get() else { return };
    let n = (PAGES as usize) * WORDS;
    let options: u64 = match what {
        Plain::PrivateNotResident => 0x20,
        _ => 0,
    };
    // SAFETY: Metal calls with their methods' signatures.
    let (src, src_gpu) = unsafe {
        let b = send!(
            two.device,
            c"newBufferWithLength:options:",
            (n * 4) as u64 => u64,
            options => u64;
            -> Id
        );
        assert!(!b.is_null());
        if options == 0 {
            let cpu: *mut u32 = send!(b, c"contents"; -> *mut c_void).cast();
            for w in 0..n {
                cpu.add(w).write_volatile(0x5a00_0000 | w as u32);
            }
        }
        (b, send!(b, c"gpuAddress"; -> u64))
    };
    if let Plain::Freed = what {
        // SAFETY: ours, released once.
        unsafe { send!(src, c"release"; -> ()) };
    }
    let (dst_cpu, dst_gpu) = two.plain(n);
    let (status, error) = two.run(
        0,
        Args {
            dst: dst_gpu,
            src: src_gpu,
            count: n as u32,
            pad: 0,
        },
    );
    let mut same = 0usize;
    for w in 0..n {
        // SAFETY: inside the destination's CPU mapping.
        if unsafe { dst_cpu.add(w).read_volatile() } == 0x5a00_0000 | w as u32 {
            same += 1;
        }
    }
    println!(
        "FAULT4-REPRO plain={what:?} src_gpu={src_gpu:#x} status={status} (4 completed, 5 error) \
         words_through={same}/{n} error={error:?}"
    );
    eprintln!("FAULT4-REPRO plain={what:?} status={status} words_through={same}/{n} error={error:?}");
}

#[test]
#[ignore = "GPU: run alone through hold.sh with MANGROVE_FAULT4_REPRO=1; may fault"]
fn plain_shared_not_resident() {
    plain_case(Plain::SharedNotResident);
}

#[test]
#[ignore = "GPU: run alone through hold.sh with MANGROVE_FAULT4_REPRO=1; may fault"]
fn plain_private_not_resident() {
    plain_case(Plain::PrivateNotResident);
}

#[test]
#[ignore = "GPU: run alone through hold.sh with MANGROVE_FAULT4_REPRO=1; faults"]
fn plain_freed() {
    plain_case(Plain::Freed);
}
