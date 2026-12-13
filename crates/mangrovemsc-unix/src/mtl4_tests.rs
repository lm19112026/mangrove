//! Native tests of the Metal 4 encoding call (unix call 12): a queue's
//! `MTL4CommandQueue` and event are made once per queue, a run's command
//! buffer takes the queue's residency set, and one `MTL4ComputeCommandEncoder`
//! takes the title's own commands (a dispatch through an argument table, a
//! memory barrier, a buffer copy, a fill, the fences) in the order they are
//! given; the run commits, signals the queue's event, and its work is there
//! when the event is reached.
//!
//! Run natively and as the Wine process runs (x86_64 under Rosetta):
//! `cargo test -p mangrovemsc-unix` and
//! `cargo test -p mangrovemsc-unix --target x86_64-apple-darwin`.
//! Without a Metal device, an `MTL4CommandQueue` or an argument table they
//! are skipped, unless `MANGROVE_TEST_NO_SKIP=1`.

// The chains' `.base.next` links are read by the native walk of the chain
// (through the raw `p.cmds` pointer), which the lint cannot see: an
// intermediate link looks written and never read.
#![allow(unused_assignments)]

use std::ffi::{CStr, c_char, c_void};
use std::time::{Duration, Instant};

use crate::mtl4::*;
use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_getClass};
use crate::residency::ResidencyParams;

const KERNEL: &CStr = cr#"
#include <metal_stdlib>
using namespace metal;
kernel void work(device uint* dst [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    dst[i] = i * 3u + 1u;
}
"#;

/// A kernel that reaches its real buffer through the argument buffer the
/// converter's bindings use: `buffer(2)` holds the entry, the entry the
/// destination's GPU address.
const THREE_SLOT: &CStr = cr#"
#include <metal_stdlib>
using namespace metal;
struct TL { device uint* src; device uint* dst; };
kernel void work(device TL &a [[buffer(2)]], device uint* dh [[buffer(0)]], device uint* sh [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    a.dst[i] = a.src[i] + 1u;
}
"#;

const INDIRECT: &CStr = cr#"
#include <metal_stdlib>
using namespace metal;
kernel void work(device size_t* args [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) {
        device uint* dst = (device uint*)args[0];
        dst[0] = 77u;
    }
}
"#;

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

fn no_skip() -> bool {
    std::env::var("MANGROVE_TEST_NO_SKIP").is_ok_and(|v| v == "1")
}

fn skip(why: &str) {
    assert!(!no_skip(), "MANGROVE_TEST_NO_SKIP=1 but {why}");
    eprintln!("{why}: skipped");
}

fn call(p: &mut Mtl4Params) -> Result<(), String> {
    let f = crate::__wine_unix_call_funcs[crate::MTL4_CALL];
    // SAFETY: the tests pass live objects and chains.
    if unsafe { f((&raw mut *p).cast()) } == 0 {
        return Ok(());
    }
    let end = p.error.iter().position(|&b| b == 0).unwrap_or(256);
    Err(String::from_utf8_lossy(&p.error[..end]).into_owned())
}

fn params(op: u32) -> Mtl4Params {
    Mtl4Params {
        op,
        device: 0,
        queue: 0,
        mtl4: 0,
        event: 0,
        allocator: 0,
        residency: 0,
        residency_b: 0,
        cmdbuf: 0,
        encoder: 0,
        cmds: std::ptr::null(),
        space: 0,
        encoded: 0,
        skipped: 0,
        value: 0,
        release: 0,
        timeout_ms: 0,
        error: [0; 256],
    }
}

/// A device, one queue of ours, the test kernel's pipeline, and the residency
/// set the queue's command buffers take.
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
            // An MTL4 queue, or skip.
            let mut p = params(QUEUE);
            p.device = device as u64;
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

    /// A plain shared buffer of `words`, its CPU address and GPU address.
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

    /// An `MTLFence` of the device, as our D3D12's encoder fences are.
    fn fence(&self) -> Id {
        // SAFETY: the device's method with its signature.
        unsafe { send!(self.device, c"newFence"; -> Id) }
    }

    /// Waits (up to 20 s) for the queue's event to reach `value`.
    fn reached(&self, event: u64, value: u64) {
        let deadline = Instant::now() + Duration::from_secs(20);
        // SAFETY: the event is live; `signaledValue` reads it.
        while unsafe { send!(event as Id, c"signaledValue"; -> u64) } < value
            && Instant::now() < deadline
        {
            std::thread::sleep(Duration::from_millis(2));
        }
        assert!(
            // SAFETY: as above; the assertion reads it once more.
            unsafe { send!(event as Id, c"signaledValue"; -> u64) } >= value,
            "the event reached {value}"
        );
    }
}

#[test]
fn the_queues_metal4_queue_and_event_are_made_once() {
    let Some(gpu) = Gpu::get() else { return };
    let mut p = params(QUEUE);
    p.device = gpu.device as u64;
    p.queue = gpu.queue as u64;
    call(&mut p).expect("the queue's Metal 4 queue");
    let (mtl4, event) = (p.mtl4, p.event);
    assert!(mtl4 != 0 && event != 0);

    // The same queue again: the same objects, made once.
    let mut p = params(QUEUE);
    p.device = gpu.device as u64;
    p.queue = gpu.queue as u64;
    call(&mut p).expect("the queue's Metal 4 queue again");
    assert_eq!(p.mtl4, mtl4, "the same queue keeps its Metal 4 queue");
    assert_eq!(p.event, event, "the same queue keeps its event");

    // A second queue of ours: its own pair.
    let other = {
        // SAFETY: the device's method with its signature.
        unsafe { send!(gpu.device, c"newCommandQueue"; -> Id) }
    };
    let mut p = params(QUEUE);
    p.device = gpu.device as u64;
    p.queue = other as u64;
    call(&mut p).expect("the second queue's Metal 4 queue");
    assert!(p.mtl4 != mtl4, "another queue has another Metal 4 queue");
    assert!(p.event != event, "another queue has another event");

    // A command allocator is made per run, and reset for the next one.
    let mut p = params(ALLOC);
    p.device = gpu.device as u64;
    call(&mut p).expect("a command allocator");
    assert!(p.allocator != 0);
    let allocator = p.allocator;
    let mut p = params(ALLOC_RESET);
    p.allocator = allocator;
    call(&mut p).expect("the allocator resets");
    let mut p = params(RELEASE);
    p.release = allocator;
    call(&mut p).expect("the allocator is released");
}

#[test]
fn a_run_fills_copies_and_dispatches_on_one_encoder() {
    let Some(mut gpu) = Gpu::get() else { return };
    let (dst, dst_cpu, _) = gpu.plain(64);
    let (out, out_cpu, _) = gpu.plain(80);

    let mut p = params(QUEUE);
    p.device = gpu.device as u64;
    p.queue = gpu.queue as u64;
    call(&mut p).expect("the queue's Metal 4 queue");
    let (mtl4, event) = (p.mtl4, p.event);

    let mut p = params(ALLOC);
    p.device = gpu.device as u64;
    call(&mut p).expect("a command allocator");
    let allocator = p.allocator;

    let mut p = params(BEGIN);
    p.device = gpu.device as u64;
    p.mtl4 = mtl4;
    p.allocator = allocator;
    p.residency = gpu.set;
    call(&mut p).expect("a command buffer and its compute encoder");
    assert!(p.cmdbuf != 0 && p.encoder != 0);
    let (cmdbuf, encoder) = (p.cmdbuf, p.encoder);

    // The run's commands, the way the D3D12 side keeps them: the compute
    // encoder's chain (the dispatch's binding and the dispatch itself, a
    // memory barrier, the fence that ends the encoder's work) and the blit
    // encoder's chain (a buffer copy of what the dispatch wrote, a fill
    // beside it), each encoded into the one Metal 4 encoder in order.
    let fence = gpu.fence();
    assert!(!fence.is_null());
    let threadgroup = Size {
        width: 16,
        height: 1,
        depth: 1,
    };
    let mut set_pso = CmdSetPso {
        base: CmdBase::new(compute::SET_PSO),
        pso: gpu.pso as u64,
        threadgroup_size: threadgroup,
    };
    let mut set_buffer = CmdSetBuffer {
        base: CmdBase::new(compute::SET_BUFFER),
        buffer: dst as u64,
        offset: 0,
        index: 0,
    };
    // The dispatch's size is threadgroups (winemetal's convention): four
    // threadgroups of sixteen threads fill the sixty-four-word buffer.
    let mut dispatch = CmdDispatch {
        base: CmdBase::new(compute::DISPATCH),
        size: Size {
            width: 4,
            height: 1,
            depth: 1,
        },
    };
    let mut barrier = CmdMemoryBarrier {
        base: CmdBase::new(compute::MEMORY_BARRIER),
        scope: 1 | 2,
    };
    let update = CmdFence {
        base: CmdBase::new(compute::UPDATE_FENCE),
        fence: fence as u64,
    };
    let mut copy = CmdCopyBuffer {
        base: CmdBase::new(blit::COPY_BUFFER_TO_BUFFER),
        src: dst as u64,
        src_offset: 0,
        dst: out as u64,
        dst_offset: 0,
        length: 256,
    };
    let fill = CmdFillBuffer {
        base: CmdBase::new(blit::FILL_BUFFER),
        buffer: out as u64,
        offset: 256,
        length: 64,
        value: 0xAB,
    };
    // The commands live until the encode calls return; each points at the
    // next of its chain. The encoder walks the links through the pointers
    // the encode calls take; this function never reads them back, so the
    // assignments' reads are not this function's to see.
    #[allow(unused_assignments)]
    {
        set_pso.base.next = std::ptr::from_ref(&set_buffer).cast::<CmdBase>();
        set_buffer.base.next = std::ptr::from_ref(&dispatch).cast::<CmdBase>();
        dispatch.base.next = std::ptr::from_ref(&barrier).cast::<CmdBase>();
        barrier.base.next = std::ptr::from_ref(&update).cast::<CmdBase>();
        copy.base.next = std::ptr::from_ref(&fill).cast::<CmdBase>();
    }

    let mut p = params(ENCODE);
    p.encoder = encoder;
    p.space = 0;
    p.cmds = std::ptr::from_ref::<CmdSetPso>(&set_pso).cast();
    call(&mut p).expect("the compute commands encode");
    assert_eq!(p.encoded, 5, "all five compute commands encode");

    let mut p = params(ENCODE);
    p.encoder = encoder;
    p.space = 1;
    p.cmds = std::ptr::from_ref::<CmdCopyBuffer>(&copy).cast();
    call(&mut p).expect("the blit commands encode");
    assert_eq!(p.encoded, 2, "both blit commands encode");

    let mut p = params(END);
    p.encoder = encoder;
    p.cmdbuf = cmdbuf;
    call(&mut p).expect("the run ends");

    let mut p = params(COMMIT);
    p.mtl4 = mtl4;
    p.cmdbuf = cmdbuf;
    call(&mut p).expect("the run commits");

    let mut p = params(SIGNAL);
    p.mtl4 = mtl4;
    p.event = event;
    p.value = 1;
    call(&mut p).expect("the run's event is signalled");
    gpu.reached(event, 1);

    // SAFETY: the command buffer's work is done (its event was reached).
    unsafe {
        assert_eq!(
            dst_cpu.read_volatile(),
            1,
            "the dispatch wrote the first word"
        );
        assert_eq!(
            dst_cpu.add(63).read_volatile(),
            63 * 3 + 1,
            "the dispatch wrote the last word"
        );
        assert_eq!(
            out_cpu.read_volatile(),
            1,
            "the copy took the dispatch's first word"
        );
        assert_eq!(
            out_cpu.add(63).read_volatile(),
            63 * 3 + 1,
            "the copy took the dispatch's last word"
        );
        assert_eq!(
            out_cpu.add(64).read_volatile(),
            0xABAB_ABAB,
            "the fill wrote beside the copy"
        );
        send!(cmdbuf as Id, c"release"; -> ());
        send!(allocator as Id, c"release"; -> ());
        send!(fence, c"release"; -> ());
    }
}

#[test]
fn the_argument_table_binds_a_repeated_dispatch_once() {
    let Some(mut gpu) = Gpu::get() else { return };
    let (dst, dst_cpu, _) = gpu.plain(16);

    let mut p = params(QUEUE);
    p.device = gpu.device as u64;
    p.queue = gpu.queue as u64;
    call(&mut p).expect("the queue's Metal 4 queue");
    let (mtl4, event) = (p.mtl4, p.event);

    let mut p = params(ALLOC);
    p.device = gpu.device as u64;
    call(&mut p).expect("a command allocator");
    let allocator = p.allocator;

    let mut p = params(BEGIN);
    p.device = gpu.device as u64;
    p.mtl4 = mtl4;
    p.allocator = allocator;
    p.residency = gpu.set;
    call(&mut p).expect("a command buffer and its compute encoder");
    let (cmdbuf, encoder) = (p.cmdbuf, p.encoder);

    // Two dispatches of the same binding: the second's `wmtcmd_compute_
    // setbuffer` repeats the first's address and is skipped, the dispatches
    // both go through the one argument table.
    let threadgroup = Size {
        width: 4,
        height: 1,
        depth: 1,
    };
    let mut set_pso = CmdSetPso {
        base: CmdBase::new(compute::SET_PSO),
        pso: gpu.pso as u64,
        threadgroup_size: threadgroup,
    };
    let mut set_buffer = CmdSetBuffer {
        base: CmdBase::new(compute::SET_BUFFER),
        buffer: dst as u64,
        offset: 0,
        index: 0,
    };
    // Four threadgroups of four threads: the sixteen words of the buffer.
    let mut dispatch = CmdDispatch {
        base: CmdBase::new(compute::DISPATCH),
        size: Size {
            width: 4,
            height: 1,
            depth: 1,
        },
    };
    let mut repeat = CmdSetBuffer {
        base: CmdBase::new(compute::SET_BUFFER),
        buffer: dst as u64,
        offset: 0,
        index: 0,
    };
    let again = CmdDispatch {
        base: CmdBase::new(compute::DISPATCH),
        size: Size {
            width: 4,
            height: 1,
            depth: 1,
        },
    };
    // The commands live until the encode call returns; each points at the
    // next of its chain. The encoder walks the links through the pointer
    // the encode call takes; this function never reads them back, so the
    // assignments' reads are not this function's to see.
    #[allow(unused_assignments)]
    {
        set_pso.base.next = std::ptr::from_ref(&set_buffer).cast::<CmdBase>();
        set_buffer.base.next = std::ptr::from_ref(&dispatch).cast::<CmdBase>();
        dispatch.base.next = std::ptr::from_ref(&repeat).cast::<CmdBase>();
        repeat.base.next = std::ptr::from_ref(&again).cast::<CmdBase>();
    }
    let mut p = params(ENCODE);
    p.encoder = encoder;
    p.cmds = std::ptr::from_ref::<CmdSetPso>(&set_pso).cast();
    call(&mut p).expect("the two dispatches encode");
    assert_eq!(p.encoded, 5, "all five commands encode");

    let mut p = params(END);
    p.encoder = encoder;
    p.cmdbuf = cmdbuf;
    call(&mut p).expect("the run ends");
    let mut p = params(COMMIT);
    p.mtl4 = mtl4;
    p.cmdbuf = cmdbuf;
    call(&mut p).expect("the run commits");
    let mut p = params(SIGNAL);
    p.mtl4 = mtl4;
    p.event = event;
    p.value = 1;
    call(&mut p).expect("the run's event is signalled");
    gpu.reached(event, 1);

    // SAFETY: the command buffer's work is done.
    unsafe {
        assert_eq!(
            dst_cpu.read_volatile(),
            1,
            "both dispatches wrote through the one binding"
        );
        assert_eq!(
            dst_cpu.add(15).read_volatile(),
            15 * 3 + 1,
            "the last word of the grid"
        );
        send!(cmdbuf as Id, c"release"; -> ());
        send!(allocator as Id, c"release"; -> ());
    }
}

/// D6: the batch binds its argument buffer at an offset within the arena's
/// chunk, by the chunk's GPU address plus that offset, and its kernels
/// reach their buffers through it (the converter's bindings). The one
/// Metal 4 encoder's argument table must serve that whether the chunk
/// joined the queue's residency set (as tracked buffers do) or not (as the
/// arena's chunks do not).
#[test]
fn an_argument_buffer_reaches_its_buffers_at_an_offset() {
    let Some(mut gpu) = Gpu::get() else { return };

    // The kernel reaches its destination through the argument buffer.
    // SAFETY: Metal calls with their methods' signatures.
    let pso = unsafe {
        let pool = objc_autoreleasePoolPush();
        let source = send!(
            objc_getClass(c"NSString".as_ptr()),
            c"stringWithUTF8String:",
            INDIRECT.as_ptr() => *const c_char;
            -> Id
        );
        let mut error: Id = std::ptr::null_mut();
        let library = send!(
            gpu.device,
            c"newLibraryWithSource:options:error:",
            source => Id,
            std::ptr::null_mut::<c_void>() => Id,
            &raw mut error => *mut Id;
            -> Id
        );
        assert!(
            !library.is_null(),
            "the indirect kernel compiles: {}",
            if error.is_null() {
                "no error given".to_string()
            } else {
                // SAFETY: the error is a live NSString.
                let s = send!(error, c"UTF8String"; -> *const c_char);
                if s.is_null() {
                    "an unreadable error".to_string()
                } else {
                    // SAFETY: `s` points into the live error string.
                    CStr::from_ptr(s).to_string_lossy().into_owned()
                }
            }
        );
        let name = send!(
            objc_getClass(c"NSString".as_ptr()),
            c"stringWithUTF8String:",
            c"work".as_ptr() => *const c_char;
            -> Id
        );
        let function = send!(library, c"newFunctionWithName:", name => Id; -> Id);
        let pso = send!(
            gpu.device,
            c"newComputePipelineStateWithFunction:error:",
            function => Id,
            &raw mut error => *mut Id;
            -> Id
        );
        objc_autoreleasePoolPop(pool);
        pso
    };

    // One run: the chunk holds the destination's GPU address at `offset`
    // within it, the argument table binds the chunk's GPU address plus
    // that offset, and the kernel writes 77 through the entry. Whether the
    // chunk joined the residency set is the only difference between the
    // two rounds.
    let round = |gpu: &mut Gpu, in_set: bool, value: u64| -> u32 {
        let (dst, dst_cpu, dst_gpu) = gpu.plain(16);
        let (arena, arena_cpu) = if in_set {
            let (a, a_cpu, _) = gpu.plain(64);
            (a, a_cpu)
        } else {
            // SAFETY: a buffer made outside the set, as the arena's chunks
            // are; a whole page of shared memory.
            unsafe {
                let a = send!(
                    gpu.device,
                    c"newBufferWithLength:options:",
                    256u64 => u64,
                    0x100u64 => u64;
                    -> Id
                );
                assert!(!a.is_null());
                (a, send!(a, c"contents"; -> *mut c_void).cast())
            }
        };
        // The entry sits at an offset within the chunk, as the arena
        // places it: 32 bytes in.
        let offset = 32u64;
        // SAFETY: the entry lives inside the chunk; it holds the
        // destination's GPU address.
        unsafe {
            (arena_cpu.add((offset / 4) as usize) as *mut u64).write_volatile(dst_gpu);
        }

        let mut p = params(QUEUE);
        p.device = gpu.device as u64;
        p.queue = gpu.queue as u64;
        call(&mut p).expect("the queue's Metal 4 queue");
        let (mtl4, event) = (p.mtl4, p.event);

        let mut p = params(ALLOC);
        p.device = gpu.device as u64;
        call(&mut p).expect("a command allocator");
        let allocator = p.allocator;

        let mut p = params(BEGIN);
        p.device = gpu.device as u64;
        p.mtl4 = mtl4;
        p.allocator = allocator;
        p.residency = gpu.set;
        call(&mut p).expect("a command buffer and its compute encoder");
        let (cmdbuf, encoder) = (p.cmdbuf, p.encoder);

        let threadgroup = Size {
            width: 1,
            height: 1,
            depth: 1,
        };
        let mut set_pso = CmdSetPso {
            base: CmdBase::new(compute::SET_PSO),
            pso: pso as u64,
            threadgroup_size: threadgroup,
        };
        let mut set_buffer = CmdSetBuffer {
            base: CmdBase::new(compute::SET_BUFFER),
            buffer: arena as u64,
            offset,
            index: 2,
        };
        let dispatch = CmdDispatch {
            base: CmdBase::new(compute::DISPATCH),
            size: Size {
                width: 1,
                height: 1,
                depth: 1,
            },
        };
        // SAFETY: the commands live until the encode call returns; each
        // points at the next of its chain.
        set_pso.base.next = std::ptr::from_ref(&set_buffer).cast::<CmdBase>();
        set_buffer.base.next = std::ptr::from_ref(&dispatch).cast::<CmdBase>();

        let mut p = params(ENCODE);
        p.encoder = encoder;
        p.space = 0;
        p.cmds = std::ptr::from_ref::<CmdSetPso>(&set_pso).cast();
        call(&mut p).expect("the compute commands encode");

        let mut p = params(END);
        p.encoder = encoder;
        p.cmdbuf = cmdbuf;
        call(&mut p).expect("the run ends");

        let mut p = params(COMMIT);
        p.mtl4 = mtl4;
        p.cmdbuf = cmdbuf;
        call(&mut p).expect("the run commits");

        let mut p = params(SIGNAL);
        p.mtl4 = mtl4;
        p.event = event;
        p.value = value;
        call(&mut p).expect("the run's event is signalled");
        gpu.reached(event, value);

        // SAFETY: the command buffer's work is done (its event was
        // reached); the buffer is read once.
        let got = unsafe { dst_cpu.read_volatile() };
        // SAFETY: the run's objects and the buffers are released after.
        unsafe {
            send!(cmdbuf as Id, c"release"; -> ());
            send!(allocator as Id, c"release"; -> ());
            send!(arena as Id, c"release"; -> ());
            send!(dst as Id, c"release"; -> ());
        }
        got
    };

    let resident = round(&mut gpu, true, 1);
    assert_eq!(
        resident, 77,
        "an argument buffer in the residency set reaches its buffers"
    );
    let unresident = round(&mut gpu, false, 2);
    assert_eq!(
        unresident, 77,
        "an argument buffer outside the set (the arena's chunks) reaches its buffers too"
    );

    // A target Metal made, in no residency set at all: whether the
    // command buffer's declared set gates the write is the question (the
    // rounds above read a non-set argument buffer fine, so reads are not
    // gated; a placed resource is in the tiles' set, which the run takes
    // next to the queue's).
    // SAFETY: a buffer made outside the set, its memory shared.
    let (target, target_cpu) = unsafe {
        let b = send!(
            gpu.device,
            c"newBufferWithLength:options:",
            64u64 => u64,
            0x100u64 => u64;
            -> Id
        );
        assert!(!b.is_null());
        (b, send!(b, c"contents"; -> *mut c_void).cast::<u32>())
    };
    // SAFETY: the entry inside the (resident) arena chunk.
    let (arena, arena_cpu, offset) = {
        let (arena, arena_cpu, _) = gpu.plain(64);
        let offset = 32u64;
        // SAFETY: the entry lives inside the chunk; it holds the
        // target's GPU address.
        unsafe {
            (arena_cpu.add((offset / 4) as usize) as *mut u64)
                .write_volatile(send!(target, c"gpuAddress"; -> u64));
        }
        (arena, arena_cpu, offset)
    };
    let mut p = params(QUEUE);
    p.device = gpu.device as u64;
    p.queue = gpu.queue as u64;
    call(&mut p).expect("the queue's Metal 4 queue");
    let (mtl4, event) = (p.mtl4, p.event);
    let mut p = params(ALLOC);
    p.device = gpu.device as u64;
    call(&mut p).expect("a command allocator");
    let allocator = p.allocator;
    let mut p = params(BEGIN);
    p.device = gpu.device as u64;
    p.mtl4 = mtl4;
    p.allocator = allocator;
    p.residency = gpu.set;
    call(&mut p).expect("a command buffer and its compute encoder");
    let (cmdbuf, encoder) = (p.cmdbuf, p.encoder);
    let mut set_pso = CmdSetPso {
        base: CmdBase::new(compute::SET_PSO),
        pso: pso as u64,
        threadgroup_size: Size {
            width: 1,
            height: 1,
            depth: 1,
        },
    };
    let mut set_buffer = CmdSetBuffer {
        base: CmdBase::new(compute::SET_BUFFER),
        buffer: arena as u64,
        offset,
        index: 2,
    };
    let dispatch = CmdDispatch {
        base: CmdBase::new(compute::DISPATCH),
        size: Size {
            width: 1,
            height: 1,
            depth: 1,
        },
    };
    // SAFETY: the commands live until the encode call returns.
    set_pso.base.next = std::ptr::from_ref(&set_buffer).cast::<CmdBase>();
    set_buffer.base.next = std::ptr::from_ref(&dispatch).cast::<CmdBase>();
    let mut p = params(ENCODE);
    p.encoder = encoder;
    p.space = 0;
    p.cmds = std::ptr::from_ref::<CmdSetPso>(&set_pso).cast();
    call(&mut p).expect("the compute commands encode");
    let mut p = params(END);
    p.encoder = encoder;
    p.cmdbuf = cmdbuf;
    call(&mut p).expect("the run ends");
    let mut p = params(COMMIT);
    p.mtl4 = mtl4;
    p.cmdbuf = cmdbuf;
    call(&mut p).expect("the run commits");
    let mut p = params(SIGNAL);
    p.mtl4 = mtl4;
    p.event = event;
    p.value = 3;
    call(&mut p).expect("the run's event is signalled");
    gpu.reached(event, 3);
    let _ = arena_cpu;
    // SAFETY: the memory is live and the GPU's work is done.
    let wrote = unsafe { target_cpu.read_volatile() };
    eprintln!("target in no set: wrote={wrote}");
    assert_eq!(
        wrote, 77,
        "a write to a target in no residency set lands (the sets do not gate writes; the remap of a buffer over owned memory does)"
    );
    // SAFETY: the run's objects and the buffers are released after.
    unsafe {
        send!(cmdbuf as Id, c"release"; -> ());
        send!(allocator as Id, c"release"; -> ());
        send!(arena as Id, c"release"; -> ());
        send!(target as Id, c"release"; -> ());
    }
}

/// The converter's kernel shape: the top-level argument buffer at
/// `buffer(2)` and two descriptor-heap pointers at `buffer(0)` and
/// `buffer(1)` that this pipeline never binds (they stay nil). The run
/// binds only slot 2, as the title's chain does; the kernel reads src and
/// dst from the top-level buffer's offsets 0 and 8 and writes
/// `dst[i] = src[i] + 1`, as the converted ADD kernel does. Whether the
/// nil slots matter is the question.
#[test]
fn a_dispatch_with_unbound_descriptor_heap_slots_lands() {
    let Some(mut gpu) = Gpu::get() else { return };
    let (src, src_cpu, src_gpu) = gpu.plain(16);
    let (dst, dst_cpu, dst_gpu) = gpu.plain(16);
    let (args, args_cpu, _) = gpu.plain(16);
    // SAFETY: the entries live inside the argument buffer; the CPU views
    // are live.
    unsafe {
        for k in 0..4u32 {
            src_cpu.add(k as usize).write_volatile(100 + k);
        }
        (args_cpu as *mut u64).write_volatile(src_gpu);
        (args_cpu.add(2) as *mut u64).write_volatile(dst_gpu);
    }

    // SAFETY: Metal calls with their methods' signatures.
    let pso = unsafe {
        let pool = objc_autoreleasePoolPush();
        let source = send!(
            objc_getClass(c"NSString".as_ptr()),
            c"stringWithUTF8String:",
            THREE_SLOT.as_ptr() => *const c_char;
            -> Id
        );
        let mut error: Id = std::ptr::null_mut();
        let library = send!(
            gpu.device,
            c"newLibraryWithSource:options:error:",
            source => Id,
            std::ptr::null_mut::<c_void>() => Id,
            &raw mut error => *mut Id;
            -> Id
        );
        assert!(!library.is_null(), "the three-slot kernel compiles");
        let name = send!(
            objc_getClass(c"NSString".as_ptr()),
            c"stringWithUTF8String:",
            c"work".as_ptr() => *const c_char;
            -> Id
        );
        let function = send!(library, c"newFunctionWithName:", name => Id; -> Id);
        let pso = send!(
            gpu.device,
            c"newComputePipelineStateWithFunction:error:",
            function => Id,
            &raw mut error => *mut Id;
            -> Id
        );
        objc_autoreleasePoolPop(pool);
        pso
    };

    let mut p = params(QUEUE);
    p.device = gpu.device as u64;
    p.queue = gpu.queue as u64;
    call(&mut p).expect("the queue's Metal 4 queue");
    let (mtl4, event) = (p.mtl4, p.event);
    let mut p = params(ALLOC);
    p.device = gpu.device as u64;
    call(&mut p).expect("a command allocator");
    let allocator = p.allocator;
    let mut p = params(BEGIN);
    p.device = gpu.device as u64;
    p.mtl4 = mtl4;
    p.allocator = allocator;
    p.residency = gpu.set;
    call(&mut p).expect("a command buffer and its compute encoder");
    let (cmdbuf, encoder) = (p.cmdbuf, p.encoder);

    // The wine chain's fences: a wait on the chain fence at the head and an
    // update of the same fence at the tail. A fresh MTLFence, as the device's
    // chain fence is before any batch updates it.
    let fence = gpu.fence();
    let mut wait_fence = CmdFence {
        base: CmdBase::new(compute::WAIT_FOR_FENCE),
        fence: fence as u64,
    };
    let mut set_pso = CmdSetPso {
        base: CmdBase::new(compute::SET_PSO),
        pso: pso as u64,
        threadgroup_size: Size {
            width: 4,
            height: 1,
            depth: 1,
        },
    };
    let mut set_buffer = CmdSetBuffer {
        base: CmdBase::new(compute::SET_BUFFER),
        buffer: args as u64,
        offset: 0,
        index: 2,
    };
    let mut dispatch = CmdDispatch {
        base: CmdBase::new(compute::DISPATCH),
        size: Size {
            width: 1,
            height: 1,
            depth: 1,
        },
    };
    let update_fence = CmdFence {
        base: CmdBase::new(compute::UPDATE_FENCE),
        fence: fence as u64,
    };
    // SAFETY: the commands live until the encode call returns.
    wait_fence.base.next = std::ptr::from_ref(&set_pso).cast::<CmdBase>();
    set_pso.base.next = std::ptr::from_ref(&set_buffer).cast::<CmdBase>();
    set_buffer.base.next = std::ptr::from_ref(&dispatch).cast::<CmdBase>();
    dispatch.base.next = std::ptr::from_ref(&update_fence).cast::<CmdBase>();
    let mut p = params(ENCODE);
    p.encoder = encoder;
    p.space = 0;
    p.cmds = std::ptr::from_ref(&wait_fence).cast();
    call(&mut p).expect("the compute commands encode");
    let mut p = params(END);
    p.encoder = encoder;
    p.cmdbuf = cmdbuf;
    call(&mut p).expect("the run ends");
    let mut p = params(COMMIT);
    p.mtl4 = mtl4;
    p.cmdbuf = cmdbuf;
    call(&mut p).expect("the run commits");
    let mut p = params(SIGNAL);
    p.mtl4 = mtl4;
    p.event = event;
    p.value = 1;
    call(&mut p).expect("the run's event is signalled");
    gpu.reached(event, 1);

    // SAFETY: the command buffer's work is done; the buffers are read.
    let got: Vec<u32> = unsafe {
        (0..4)
            .map(|k| dst_cpu.add(k as usize).read_volatile())
            .collect()
    };
    eprintln!("three-slot got={got:?} (want 101..104)");
    assert_eq!(
        got,
        (101..105).collect::<Vec<u32>>(),
        "the nil heap slots do not block the write"
    );
    // SAFETY: the run's objects are released after.
    unsafe {
        send!(cmdbuf as Id, c"release"; -> ());
        send!(allocator as Id, c"release"; -> ());
        send!(args as Id, c"release"; -> ());
        send!(src as Id, c"release"; -> ());
        send!(dst as Id, c"release"; -> ());
    }
}

/// The wine route's whole shape as one native run: the converter's pipeline
/// (the dumped metallib of the title's ADD kernel, its `main`) over a buffer
/// of no-copy shared memory whose src and dst the CPU wrote at the title's
/// offsets (0x1_0000 and 0x3_0100 of a 256 KiB buffer), the addresses in an
/// argument buffer at slot 2, every buffer in the set the command buffer
/// takes. It lands — and the same run with the argument buffer outside the
/// set reads none of it: a Metal 4 encoder reads what it touches only
/// through its residency set (D6; a kernel's writes land either way, as
/// [`an_argument_buffer_reaches_its_buffers_at_an_offset`] showed).
///
/// `MTL4_DUMP_METALLIB` names the metallib (default `/tmp/mtl4-add.metallib`);
/// without one the test skips.
#[test]
fn a_converted_kernel_over_cpu_written_memory_lands() {
    let path =
        std::env::var("MTL4_DUMP_METALLIB").unwrap_or_else(|_| "/tmp/mtl4-add.metallib".into());
    if !std::path::Path::new(&path).exists() {
        skip(&format!("no dumped metallib at {path}"));
    }
    let Some(mut gpu) = Gpu::get() else { return };
    // The converter's pipeline over the dumped metallib.
    // SAFETY: the device, the file and the pool are live.
    let pso = unsafe {
        let pool = objc_autoreleasePoolPush();
        let path_str = send!(
            objc_getClass(c"NSString".as_ptr()),
            c"stringWithUTF8String:",
            path.as_ptr().cast::<c_char>() => *const c_char;
            -> Id
        );
        let mut error: Id = std::ptr::null_mut();
        let library = send!(
            gpu.device,
            c"newLibraryWithFile:error:",
            path_str => Id,
            &raw mut error => *mut Id;
            -> Id
        );
        assert!(!library.is_null(), "the dumped metallib loads");
        let name = send!(
            objc_getClass(c"NSString".as_ptr()),
            c"stringWithUTF8String:",
            c"main".as_ptr() => *const c_char;
            -> Id
        );
        let function = send!(library, c"newFunctionWithName:", name => Id; -> Id);
        assert!(!function.is_null(), "the metallib has a main");
        let pso = send!(
            gpu.device,
            c"newComputePipelineStateWithFunction:error:",
            function => Id,
            &raw mut error => *mut Id;
            -> Id
        );
        objc_autoreleasePoolPop(pool);
        assert!(!pso.is_null(), "the metallib's pipeline");
        pso
    };
    // The title's buffer: no-copy shared memory (as winemetal's buffer over
    // existing memory makes it), the CPU writes its src and zeroes its dst.
    let len = 256 * 1024usize;
    // SAFETY: a fresh allocation of `len` bytes, freed below.
    let mem = unsafe { std::alloc::alloc(std::alloc::Layout::from_size_align(len, 16).unwrap()) };
    // SAFETY: `mem` backs the buffer for its life.
    let data = unsafe {
        let b = send!(
            gpu.device,
            c"newBufferWithBytesNoCopy:length:options:deallocator:",
            mem.cast::<c_void>() => *const c_void,
            len as u64 => u64,
            0u64 => u64,
            std::ptr::null_mut::<c_void>() => Id;
            -> Id
        );
        assert!(!b.is_null());
        b
    };
    // SAFETY: the buffer is live; `gpuAddress` returns it.
    let base = unsafe { send!(data, c"gpuAddress"; -> u64) };
    gpu.resident(&[data as u64]);
    let (src_at, dst_at) = (0x1_0000usize, 0x3_0100usize);
    // SAFETY: `mem` is live; the CPU writes the title's offsets.
    unsafe {
        for k in 0..4usize {
            mem.add(src_at + 4 * k)
                .cast::<u32>()
                .write_volatile(100 + k as u32);
            mem.add(dst_at + 4 * k).cast::<u32>().write_volatile(0);
        }
    }
    // Both argument buffers are made up front and stay alive: the one the
    // set does not hold must not take the address of the one it does (a
    // freed buffer's address comes back, and the set holds it).
    //
    // Phase 1: the argument buffer outside the set (as the arena's chunks
    // were before they joined it): the run reads none of it, so the kernel
    // reads and writes through nil addresses and the CPU sees its zeroes.
    // It is sized to page (64 KiB) so out-of-set really evicts it — a small
    // buffer stays resident and a concurrent test's mapping reads it back.
    // SAFETY: the device is live; the new buffer's contents are writable.
    let out = unsafe {
        let b = send!(
            gpu.device,
            c"newBufferWithLength:options:",
            65536u64 => u64,
            0x100u64 => u64;
            -> Id
        );
        assert!(!b.is_null());
        let cpu = send!(b, c"contents"; -> *mut c_void).cast::<u32>();
        (cpu as *mut u64).write_volatile(base + src_at as u64);
        (cpu.add(2) as *mut u64).write_volatile(base + dst_at as u64);
        b
    };
    let got = converted_dispatch(&mut gpu, pso, out, mem, dst_at, 1);
    eprintln!("converted out of set: got={got:?} (want zeroes)");
    assert_eq!(
        got,
        vec![0; 4],
        "a run reads its argument buffer through its set"
    );
    // Phase 2: the argument buffer in the set, as the arena's chunks join
    // it (D6): the run lands what the kernel wrote.
    let (args, args_cpu, _) = gpu.plain(4);
    // SAFETY: `args` is live; the CPU writes the entries.
    unsafe {
        (args_cpu as *mut u64).write_volatile(base + src_at as u64);
        (args_cpu.add(2) as *mut u64).write_volatile(base + dst_at as u64);
    }
    let got = converted_dispatch(&mut gpu, pso, args, mem, dst_at, 2);
    eprintln!("converted in set: got={got:?} (want 101..104)");
    assert_eq!(
        got,
        (101..105).collect::<Vec<u32>>(),
        "the run lands through its set"
    );
    // SAFETY: `out` and `args` went back with their runs; `data` and the
    // pipeline are the test's, and `mem` goes back to the allocator.
    unsafe {
        send!(data as Id, c"release"; -> ());
        send!(pso as Id, c"release"; -> ());
        std::alloc::dealloc(mem, std::alloc::Layout::from_size_align(len, 16).unwrap());
    }
}

/// One run of the wine chain — the PSO, `args` bound at slot 2, one dispatch
/// of four threads — with the queue's set, and what the CPU reads back at
/// the title's dst offsets (`dst_at`) of `mem` afterwards. The run's own
/// objects and the argument buffer `args` go back here (released); `pso`,
/// `data` and `mem` stay the test's.
fn converted_dispatch(
    gpu: &mut Gpu,
    pso: Id,
    args: Id,
    mem: *mut u8,
    dst_at: usize,
    value: u64,
) -> Vec<u32> {
    let mut p = params(QUEUE);
    p.device = gpu.device as u64;
    p.queue = gpu.queue as u64;
    call(&mut p).expect("the queue's Metal 4 queue");
    let (mtl4, event) = (p.mtl4, p.event);
    let mut p = params(ALLOC);
    p.device = gpu.device as u64;
    call(&mut p).expect("a command allocator");
    let allocator = p.allocator;
    let mut p = params(BEGIN);
    p.device = gpu.device as u64;
    p.mtl4 = mtl4;
    p.allocator = allocator;
    p.residency = gpu.set;
    call(&mut p).expect("a command buffer and its compute encoder");
    let (cmdbuf, encoder) = (p.cmdbuf, p.encoder);
    let mut set_pso = CmdSetPso {
        base: CmdBase::new(compute::SET_PSO),
        pso: pso as u64,
        threadgroup_size: Size {
            width: 4,
            height: 1,
            depth: 1,
        },
    };
    let mut set_buffer = CmdSetBuffer {
        base: CmdBase::new(compute::SET_BUFFER),
        buffer: args as u64,
        offset: 0,
        index: 2,
    };
    let dispatch = CmdDispatch {
        base: CmdBase::new(compute::DISPATCH),
        size: Size {
            width: 1,
            height: 1,
            depth: 1,
        },
    };
    set_pso.base.next = std::ptr::from_ref(&set_buffer).cast::<CmdBase>();
    set_buffer.base.next = std::ptr::from_ref(&dispatch).cast::<CmdBase>();
    let mut p = params(ENCODE);
    p.encoder = encoder;
    p.space = 0;
    p.cmds = std::ptr::from_ref::<CmdSetPso>(&set_pso).cast();
    call(&mut p).expect("the compute commands encode");
    let mut p = params(END);
    p.encoder = encoder;
    p.cmdbuf = cmdbuf;
    call(&mut p).expect("the run ends");
    let mut p = params(COMMIT);
    p.mtl4 = mtl4;
    p.cmdbuf = cmdbuf;
    call(&mut p).expect("the run commits");
    let mut p = params(SIGNAL);
    p.mtl4 = mtl4;
    p.event = event;
    p.value = value;
    call(&mut p).expect("the run's event is signalled");
    gpu.reached(event, value);
    // SAFETY: the command buffer's work is done; the buffer is read.
    let got: Vec<u32> = unsafe {
        (0..4usize)
            .map(|k| mem.add(dst_at + 4 * k).cast::<u32>().read_volatile())
            .collect()
    };
    // SAFETY: the run's objects are released after.
    unsafe {
        send!(cmdbuf as Id, c"release"; -> ());
        send!(allocator as Id, c"release"; -> ());
        send!(args as Id, c"release"; -> ());
    }
    got
}
