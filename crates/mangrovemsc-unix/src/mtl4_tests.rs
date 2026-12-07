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
        cmdbuf: 0,
        encoder: 0,
        cmds: std::ptr::null(),
        space: 0,
        encoded: 0,
        skipped: 0,
        value: 0,
        release: 0,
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
