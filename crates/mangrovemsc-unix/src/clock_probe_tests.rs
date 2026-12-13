//! A probe of the GPU's clock, to run beside the game (#1212): BareMetalVI
//! #812's (by `teamusec-krause`), which found an M5 Max's GPU at its idle
//! clock while ~90 % busy. Every `PROBE_EVERY_S` (2) seconds for
//! `PROBE_SECONDS` (300) it times an ALU-only kernel (an FMA chain in 16,384
//! threads, touching no memory but its result) and a 64 MB read on a queue of
//! its own, each the least of three GPU times (`GPUEndTime -
//! GPUStartTime`). The ALU kernel follows the core clock; the read mostly
//! the memory's. In their runs the ALU kernel took 0.074 to 0.083 ms with
//! the game healthy and 0.27 ms, its time with the GPU idle, once the game
//! had slowed; the read slowed only about 1.25 times.
//!
//! ```sh
//! cargo test -p mangrovemsc-unix --release --lib -- --ignored --nocapture probe_gpu_clock
//! ```
//!
//! Its own time with nothing else running is the idle clock's; it shows at
//! the start, before its own work raises the clock.

use std::ffi::{CStr, c_char, c_void};
use std::time::{Duration, Instant};

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_getClass};

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

const KERNELS: &CStr = cr#"
#include <metal_stdlib>
using namespace metal;
// ALU only: a chain of fused multiply-adds per thread; one word written so
// that the chain is kept.
kernel void alu(device float* out [[buffer(0)]], constant uint& steps [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
    float a = float(i) * 1e-6f, b = 1.0001f;
    for (uint k = 0; k < steps; k++) {
        a = fma(a, b, 0.25f);
        b = fma(b, 0.999f, a * 1e-7f);
    }
    if (a == 12345.0f) out[i & 1023u] = b;
}
// A read of `count` 16-byte words, summed per thread.
kernel void read(device const uint4* src [[buffer(0)]], device uint* out [[buffer(1)]],
                 constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]],
                 uint n [[threads_per_grid]]) {
    uint4 acc = 0;
    for (uint k = i; k < count; k += n) acc += src[k];
    out[i] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}
"#;

#[repr(C)]
struct Size {
    w: u64,
    h: u64,
    d: u64,
}

const ALU_THREADS: u64 = 16_384;
const READ_BYTES: u64 = 64 << 20;
const READ_THREADS: u64 = 65_536;

fn var<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(default)
}

/// `name` as an autoreleased `NSString`.
///
/// # Safety
/// Inside an autorelease pool.
unsafe fn ns_string(name: &CStr) -> Id {
    // SAFETY: by the caller.
    unsafe {
        send!(
            objc_getClass(c"NSString".as_ptr()),
            c"stringWithUTF8String:",
            name.as_ptr() => *const c_char;
            -> Id
        )
    }
}

/// The GPU time of one dispatch of `pso` over `threads` with `buffers` at
/// indices 0, 1, ... and `constant` after them, in ms: the least of three.
///
/// # Safety
/// Live Metal objects of one device; `pso`'s kernel takes those buffers.
unsafe fn time(queue: Id, pso: Id, buffers: &[Id], constant: u32, threads: u64) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..3 {
        // SAFETY: by the caller; Metal calls with their methods' signatures,
        // inside a pool of our own.
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let c = send!(queue, c"commandBuffer"; -> Id);
            let e = send!(c, c"computeCommandEncoder"; -> Id);
            send!(e, c"setComputePipelineState:", pso => Id; -> ());
            for (index, &buffer) in buffers.iter().enumerate() {
                send!(
                    e,
                    c"setBuffer:offset:atIndex:",
                    buffer => Id,
                    0u64 => u64,
                    index as u64 => u64;
                    -> ()
                );
            }
            send!(
                e,
                c"setBytes:length:atIndex:",
                (&raw const constant).cast::<c_void>() => *const c_void,
                4u64 => u64,
                buffers.len() as u64 => u64;
                -> ()
            );
            send!(
                e,
                c"dispatchThreads:threadsPerThreadgroup:",
                Size { w: threads, h: 1, d: 1 } => Size,
                Size { w: 256, h: 1, d: 1 } => Size;
                -> ()
            );
            send!(e, c"endEncoding"; -> ());
            send!(c, c"commit"; -> ());
            send!(c, c"waitUntilCompleted"; -> ());
            let took = send!(c, c"GPUEndTime"; -> f64) - send!(c, c"GPUStartTime"; -> f64);
            if took > 0.0 {
                best = best.min(took * 1e3);
            }
            objc_autoreleasePoolPop(pool);
        }
    }
    best
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(f64::NAN)
}

#[test]
#[ignore = "a probe: prints the GPU times of a fixed kernel for minutes"]
fn probe_gpu_clock() {
    let seconds: f64 = var("PROBE_SECONDS", 300.0);
    let every: f64 = var("PROBE_EVERY_S", 2.0);
    let steps: u32 = var("PROBE_ALU_STEPS", 2048);
    // SAFETY: Metal calls with their methods' signatures; the objects live
    // for the test.
    unsafe {
        let device = MTLCreateSystemDefaultDevice();
        if device.is_null() {
            eprintln!("no Metal device: skipped");
            return;
        }
        let pool = objc_autoreleasePoolPush();
        let mut error: Id = std::ptr::null_mut();
        let library = send!(
            device,
            c"newLibraryWithSource:options:error:",
            ns_string(KERNELS) => Id,
            std::ptr::null_mut::<c_void>() => Id,
            &raw mut error => *mut Id;
            -> Id
        );
        assert!(!library.is_null(), "the probe's kernels compile");
        let pso = |name: &CStr| {
            let mut error: Id = std::ptr::null_mut();
            let function = send!(library, c"newFunctionWithName:", ns_string(name) => Id; -> Id);
            let pso = send!(
                device,
                c"newComputePipelineStateWithFunction:error:",
                function => Id,
                &raw mut error => *mut Id;
                -> Id
            );
            assert!(!pso.is_null(), "the probe's {name:?} pipeline");
            pso
        };
        let (alu, read) = (pso(c"alu"), pso(c"read"));
        objc_autoreleasePoolPop(pool);
        let queue = send!(device, c"newCommandQueue"; -> Id);
        let buffer = |bytes: u64| {
            // Private storage: the GPU's own memory, never the CPU's.
            let b = send!(
                device,
                c"newBufferWithLength:options:",
                bytes => u64,
                0x20u64 => u64;
                -> Id
            );
            assert!(!b.is_null(), "a buffer of {bytes} bytes");
            b
        };
        let (out, src) = (buffer(READ_THREADS * 4), buffer(READ_BYTES));
        let words = (READ_BYTES / 16) as u32;

        eprintln!(
            "probe: an ALU kernel ({ALU_THREADS} threads, {steps} steps) and a {} MB read, every {every} s for {seconds} s; ms, least of 3",
            READ_BYTES >> 20
        );
        let start = Instant::now();
        let (mut alus, mut reads) = (Vec::new(), Vec::new());
        while start.elapsed().as_secs_f64() < seconds {
            let a = time(queue, alu, &[out], steps, ALU_THREADS);
            let r = time(queue, read, &[src, out], words, READ_THREADS);
            eprintln!(
                "probe: t={:7.1} s  alu {a:7.3}  read {r:7.3}",
                start.elapsed().as_secs_f64()
            );
            alus.push(a);
            reads.push(r);
            std::thread::sleep(Duration::from_secs_f64(every));
        }
        let least = |v: &[f64]| v.iter().copied().fold(f64::MAX, f64::min);
        eprintln!(
            "probe: {} samples; alu least {:.3} median {:.3}, read least {:.3} median {:.3}",
            alus.len(),
            least(&alus),
            median(alus.clone()),
            least(&reads),
            median(reads.clone())
        );
        for o in [alu, read, queue, out, src, library] {
            send!(o, c"release"; -> ());
        }
    }
}
