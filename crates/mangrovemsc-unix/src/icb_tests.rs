//! Native tests of the indirect command buffer path (`icb`, D8): the encode
//! kernel bounds N dispatch records and encodes them into an ICB, one
//! `executeCommandsInBuffer:withRange:` runs them with the pipeline and the
//! buffers the encoder has set, and the groups that ran are what the bounds
//! allow; a record with a zero count or past the bounds runs nothing.
//!
//! `cargo test -p mangrovemsc-unix icb` and with
//! `--target x86_64-apple-darwin` (as the Wine process runs). Without a Metal
//! device, or one that refuses an ICB, they are skipped, unless
//! `MANGROVE_TEST_NO_SKIP=1`. They run a GPU: one such test process at a
//! time.

use std::ffi::{CStr, c_char, c_void};

use crate::icb::*;
use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_getClass};

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> Id;
}

/// A kernel that counts the threads and the groups it ran, in `hits[0]` and
/// `hits[1]`; its group counts are the ICB command's.
const WORK: &CStr = cr#"
#include <metal_stdlib>
using namespace metal;
kernel void work(device atomic_uint *hits [[buffer(0)]],
                 uint local [[thread_index_in_threadgroup]]) {
    atomic_fetch_add_explicit(&hits[0], 1u, memory_order_relaxed);
    if (local == 0u) {
        atomic_fetch_add_explicit(&hits[1], 1u, memory_order_relaxed);
    }
}
"#;

fn skip(why: &str) {
    assert!(
        std::env::var("MANGROVE_TEST_NO_SKIP").map_or(true, |v| v != "1"),
        "MANGROVE_TEST_NO_SKIP=1 but {why}"
    );
    eprintln!("{why}: skipped");
}

fn nsstring(s: &CStr) -> Id {
    // SAFETY: NSString's class method with a NUL-terminated string.
    unsafe {
        send!(
            objc_getClass(c"NSString".as_ptr()),
            c"stringWithUTF8String:",
            s.as_ptr() => *const c_char;
            -> Id
        )
    }
}

struct Rig {
    device: Id,
    queue: Id,
    encode: Id,
    work: Id,
}

impl Rig {
    fn get() -> Option<Rig> {
        // SAFETY: Metal calls with their methods' signatures; the objects
        // live for the test.
        unsafe {
            let device = MTLCreateSystemDefaultDevice();
            if device.is_null() {
                skip("no Metal device");
                return None;
            }
            let queue = send!(device, c"newCommandQueue"; -> Id);
            let encode = match encode_pipeline(device) {
                Ok(p) => p,
                Err(why) => {
                    skip(&format!("no encode kernel ({why})"));
                    return None;
                }
            };
            let mut error: Id = std::ptr::null_mut();
            let library = send!(
                device,
                c"newLibraryWithSource:options:error:",
                nsstring(WORK) => Id,
                std::ptr::null_mut::<c_void>() => Id,
                &raw mut error => *mut Id;
                -> Id
            );
            assert!(!library.is_null(), "the work kernel compiles");
            let function = send!(library, c"newFunctionWithName:", nsstring(c"work") => Id; -> Id);
            let work = icb_pipeline(device, function, 0).expect("an ICB pipeline");
            Some(Rig {
                device,
                queue,
                encode,
                work,
            })
        }
    }

    fn buffer(&self, bytes: u64) -> Id {
        // SAFETY: a shared buffer of `bytes`.
        unsafe {
            send!(self.device, c"newBufferWithLength:options:", bytes => u64, 0u64 => u64; -> Id)
        }
    }

    /// Runs `records` (`stride` words apart) through the encode kernel and
    /// the ICB, returning (threads, groups) the work kernel counted.
    fn run(&self, records: &[u32], stride: u32, threads: u32, widest: u32) -> (u32, u32) {
        let n = records.len() as u32 / stride;
        // SAFETY: Metal calls with their methods' signatures on objects made
        // here and live until the end; the buffers are shared memory.
        unsafe {
            let pool = objc_autoreleasePoolPush();
            let rec = self.buffer(records.len() as u64 * 4);
            let dst = send!(rec, c"contents"; -> *mut u32);
            std::ptr::copy_nonoverlapping(records.as_ptr(), dst, records.len());
            let params = self.buffer(PARAMS_SIZE as u64);
            let p = EncodeParams {
                records: n,
                stride_words: stride,
                widest,
                unused: 0,
                threads: [threads, 1, 1],
                unused2: 0,
            };
            std::ptr::write(send!(params, c"contents"; -> *mut EncodeParams), p);
            let icb = new_buffer(self.device, u64::from(n)).expect("an ICB");
            let container = self.buffer(CONTAINER_SIZE as u64);
            std::ptr::write(send!(container, c"contents"; -> *mut u64), resource_id(icb));
            let hits = self.buffer(8);
            std::ptr::write_bytes(send!(hits, c"contents"; -> *mut u8), 0, 8);

            let cmdbuf = send!(self.queue, c"commandBuffer"; -> Id);
            let first = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
            encode(
                first,
                self.encode,
                icb,
                (rec, 0),
                (params, 0),
                (container, 0),
                n,
            );
            send!(first, c"endEncoding"; -> ());
            let second = send!(cmdbuf, c"computeCommandEncoder"; -> Id);
            send!(second, c"setComputePipelineState:", self.work => Id; -> ());
            send!(second, c"setBuffer:offset:atIndex:", hits => Id, 0u64 => u64, 0u64 => u64; -> ());
            execute(second, icb, u64::from(n));
            send!(second, c"endEncoding"; -> ());
            send!(cmdbuf, c"commit"; -> ());
            send!(cmdbuf, c"waitUntilCompleted"; -> ());
            let status = send!(cmdbuf, c"status"; -> u64);
            assert_eq!(status, 4, "the command buffer completed (status {status})");
            let out = send!(hits, c"contents"; -> *const u32);
            let got = (*out, *out.add(1));
            for o in [rec, params, container, hits, icb] {
                send!(o, c"release"; -> ());
            }
            objc_autoreleasePoolPop(pool);
            got
        }
    }
}

/// The threads and the groups the bounds allow for `records` of `stride`.
fn expected(records: &[u32], stride: u32, threads: u32, widest: u32) -> (u32, u32) {
    let mut groups = 0u64;
    for r in records.chunks(stride as usize) {
        let g = bounded([r[0], r[1], r[2]], widest);
        groups += u64::from(g[0]) * u64::from(g[1]) * u64::from(g[2]);
    }
    ((groups * u64::from(threads)) as u32, groups as u32)
}

#[test]
fn records_run_as_the_dispatches_they_say() {
    let Some(rig) = Rig::get() else { return };
    // Three words a record.
    let records = [4, 1, 1, 2, 3, 1, 1, 1, 7];
    assert_eq!(
        rig.run(&records, 3, 4, 65_535),
        expected(&records, 3, 4, 65_535)
    );
    assert_eq!(
        rig.run(&records, 3, 4, 65_535),
        (4 * (4 + 6 + 7), 4 + 6 + 7)
    );
}

#[test]
fn records_with_a_stride_and_other_words_between() {
    let Some(rig) = Rig::get() else { return };
    // Five words a record (a draw-sized stride): the words past the third
    // mean nothing here.
    let records = [3, 2, 1, 99, 99, 5, 1, 1, 99, 99];
    assert_eq!(rig.run(&records, 5, 2, 65_535), (2 * (6 + 5), 6 + 5));
}

#[test]
fn a_record_with_a_zero_count_runs_nothing_and_the_others_still_do() {
    let Some(rig) = Rig::get() else { return };
    let records = [0, 1, 1, 3, 0, 1, 2, 2, 0, 5, 1, 1, 1, 1, 1];
    assert_eq!(rig.run(&records, 3, 1, 65_535), (5 + 1, 5 + 1));
}

#[test]
fn garbage_records_are_bounded_as_the_clamp_bounds_them() {
    let Some(rig) = Rig::get() else { return };
    let records = [
        u32::MAX,
        1,
        1, // x cut to 65,535
        u32::MAX,
        u32::MAX,
        u32::MAX, // past the groups: nothing
        1 << 20,
        1,
        1, // x cut (65,535 is the widest)
        65_535,
        17,
        1, // 65,535 by 17 is past the groups: nothing
        2,
        2,
        2, // as it says
    ];
    let want = expected(&records, 3, 1, 65_535);
    assert_eq!(want, (65_535 + 65_535 + 8, 65_535 + 65_535 + 8));
    assert_eq!(rig.run(&records, 3, 1, 65_535), want);
    // The wide limit under Wine: a record up to 2^20 groups in x runs whole.
    let wide = [1 << 20, 1, 1, 70_000, 1, 1];
    assert_eq!(
        rig.run(&wide, 3, 1, 1 << 20),
        ((1 << 20) + 70_000, (1 << 20) + 70_000)
    );
}

#[test]
fn a_run_after_a_longer_one_does_not_run_the_commands_left_behind() {
    let Some(rig) = Rig::get() else { return };
    let long = [3, 1, 1, 3, 1, 1, 3, 1, 1, 3, 1, 1];
    assert_eq!(rig.run(&long, 3, 1, 65_535), (12, 12));
    let short = [2, 1, 1];
    assert_eq!(rig.run(&short, 3, 1, 65_535), (2, 2));
}
