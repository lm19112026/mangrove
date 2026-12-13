//! M1 of the Metal host (#221): from Windows code under Wine, through
//! winemetal, Metal wraps 64 KiB of `VirtualAlloc` memory without a copy, a
//! compute dispatch rewrites it, and the CPU reads the result at the same
//! address; then the CPU writes and the GPU reads what it wrote, with no copy
//! and no flush in either direction. This is what lets a Metal host use the
//! title's memory in place of host copies of it.
//!
//! Needs `winemetal.dll` (`tools/macos/install-winemetal.sh`, run by
//! `setup.sh`) and the Metal compiler at build time; without either it is
//! skipped. Run with `tools/macos/test-wine.sh -p mangrove-metal`.

#![cfg(all(windows, mangrove_test_metallib))]

use mangrove_metal::{CommandBufferStatus, Winemetal};
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
};

static KERNEL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/double.metallib"));

/// 64 KiB of words: the title's allocation granularity.
const WORDS: usize = 16 * 1024;

#[test]
fn the_gpu_reads_and_writes_our_memory_in_place() {
    let Some(wm) = Winemetal::get() else {
        eprintln!("winemetal.dll is not installed (tools/macos/install-winemetal.sh): skipped");
        return;
    };
    let device = wm.default_device().expect("a Metal device");
    // SAFETY: a winemetal call on our device.
    let queue = unsafe { (wm.MTLDevice_newCommandQueue)(device, 16) };
    assert_ne!(queue, 0, "a command queue");
    let len = WORDS * 4;
    // SAFETY: a fresh allocation of our own.
    let memory = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            len,
            MEM_RESERVE | MEM_COMMIT,
            PAGE_READWRITE,
        )
    }
    .cast::<u32>();
    assert!(!memory.is_null());
    for i in 0..WORDS {
        // SAFETY: inside the allocation.
        unsafe { memory.add(i).write_volatile(i as u32) };
    }
    // SAFETY: the memory outlives the buffer (freed after it is released).
    let (buffer, gpu_address) = unsafe { wm.buffer_over(device, memory.cast(), len as u64) }
        .expect("a buffer over our own memory, at our address");
    assert_ne!(gpu_address, 0, "the buffer has a GPU address");
    let pso = wm
        .compute_pipeline(device, KERNEL, c"double_plus_one")
        .expect("the test kernel's pipeline");
    let groups = (WORDS / 64) as u64;

    // The GPU writes; the CPU reads it where it wrote, with no copy back.
    assert_eq!(
        wm.dispatch_and_wait(queue, pso, buffer, 64, groups),
        CommandBufferStatus::Completed
    );
    for i in 0..WORDS {
        // SAFETY: inside the allocation; the GPU work has completed.
        let word = unsafe { memory.add(i).read_volatile() };
        assert_eq!(word, i as u32 * 2 + 1, "word {i} after the first dispatch");
    }

    // The CPU writes; the GPU reads it with no upload.
    for i in 0..WORDS {
        // SAFETY: inside the allocation; no GPU work is running.
        unsafe { memory.add(i).write_volatile(7) };
    }
    assert_eq!(
        wm.dispatch_and_wait(queue, pso, buffer, 64, groups),
        CommandBufferStatus::Completed
    );
    for i in 0..WORDS {
        // SAFETY: as above.
        let word = unsafe { memory.add(i).read_volatile() };
        assert_eq!(word, 15, "word {i} after the second dispatch");
    }

    // SAFETY: our objects, released once; the memory after its buffer.
    unsafe {
        (wm.NSObject_release)(pso);
        (wm.NSObject_release)(buffer);
        (wm.NSObject_release)(queue);
        (wm.NSObject_release)(device);
        VirtualFree(memory.cast(), 0, MEM_RELEASE);
    }
}
