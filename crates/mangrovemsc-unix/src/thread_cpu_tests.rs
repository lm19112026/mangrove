//! Native test of the thread CPU call (unix call 15), the thread census's
//! source of CPU times: the task's threads come back with their pthread
//! names and their user plus system times, and the capacities bound the
//! list.
//!
//! Run natively and as the Wine process runs (x86_64 under Rosetta):
//! `cargo test -p mangrovemsc-unix`.

use crate::thread_cpu::*;

unsafe extern "C" {
    fn pthread_setname_np(name: *const i8) -> i32;
}

/// The name this test gives its thread; short enough to survive the
/// pthread name's 63-character limit. The NUL is part of it: the call
/// reads a C string.
const TEST_NAME: &[u8] = b"mangrove-thread-cpu-test\0";

#[test]
fn the_call_lists_the_threads_with_their_names_and_times() {
    // SAFETY: the NUL-terminated name, on the calling thread.
    let named = unsafe { pthread_setname_np(TEST_NAME.as_ptr().cast::<i8>()) };
    assert_eq!(
        named,
        0,
        "the pthread name (errno {})",
        std::io::Error::last_os_error()
    );

    let mut buf: Vec<ThreadCpu> = vec![ThreadCpu::default(); 64];
    let mut p = ThreadCpuParams {
        op: 0,
        reserved: 0,
        count: buf.len() as u64,
        threads: buf.as_mut_ptr(),
        error: [0; 256],
    };
    // SAFETY: the buffer is live for the call.
    let entries = match unsafe { run(&mut p) } {
        Ok(()) => &buf[..p.count as usize],
        Err(why) => panic!("the thread CPU call failed: {why}"),
    };
    assert!(!entries.is_empty(), "the task's threads");
    let mine = entries.iter().find(|e| {
        let name = &e.name[..e.name.iter().position(|&b| b == 0).unwrap_or(e.name.len())];
        name == &TEST_NAME[..TEST_NAME.len() - 1]
    });
    assert!(mine.is_some(), "this thread under its pthread name");
    assert!(
        entries.iter().any(|e| e.cpu_ns > 0),
        "a thread with CPU time"
    );
}

#[test]
fn the_capacity_bounds_the_list() {
    for cap in [0u64, 1] {
        let mut buf: Vec<ThreadCpu> = vec![ThreadCpu::default(); 4];
        let mut p = ThreadCpuParams {
            op: 0,
            reserved: 0,
            count: cap,
            threads: buf.as_mut_ptr(),
            error: [0; 256],
        };
        // SAFETY: the buffer is live for the call.
        assert!(unsafe { run(&mut p) }.is_ok(), "the thread CPU call");
        assert_eq!(p.count, cap, "the task's threads at cap {cap}");
    }
}
