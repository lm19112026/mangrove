//! `MANGROVE_GPU_CAPTURE` on this machine's own GPU: a made-up frame
//! (`mangrove_gpu::replay::testing`) runs through the host layer with the
//! capture on and its `go` file already in the folder, so the first presented
//! frame starts the capture, the next stops it, and the `.gputrace` document
//! must come out of the stop.
//!
//! The test's own process must be launched with `MTL_CAPTURE_ENABLED=1`:
//! Metal's capture layer reads that from the process environment when the
//! first device is made, and under Wine the test's `set_var` reaches the
//! Windows environment, not the unix one Metal's `getenv` reads — a `set_var`
//! here alone leaves the capture without its document. Where either the
//! environment or a GPU is missing, the test skips, and
//! `MANGROVE_TEST_NO_SKIP=1` fails it (`tests/hold.rs` does the same).
#![cfg(windows)]

use mangrove_gpu::replay::testing;

/// Fails where `MANGROVE_TEST_NO_SKIP` asks that nothing be skipped.
fn skipped(why: &str) {
    assert!(
        std::env::var_os("MANGROVE_TEST_NO_SKIP").is_none_or(|v| v == "0"),
        "SKIPPED GPU TEST: {why}"
    );
    eprintln!("SKIPPED GPU TEST: {why}");
}

#[test]
fn a_made_up_frame_is_gpu_captured() {
    if std::env::var("MTL_CAPTURE_ENABLED").as_deref() != Ok("1") {
        skipped("MTL_CAPTURE_ENABLED is not 1 in the process environment at launch");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    // Asked for as a title's run asks: by the environment, before the host
    // device is made (tests/replay.rs does the same for the recorder). A
    // frame is captured, so the first present starts the capture and the
    // second stops it, with the document in between.
    let value = format!("{};frames=1", dir.path().display());
    // SAFETY: no other thread of this process reads the environment yet.
    unsafe {
        std::env::set_var("MANGROVE_GPU_CAPTURE", value);
    }
    std::fs::write(dir.path().join("go"), b"").unwrap();
    let Some(_made) = testing::run(14, 4) else {
        skipped("no host GPU");
        return;
    };
    let trace = dir.path().join("frame.gputrace");
    // The document may come a moment after the stop; wait for it, then ask
    // the module for its own proof of it: the GPU trace document is Metal's
    // package, a folder of parts whose own size means nothing.
    let mut there = false;
    for _ in 0..60 {
        there = mangrove_gpu::gpu_capture::trace_is_there(&trace);
        if there {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(
        there,
        "the capture left {} out: exists={}, is_dir={}, len={}, parts={}",
        trace.display(),
        trace.exists(),
        trace.is_dir(),
        std::fs::metadata(&trace).map(|m| m.len()).unwrap_or(0),
        std::fs::read_dir(&trace).map(|rd| rd.count()).unwrap_or(0)
    );
}
