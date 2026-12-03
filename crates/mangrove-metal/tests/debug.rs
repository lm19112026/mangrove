//! mangrovemsc's debugging call (#221): a command buffer that records encoder
//! execution status, labelled with its encoder and a debug group, completes,
//! and its report says there was no error. (A failing one is not provoked:
//! a GPU fault restarts the GPU, which makes the whole display flicker.)
//!
//! Needs `winemetal.dll` and `mangrovemsc.dll` with `mangrove_msc_debug`
//! (`tools/macos/build-mangrovemsc.sh`); skipped without them. Run with
//! `tools/macos/test-wine.sh -p mangrove-metal --test debug`.

#![cfg(windows)]

use mangrove_metal::{CommandBufferStatus, Msc, Winemetal};

#[test]
fn a_labelled_command_buffer_reports_no_error() {
    let (Some(wm), Some(msc)) = (Winemetal::get(), Msc::get()) else {
        eprintln!("winemetal or mangrovemsc is not installed: skipped");
        return;
    };
    let device = wm.default_device().expect("a Metal device");
    // SAFETY: winemetal calls on our device and queue; the command buffer
    // and encoder are autoreleased into the pool, released last.
    unsafe {
        let queue = (wm.MTLDevice_newCommandQueue)(device, 4);
        let pool = (wm.NSAutoreleasePool_alloc_init)();
        let Some(cmdbuf) = msc.command_buffer(queue) else {
            eprintln!("this mangrovemsc has no debugging call: skipped");
            (wm.NSObject_release)(pool);
            return;
        };
        msc.label(cmdbuf, "debug test");
        let encoder = (wm.MTLCommandBuffer_blitCommandEncoder)(cmdbuf);
        msc.label(encoder, "debug test encoder");
        msc.push_group(encoder, "a group");
        msc.pop_group(encoder);
        (wm.MTLCommandEncoder_endEncoding)(encoder);
        (wm.MTLCommandBuffer_commit)(cmdbuf);
        (wm.MTLCommandBuffer_waitUntilCompleted)(cmdbuf);
        assert_eq!(
            (wm.MTLCommandBuffer_status)(cmdbuf),
            CommandBufferStatus::Completed
        );
        assert_eq!(msc.report(cmdbuf).as_deref(), Some("no error"));
        assert_eq!(wm.command_buffer_error(cmdbuf), None);
        (wm.NSObject_release)(pool);
        (wm.NSObject_release)(queue);
        (wm.NSObject_release)(device);
    }
}
