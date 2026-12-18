//! The Dock icon: with `TARPON_DOCK_ICON=<image file>` (PNG, ICNS, anything
//! `NSImage` reads) the process shows that image in the Dock instead of
//! Wine's generic one.
//!
//! The title's executable carries no icon resources, so winemac.drv has
//! nothing to build the icon from; the image is the user's own, converted
//! locally outside any repository. It is applied on the main thread, once
//! at load and once more a few seconds later (winemac resets the icon while
//! it starts up).

use std::ffi::{CString, c_char, c_void};

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_getClass};

#[link(name = "AppKit", kind = "framework")]
unsafe extern "C" {}

unsafe extern "C" {
    static _dispatch_main_q: u8;
    fn dispatch_async_f(
        queue: *const c_void,
        context: *mut c_void,
        work: extern "C" fn(*mut c_void),
    );
    fn dispatch_after_f(
        when: u64,
        queue: *const c_void,
        context: *mut c_void,
        work: extern "C" fn(*mut c_void),
    );
    fn dispatch_time(when: u64, delta: i64) -> u64;
}

/// `DISPATCH_TIME_NOW`.
const TIME_NOW: u64 = 0;
const RETRY_AFTER_NANOS: i64 = 5_000_000_000;

/// The image file named by `TARPON_DOCK_ICON`, if set and not empty.
fn path() -> Option<CString> {
    let value = std::env::var_os("TARPON_DOCK_ICON")?;
    if value.is_empty() {
        return None;
    }
    use std::os::unix::ffi::OsStrExt;
    CString::new(value.as_bytes()).ok()
}

/// On the main thread: `[NSApp setApplicationIconImage:image]`.
extern "C" fn apply(_: *mut c_void) {
    let Some(file) = path() else { return };
    // SAFETY: Objective-C messages with their methods' signatures, inside
    // an autorelease pool; `image` is owned here and released after the
    // application has retained it.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let nsstring = objc_getClass(c"NSString".as_ptr());
        let image_class = objc_getClass(c"NSImage".as_ptr());
        let app_class = objc_getClass(c"NSApplication".as_ptr());
        if nsstring.is_null() || image_class.is_null() || app_class.is_null() {
            objc_autoreleasePoolPop(pool);
            return;
        }
        let name: Id =
            send!(nsstring, c"stringWithUTF8String:", file.as_ptr() => *const c_char; -> Id);
        let image: Id = send!(image_class, c"alloc"; -> Id);
        let image: Id = send!(image, c"initWithContentsOfFile:", name => Id; -> Id);
        if image.is_null() {
            eprintln!("tarponmsc: TARPON_DOCK_ICON {file:?} is not an image NSImage reads");
        } else {
            let app: Id = send!(app_class, c"sharedApplication"; -> Id);
            let _: () = send!(app, c"setApplicationIconImage:", image => Id; -> ());
            let _: () = send!(image, c"release"; -> ());
        }
        objc_autoreleasePoolPop(pool);
    }
}

extern "C" fn apply_again(context: *mut c_void) {
    apply(context);
}

/// Queues the icon for the main thread, now and once more shortly after.
extern "C" fn start() {
    if path().is_none() {
        return;
    }
    // SAFETY: the main queue and functions that take no context.
    unsafe {
        let queue = (&raw const _dispatch_main_q).cast();
        dispatch_async_f(queue, std::ptr::null_mut(), apply);
        dispatch_after_f(
            dispatch_time(TIME_NOW, RETRY_AFTER_NANOS),
            queue,
            std::ptr::null_mut(),
            apply_again,
        );
    }
}

/// Runs when the library is loaded.
#[used]
#[unsafe(link_section = "__DATA,__mod_init_func")]
static INIT: extern "C" fn() = start;
