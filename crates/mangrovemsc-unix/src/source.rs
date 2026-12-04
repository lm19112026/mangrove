//! A Metal library compiled from its source at run time
//! (`newLibraryWithSource:options:error:`), for Mangrove's own kernels where
//! the build had no Metal compiler (#1016). Metal's compiler for source
//! ships with macOS, so Command Line Tools are enough. winemetal takes only
//! compiled libraries.

use std::ffi::c_char;

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_getClass};
use crate::pipeline::describe;

/// A compilation, as both sides lay it out (`mangrove_metal::SourceParams`).
#[repr(C)]
pub struct SourceParams {
    /// In: `id<MTLDevice>`.
    pub device: u64,
    /// In: the Metal source, NUL-terminated.
    pub source: *const c_char,
    /// Out: the `id<MTLLibrary>`, owned by the caller.
    pub library: u64,
    /// Out: why it failed, NUL-terminated.
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<SourceParams>() == 280);

/// Fills `p.library`.
///
/// # Safety
/// `p.device` is a live `id<MTLDevice>` and `p.source` a NUL-terminated
/// string.
pub unsafe fn compile(p: &mut SourceParams) -> Result<(), String> {
    // SAFETY: Objective-C messages with their methods' signatures; the
    // library is new (+1) and goes to the caller, the pool takes the rest.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let class = objc_getClass(c"NSString".as_ptr());
        let source = send!(class, c"stringWithUTF8String:", p.source => *const c_char; -> Id);
        let mut error: Id = std::ptr::null_mut();
        let library = if source.is_null() {
            std::ptr::null_mut()
        } else {
            send!(
                p.device as Id,
                c"newLibraryWithSource:options:error:",
                source => Id,
                std::ptr::null_mut::<std::ffi::c_void>() => Id,
                &raw mut error => *mut Id;
                -> Id
            )
        };
        let why = if library.is_null() {
            Some(if source.is_null() {
                "the source is not UTF-8".to_string()
            } else {
                describe(error)
            })
        } else {
            None
        };
        objc_autoreleasePoolPop(pool);
        match why {
            Some(why) => Err(why),
            None => {
                p.library = library as u64;
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    unsafe extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
    }

    fn compiled(source: &CStr) -> Result<u64, String> {
        // SAFETY: Metal's own default device, retained for the process.
        let device = unsafe { MTLCreateSystemDefaultDevice() };
        assert!(!device.is_null(), "no Metal device");
        let mut p = SourceParams {
            device: device as u64,
            source: source.as_ptr(),
            library: 0,
            error: [0; 256],
        };
        // SAFETY: a live device and a NUL-terminated source.
        unsafe { compile(&mut p) }.map(|()| p.library)
    }

    #[test]
    fn a_kernel_compiles_into_a_library() {
        let library = compiled(
            c"#include <metal_stdlib>
            using namespace metal;
            kernel void fill(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
                out[i] = i;
            }",
        )
        .expect("the kernel compiles");
        assert_ne!(library, 0);
        // SAFETY: the library is ours, as its function is.
        unsafe {
            let name = send!(objc_getClass(c"NSString".as_ptr()), c"stringWithUTF8String:", c"fill".as_ptr() => *const c_char; -> Id);
            let f = send!(library as Id, c"newFunctionWithName:", name => Id; -> Id);
            assert!(!f.is_null(), "the library has the kernel");
            send!(f, c"release"; -> ());
            send!(library as Id, c"release"; -> ());
        }
    }

    #[test]
    fn a_broken_source_says_why() {
        let why = compiled(c"kernel void broken( {").expect_err("the source is refused");
        assert!(!why.is_empty() && why != "Metal refused it", "{why}");
    }
}
