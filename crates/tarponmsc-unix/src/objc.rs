//! The Objective-C runtime, as much of it as the Mac side needs: classes,
//! selectors, and `objc_msgSend` called with each method's own signature.

use std::ffi::{CStr, c_char, c_void};

pub type Id = *mut c_void;
pub type Sel = *const c_void;

#[link(name = "objc")]
unsafe extern "C" {
    pub fn objc_getClass(name: *const c_char) -> Id;
    pub fn sel_registerName(name: *const c_char) -> Sel;
    pub fn objc_msgSend();
    pub fn objc_autoreleasePoolPush() -> *mut c_void;
    pub fn objc_autoreleasePoolPop(pool: *mut c_void);
}

// The Metal classes the descriptors are made of.
#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {}

pub fn sel(name: &CStr) -> Sel {
    // SAFETY: a NUL-terminated selector name.
    unsafe { sel_registerName(name.as_ptr()) }
}

/// `objc_msgSend` as a function of the given signature: each message is
/// sent with the exact C signature of its method.
macro_rules! send {
    ($recv:expr, $sel:literal $(, $arg:expr => $ty:ty)* ; -> $ret:ty) => {{
        // SAFETY: by the caller of the enclosing unsafe block: the method
        // named by the selector has this signature.
        let f: unsafe extern "C" fn($crate::objc::Id, $crate::objc::Sel $(, $ty)*) -> $ret =
            std::mem::transmute($crate::objc::objc_msgSend as unsafe extern "C" fn());
        f($recv, $crate::objc::sel($sel) $(, $arg)*)
    }};
}
