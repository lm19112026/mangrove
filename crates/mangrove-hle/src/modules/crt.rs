//! The title's `memcpy`, `memmove` and `memset` (`VCRUNTIME140.dll`), bound
//! to wrappers with `MANGROVE_DESCRIPTOR_STORES` (off by default).
//!
//! Grand Theft Auto VI copies descriptor records into its shader-visible
//! view heap with the C runtime's `memcpy`, the host's, among its other
//! writers. With the switch the heap's pages are not guarded
//! (`mangrove_gpu::port_descriptors`), so no fault tells of those copies:
//! each wrapper calls the host's own function, so what is copied is exactly
//! what it was, then marks the slots of the adopted descriptor heap it
//! wrote (`mangrove_gpu::port_descriptors::copied`). A destination outside
//! that heap costs a load and a compare.
//!
//! Only the title's images bind these (the loader resolves their imports
//! here); Mangrove's own code calls its own C runtime.

// The title's pointers, passed on to the host functions as they came.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::OnceLock;

use crate::{HleModule, hle_export};

type Copy = unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> *mut c_void;
type Fill = unsafe extern "C" fn(*mut c_void, i32, usize) -> *mut c_void;

/// Whether the title's `memcpy`, `memmove` and `memset` are ours
/// (`MANGROVE_DESCRIPTOR_STORES`).
pub fn enabled() -> bool {
    mangrove_gpu::port_descriptors::asked()
}

/// The host's functions the wrappers call.
struct Host {
    memcpy: Copy,
    memmove: Copy,
    memset: Fill,
}

static HOST: OnceLock<Option<Host>> = OnceLock::new();

fn host() -> Option<&'static Host> {
    HOST.get_or_init(|| {
        let find = |name: &str| crate::host::function("vcruntime140.dll", name);
        let (memcpy, memmove, memset) = (find("memcpy")?, find("memmove")?, find("memset")?);
        // SAFETY: the host C runtime's functions of these signatures.
        Some(unsafe {
            Host {
                memcpy: std::mem::transmute::<usize, Copy>(memcpy),
                memmove: std::mem::transmute::<usize, Copy>(memmove),
                memset: std::mem::transmute::<usize, Fill>(memset),
            }
        })
    })
    .as_ref()
}

/// The host functions, resolved when the module was made (before the title
/// binds the wrappers).
fn functions() -> &'static Host {
    host().expect("the host's memcpy, memmove and memset, resolved when the module was made")
}

pub extern "C" fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    // SAFETY: the title's arguments, passed on to the host's own function.
    let out = unsafe { (functions().memcpy)(dst, src, n) };
    mangrove_gpu::port_descriptors::copied(dst as usize, n);
    out
}

pub extern "C" fn memmove(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    // SAFETY: as above.
    let out = unsafe { (functions().memmove)(dst, src, n) };
    mangrove_gpu::port_descriptors::copied(dst as usize, n);
    out
}

pub extern "C" fn memset(dst: *mut c_void, value: i32, n: usize) -> *mut c_void {
    // SAFETY: as above.
    let out = unsafe { (functions().memset)(dst, value, n) };
    mangrove_gpu::port_descriptors::copied(dst as usize, n);
    out
}

/// The wrappers, bound only with the switch and when the host's functions
/// are there (else the title binds the host's, as without the switch).
pub(crate) fn module() -> HleModule {
    let exports = if host().is_some() {
        vec![
            hle_export!(memcpy),
            hle_export!(memmove),
            hle_export!(memset),
        ]
    } else {
        tracing::warn!(
            "MANGROVE_DESCRIPTOR_STORES: the host's vcruntime140 memcpy, memmove or memset not \
             found; not bound"
        );
        Vec::new()
    };
    HleModule {
        name: "crt",
        dlls: &["vcruntime140.dll"],
        exports,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The wrappers copy, move (overlapping) and fill as the host's
    /// functions do, and return the destination.
    #[test]
    fn the_wrappers_do_what_the_host_functions_do() {
        let module = module();
        assert_eq!(
            module.exports.iter().map(|e| e.name).collect::<Vec<_>>(),
            ["memcpy", "memmove", "memset"]
        );
        let src: Vec<u8> = (0..300u32).map(|k| (k * 13 + 1) as u8).collect();
        let mut dst = vec![0u8; 300];
        let out = memcpy(dst.as_mut_ptr().cast(), src.as_ptr().cast(), 300);
        assert_eq!(out, dst.as_mut_ptr().cast());
        assert_eq!(dst, src);
        // Overlapping, forward and back.
        let mut buf: Vec<u8> = (0..64u8).collect();
        memmove(buf[8..].as_mut_ptr().cast(), buf.as_ptr().cast(), 32);
        assert_eq!(&buf[8..40], &(0..32u8).collect::<Vec<_>>()[..]);
        let mut buf: Vec<u8> = (0..64u8).collect();
        memmove(buf.as_mut_ptr().cast(), buf[8..].as_ptr().cast(), 32);
        assert_eq!(&buf[..32], &(8..40u8).collect::<Vec<_>>()[..]);
        let mut fill = [1u8; 100];
        let out = memset(fill[10..].as_mut_ptr().cast(), 0x1_5a, 50);
        assert_eq!(out, fill[10..].as_mut_ptr().cast());
        assert!(
            fill[10..60].iter().all(|&x| x == 0x5a)
                && fill[..10].iter().chain(&fill[60..]).all(|&x| x == 1)
        );
        // Nothing to copy, nowhere.
        memcpy(std::ptr::null_mut(), std::ptr::null(), 0);
    }
}
