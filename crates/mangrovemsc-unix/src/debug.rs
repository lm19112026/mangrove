//! Finding the GPU work that failed: command buffers that record each
//! encoder's execution status (winemetal makes them with `-commandBuffer`,
//! which does not), labels and debug groups on encoders, and a report of a
//! failed command buffer that names its encoders, their states and the
//! debug groups open where it failed.

use std::ffi::{CStr, c_char};

use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_getClass};

/// One request, as both sides lay it out (`mangrove_metal::DebugParams`).
#[repr(C)]
pub struct DebugParams {
    /// In: what to do ([`COMMAND_BUFFER`] and on).
    pub op: u32,
    pub reserved: u32,
    /// In: the queue, encoder or command buffer it is done to.
    pub object: u64,
    /// In: a label or debug group's name, NUL-terminated.
    pub text: *const c_char,
    /// Out ([`REPORT`]): the report, NUL-terminated, cut to `out_len`.
    pub out: *mut u8,
    pub out_len: u64,
    /// Out ([`COMMAND_BUFFER`]): the command buffer, autoreleased into the
    /// calling thread's pool, as `-commandBuffer` would be.
    pub result: u64,
}

const _: () = assert!(size_of::<DebugParams>() == 48);

/// A command buffer of the queue `object` that records encoder execution
/// status (`MTLCommandBufferErrorOptionEncoderExecutionStatus`).
pub const COMMAND_BUFFER: u32 = 0;
/// `object.label = text` (a command buffer or an encoder).
pub const LABEL: u32 = 1;
/// `[object pushDebugGroup:text]` on an encoder.
pub const PUSH: u32 = 2;
/// `[object popDebugGroup]` on an encoder.
pub const POP: u32 = 3;
/// Why the command buffer `object` failed, with its encoders' states.
pub const REPORT: u32 = 4;

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    static MTLCommandBufferEncoderInfoErrorKey: Id;
}

/// An `NSString` of `text`, autoreleased.
///
/// # Safety
/// `text` is NUL-terminated; an autorelease pool is in place.
unsafe fn string(text: *const c_char) -> Id {
    // SAFETY: NSString's class method with its signature.
    unsafe {
        send!(
            objc_getClass(c"NSString".as_ptr()),
            c"stringWithUTF8String:",
            text => *const c_char;
            -> Id
        )
    }
}

/// `s` as Rust text ("" for nil).
///
/// # Safety
/// `s` is nil or an `NSString`.
unsafe fn text(s: Id) -> String {
    if s.is_null() {
        return String::new();
    }
    // SAFETY: NSString's method with its signature.
    let p = unsafe { send!(s, c"UTF8String"; -> *const c_char) };
    if p.is_null() {
        String::new()
    } else {
        // SAFETY: a NUL-terminated string the NSString owns.
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

/// Runs `p`.
///
/// # Safety
/// `p.object` is a live object of the kind the operation wants; `p.text`
/// and `p.out` are valid as the operation reads and writes them.
pub unsafe fn run(p: &mut DebugParams) -> Result<(), String> {
    let object = p.object as Id;
    if object.is_null() {
        return Err("no object".into());
    }
    // SAFETY: Objective-C messages with their methods' signatures (macOS
    // 11's encoder execution status) on the caller's objects.
    unsafe {
        match p.op {
            COMMAND_BUFFER => {
                let class = objc_getClass(c"MTLCommandBufferDescriptor".as_ptr());
                if class.is_null() {
                    return Err("this Metal has no command buffer descriptors".into());
                }
                let desc = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
                // MTLCommandBufferErrorOptionEncoderExecutionStatus.
                send!(desc, c"setErrorOptions:", 1u64 => u64; -> ());
                let cmdbuf = send!(object, c"commandBufferWithDescriptor:", desc => Id; -> Id);
                send!(desc, c"release"; -> ());
                if cmdbuf.is_null() {
                    return Err("the queue made no command buffer".into());
                }
                p.result = cmdbuf as u64;
            }
            LABEL | PUSH => {
                if p.text.is_null() {
                    return Err("no text".into());
                }
                let pool = objc_autoreleasePoolPush();
                let s = string(p.text);
                if p.op == LABEL {
                    send!(object, c"setLabel:", s => Id; -> ());
                } else {
                    send!(object, c"pushDebugGroup:", s => Id; -> ());
                }
                objc_autoreleasePoolPop(pool);
            }
            POP => send!(object, c"popDebugGroup"; -> ()),
            REPORT => {
                let pool = objc_autoreleasePoolPush();
                let report = report(object);
                objc_autoreleasePoolPop(pool);
                if !p.out.is_null() && p.out_len > 0 {
                    let n = report.len().min(p.out_len as usize - 1);
                    std::ptr::copy_nonoverlapping(report.as_ptr(), p.out, n);
                    p.out.add(n).write(0);
                }
            }
            _ => return Err("no such operation".into()),
        }
    }
    Ok(())
}

/// The error of the command buffer `cmdbuf` and, where it recorded them,
/// each encoder's label, state and the debug groups open where it stopped.
///
/// # Safety
/// `cmdbuf` is an `MTLCommandBuffer`; an autorelease pool is in place.
unsafe fn report(cmdbuf: Id) -> String {
    // SAFETY: NSError, NSDictionary, NSArray and MTLCommandBufferEncoderInfo
    // methods with their signatures.
    unsafe {
        let error = send!(cmdbuf, c"error"; -> Id);
        if error.is_null() {
            return "no error".into();
        }
        let mut out = text(send!(error, c"localizedDescription"; -> Id));
        let info = send!(error, c"userInfo"; -> Id);
        let encoders = if info.is_null() {
            std::ptr::null_mut()
        } else {
            send!(info, c"objectForKey:", MTLCommandBufferEncoderInfoErrorKey => Id; -> Id)
        };
        if encoders.is_null() {
            return out;
        }
        let n = send!(encoders, c"count"; -> u64);
        for i in 0..n {
            let e = send!(encoders, c"objectAtIndex:", i => u64; -> Id);
            let label = text(send!(e, c"label"; -> Id));
            let state = match send!(e, c"errorState"; -> i64) {
                1 => "completed",
                2 => "affected",
                3 => "pending",
                4 => "FAULTED",
                _ => "unknown",
            };
            let posts = send!(e, c"debugSignposts"; -> Id);
            let mut groups = Vec::new();
            if !posts.is_null() {
                for k in 0..send!(posts, c"count"; -> u64) {
                    groups.push(text(send!(posts, c"objectAtIndex:", k => u64; -> Id)));
                }
            }
            out.push_str(&format!("; encoder '{label}' {state}"));
            if !groups.is_empty() {
                out.push_str(&format!(" in [{}]", groups.join(" / ")));
            }
        }
        out
    }
}
