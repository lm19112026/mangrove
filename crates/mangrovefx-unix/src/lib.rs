//! The Mac side of `mangrovefx` (#221): a Wine unix library that drives
//! MetalFX's frame interpolator (`MTLFXFrameInterpolator`, macOS 26) for
//! Mangrove's Windows code, which winemetal v0.80 has no export for. Wine
//! loads it as `x86_64-unix/mangrovefx.so` beside the builtin `mangrovefx.dll`
//! (`crates/mangrovefx`) in a folder `WINEDLLPATH` names
//! (`tools/macos/build-mangrovefx.sh`); the DLL's calls arrive here through
//! `__wine_unix_call_funcs`, on the calling thread, in the same address
//! space. winemetal's handles are the Objective-C objects themselves, so
//! the device, command buffers, textures and fences cross as they are.
//!
//! The calls and their parameters: `mangrove_metal::interpolator`. Under
//! Rosetta (Wine's x86-64 code) the interpolator runs on the GPU and never
//! reaches the Neural Engine, unlike MetalFX's temporal scaler (whose
//! `com.apple.appleneuralengine Code=26` is Rosetta's): 3.45 ms a picture
//! at 3840x2160, as natively.

#![cfg(target_os = "macos")]

use std::ffi::{CStr, c_char, c_void};

use mangrove_metal::interpolator::{CALLS, Create, Encode, Release, Signature, Supported};

type Id = *mut c_void;
type Sel = *const c_void;

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> Id;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_msgSend();
    fn objc_autoreleasePoolPush() -> *mut c_void;
    fn objc_autoreleasePoolPop(pool: *mut c_void);
}

unsafe extern "C" {
    /// `<sys/codesign.h>`.
    fn csops(pid: i32, ops: u32, useraddr: *mut c_void, usersize: usize) -> i32;
    fn getpid() -> i32;
    /// `<libproc.h>`: the executable's path, its length (0 on failure).
    fn proc_pidpath(pid: i32, buffer: *mut c_void, size: u32) -> i32;
    /// `<mach-o/dyld.h>`: the images loaded.
    fn _dyld_image_count() -> u32;
    fn _dyld_get_image_name(index: u32) -> *const c_char;
}

/// Wine's installed loader: beside its `ntdll.so` (`lib/wine/x86_64-unix/`).
/// The process runs it through a link in a temporary folder
/// (CrossOver's `preloader_exec`), which `proc_pidpath` names instead, and
/// signing that link would not reach the loader.
fn installed_loader() -> Option<String> {
    const NTDLL: &str = "/lib/wine/x86_64-unix/ntdll.so";
    // SAFETY: dyld's own count of its list; a name stays valid while its
    // image is loaded, and ntdll.so stays loaded for the process's life.
    let count = unsafe { _dyld_image_count() };
    (0..count).find_map(|i| {
        // SAFETY: an index under dyld's count; null if the image went.
        let name = unsafe { _dyld_get_image_name(i) };
        if name.is_null() {
            return None;
        }
        // SAFETY: a NUL-terminated path from dyld.
        let name = unsafe { CStr::from_ptr(name) }.to_str().ok()?;
        let folder = name.strip_suffix(NTDLL)?;
        Some(format!("{folder}/lib/wine/x86_64-unix/wine"))
    })
}

/// `CS_OPS_STATUS`: the process's code signature status flags.
const CS_OPS_STATUS: u32 = 0;

#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}
#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {}
#[link(name = "MetalFX", kind = "framework")]
unsafe extern "C" {}

fn sel(name: &CStr) -> Sel {
    // SAFETY: a NUL-terminated selector name.
    unsafe { sel_registerName(name.as_ptr()) }
}

/// `objc_msgSend` with the method's own C signature.
macro_rules! send {
    ($recv:expr, $sel:literal $(, $arg:expr => $ty:ty)* ; -> $ret:ty) => {{
        // SAFETY: by the caller of the enclosing unsafe block: the method
        // named by the selector has this signature.
        let f: unsafe extern "C" fn(Id, Sel $(, $ty)*) -> $ret =
            std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
        f($recv, sel($sel) $(, $arg)*)
    }};
}

const SUCCESS: u32 = 0;
const UNSUCCESSFUL: u32 = 0xC000_0001;
const NOT_SUPPORTED: u32 = 0xC000_00BB;

/// `MTLFXFrameInterpolatorDescriptor`, null before macOS 26.
fn descriptor_class() -> Id {
    // SAFETY: a NUL-terminated class name.
    unsafe { objc_getClass(c"MTLFXFrameInterpolatorDescriptor".as_ptr()) }
}

/// Runs `f` in an autorelease pool of its own.
fn pooled<R>(f: impl FnOnce() -> R) -> R {
    // SAFETY: a pool pushed and popped on this thread around `f`.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let r = f();
        objc_autoreleasePoolPop(pool);
        r
    }
}

fn write_error(error: &mut [u8; 256], why: &str) {
    let n = why.len().min(error.len() - 1);
    error[..n].copy_from_slice(&why.as_bytes()[..n]);
    error[n] = 0;
}

unsafe extern "C" fn supported(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `Supported`.
    let p = unsafe { &mut *args.cast::<Supported>() };
    p.calls = CALLS;
    let class = descriptor_class();
    p.supported = 0;
    if class.is_null() {
        return NOT_SUPPORTED;
    }
    if p.device == 0 {
        // Only whether the library answers.
        return SUCCESS;
    }
    pooled(|| {
        // SAFETY: `+supportsDevice:` on the class, a live device.
        let yes = unsafe { send!(class, c"supportsDevice:", p.device as Id => Id; -> i8) };
        p.supported = u32::from(yes != 0);
    });
    SUCCESS
}

unsafe extern "C" fn create(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `Create`.
    let c = unsafe { &mut *args.cast::<Create>() };
    c.interpolator = 0;
    let class = descriptor_class();
    if class.is_null() {
        write_error(
            &mut c.error,
            "MetalFX has no frame interpolator before macOS 26",
        );
        return NOT_SUPPORTED;
    }
    pooled(|| {
        // SAFETY: MetalFX's messages with their signatures (MTLFXFrameInterpolator.h);
        // the descriptor is ours, released once; the device is live.
        unsafe {
            let d: Id = send!(class, c"alloc"; -> Id);
            let d: Id = send!(d, c"init"; -> Id);
            let format = |s: &'static CStr, f: u32| {
                let set: unsafe extern "C" fn(Id, Sel, u64) =
                    std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
                set(d, sel(s), u64::from(f));
            };
            format(c"setColorTextureFormat:", c.color_format);
            format(c"setOutputTextureFormat:", c.output_format);
            format(c"setDepthTextureFormat:", c.depth_format);
            format(c"setMotionTextureFormat:", c.motion_format);
            if c.ui_format != 0 {
                format(c"setUITextureFormat:", c.ui_format);
            }
            format(c"setInputWidth:", c.input[0]);
            format(c"setInputHeight:", c.input[1]);
            format(c"setOutputWidth:", c.output[0]);
            format(c"setOutputHeight:", c.output[1]);
            let i: Id = send!(d, c"newFrameInterpolatorWithDevice:", c.device as Id => Id; -> Id);
            send!(d, c"release"; -> ());
            if i.is_null() {
                write_error(
                    &mut c.error,
                    "MetalFX made no frame interpolator for these formats and sizes",
                );
                return UNSUCCESSFUL;
            }
            let usage = |s: &'static CStr| {
                let get: unsafe extern "C" fn(Id, Sel) -> u64 =
                    std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
                get(i, sel(s)) as u32
            };
            c.usage = [
                usage(c"colorTextureUsage"),
                usage(c"outputTextureUsage"),
                usage(c"depthTextureUsage"),
                usage(c"motionTextureUsage"),
                usage(c"uiTextureUsage"),
            ];
            c.interpolator = i as u64;
            SUCCESS
        }
    })
}

unsafe extern "C" fn encode(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes an `Encode`.
    let e = unsafe { &*args.cast::<Encode>() };
    if e.interpolator == 0 || e.command_buffer == 0 {
        return UNSUCCESSFUL;
    }
    let i = e.interpolator as Id;
    pooled(|| {
        // SAFETY: MetalFX's messages with their signatures on our
        // interpolator and live objects of the caller's; the textures are
        // let go after the encode (the command buffer holds them).
        unsafe {
            let object = |s: &'static CStr, o: u64| {
                let set: unsafe extern "C" fn(Id, Sel, Id) =
                    std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
                set(i, sel(s), o as Id);
            };
            let float = |s: &'static CStr, v: f32| {
                let set: unsafe extern "C" fn(Id, Sel, f32) =
                    std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
                set(i, sel(s), v);
            };
            let flag = |s: &'static CStr, v: u32| {
                let set: unsafe extern "C" fn(Id, Sel, i8) =
                    std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
                set(i, sel(s), i8::from(v != 0));
            };
            let textures: [(&CStr, u64); 6] = [
                (c"setColorTexture:", e.color),
                (c"setPrevColorTexture:", e.previous),
                (c"setDepthTexture:", e.depth),
                (c"setMotionTexture:", e.motion),
                (c"setUITexture:", e.ui),
                (c"setOutputTexture:", e.output),
            ];
            for (s, t) in textures {
                object(s, t);
            }
            object(c"setFence:", e.fence);
            float(c"setMotionVectorScaleX:", e.motion_scale[0]);
            float(c"setMotionVectorScaleY:", e.motion_scale[1]);
            float(c"setJitterOffsetX:", e.jitter[0]);
            float(c"setJitterOffsetY:", e.jitter[1]);
            float(c"setDeltaTime:", e.delta_time);
            float(c"setNearPlane:", e.near);
            float(c"setFarPlane:", e.far);
            float(c"setFieldOfView:", e.fov_degrees);
            float(c"setAspectRatio:", e.aspect);
            flag(c"setShouldResetHistory:", e.reset);
            flag(c"setDepthReversed:", e.depth_reversed);
            flag(c"setIsUITextureComposited:", e.ui_composited);
            send!(i, c"encodeToCommandBuffer:", e.command_buffer as Id => Id; -> ());
            for (s, _) in textures {
                object(s, 0);
            }
            object(c"setFence:", 0);
        }
    });
    SUCCESS
}

unsafe extern "C" fn release(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `Release`.
    let r = unsafe { &*args.cast::<Release>() };
    if r.object != 0 {
        // SAFETY: an object `create` made, released once.
        unsafe { send!(r.object as Id, c"release"; -> ()) };
    }
    SUCCESS
}

/// This process's code signature status (`Signature`): under Wine, every
/// Windows program runs as Wine's loader, whose signature this is.
unsafe extern "C" fn signature(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `Signature`.
    let p = unsafe { &mut *args.cast::<Signature>() };
    let mut status = 0u32;
    // SAFETY: our own process; a 4-byte out-buffer of ours.
    let answered = unsafe { csops(getpid(), CS_OPS_STATUS, (&raw mut status).cast(), 4) } == 0;
    p.status = status;
    p.answered = u32::from(answered);
    p.path = [0; 1024];
    if let Some(loader) = installed_loader().filter(|l| l.len() < p.path.len()) {
        p.path[..loader.len()].copy_from_slice(loader.as_bytes());
    } else {
        // SAFETY: our own process; the buffer is the DLL's. libproc takes
        // no buffer under PROC_PIDPATHINFO_SIZE (MAXPATHLEN, 1024) and
        // writes a path of less than that, NUL-terminated.
        let n = unsafe { proc_pidpath(getpid(), p.path.as_mut_ptr().cast(), p.path.len() as u32) };
        if n <= 0 {
            p.path[0] = 0;
        }
    }
    if answered { SUCCESS } else { UNSUCCESSFUL }
}

/// The calls, by number (`mangrove_metal::interpolator::code`).
const FUNCS: [unsafe extern "C" fn(*mut c_void) -> u32; CALLS as usize] =
    [supported, create, encode, release, signature];

/// Wine's table of this library's calls, by number.
#[unsafe(no_mangle)]
pub static __wine_unix_call_funcs: [unsafe extern "C" fn(*mut c_void) -> u32; CALLS as usize] =
    FUNCS;
