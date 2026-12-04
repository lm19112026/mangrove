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

use mangrove_metal::interpolator::{Create, Encode, Release, Supported};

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

/// Wine's table of this library's calls, by number
/// (`mangrove_metal::interpolator::code`).
#[unsafe(no_mangle)]
pub static __wine_unix_call_funcs: [unsafe extern "C" fn(*mut c_void) -> u32; 4] =
    [supported, create, encode, release];
