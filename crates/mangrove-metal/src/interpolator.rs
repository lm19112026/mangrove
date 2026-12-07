//! MetalFX's frame interpolator (`MTLFXFrameInterpolator`, macOS 26) for
//! Mangrove's Windows code under Wine: winemetal v0.80 has no export for it,
//! so a library pair of ours reaches it, as `mangrovemsc` reaches Apple's
//! shader converter, without changing the Wine install.
//!
//! - `mangrovefx.dll` (`crates/mangrovefx`): a Wine builtin DLL with one
//!   export, [`CALL`], that forwards to its unix library through Wine's unix
//!   call.
//! - `mangrovefx.so` (`crates/mangrovefx-unix`): the unix library, which sends
//!   MetalFX's messages. winemetal's handles are the Objective-C objects
//!   themselves, in the same process, so the device, command buffers,
//!   textures and fences our D3D12 holds cross as they are.
//!
//! Both live in a folder of their own (`tools/macos/build-mangrovefx.sh`,
//! `x86_64-windows/mangrovefx.dll` and `x86_64-unix/mangrovefx.so`) that
//! `WINEDLLPATH` names; Wine then loads the DLL as a builtin and finds its
//! unix library beside it. The calls and their parameters are below; both
//! sides lay them out alike (x86-64, natural alignment).

use crate::Handle;

/// The DLL's export: `NTSTATUS mangrove_fx_call(UINT code, void *params)`.
pub const CALL: &std::ffi::CStr = c"mangrove_fx_call";

/// The calls, by number (the unix library's `__wine_unix_call_funcs`).
pub mod code {
    /// [`super::Supported`].
    pub const SUPPORTED: u32 = 0;
    /// [`super::Create`].
    pub const CREATE: u32 = 1;
    /// [`super::Encode`].
    pub const ENCODE: u32 = 2;
    /// [`super::Release`].
    pub const RELEASE: u32 = 3;
    /// [`super::Signature`].
    pub const SIGNATURE: u32 = 4;
}

/// How many calls the unix library has. Wine does not bound a call's
/// number, so a newer call made into an older library would run whatever
/// follows its table: [`Supported::calls`] says how many it has.
pub const CALLS: u32 = 5;

/// Whether MetalFX has a frame interpolator for `device`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Supported {
    pub device: Handle,
    /// Out: 1 if it has.
    pub supported: u32,
    /// Out, whatever the device: [`CALLS`] of the unix library (0 from one
    /// older than [`code::SIGNATURE`]).
    pub calls: u32,
}

/// The process's code signature status flags, as
/// `csops(getpid(), CS_OPS_STATUS)` gives them, and the executable it runs
/// as (under Wine, Wine's loader), all out.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Signature {
    pub status: u32,
    /// 1 if `csops` answered.
    pub answered: u32,
    /// The executable to sign, NUL-terminated: Wine's installed loader
    /// (beside its `ntdll.so`), else the executable's own path
    /// (`proc_pidpath`, under CrossOver a link in a temporary folder);
    /// empty if neither is known.
    pub path: [u8; 1024],
}

impl Default for Signature {
    fn default() -> Self {
        Self {
            status: 0,
            answered: 0,
            path: [0; 1024],
        }
    }
}

/// What [`Client::code_signature`] reads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeSignature {
    /// `csops`'s status flags ([`CS_VALID`] among them when valid).
    pub status: u32,
    /// The executable the process runs as (empty if not known).
    pub executable: String,
}

/// `CS_VALID` (`<kern/cs_blobs.h>`): the process's code signature is valid.
/// Without it, macOS services that check their caller refuse it: the
/// Neural Engine refuses MetalFX's temporal scaler (Code=26).
pub const CS_VALID: u32 = 0x1;

/// A frame interpolator for these formats (`MTLPixelFormat`s; `ui_format` 0
/// for none) and sizes: `input` is the depth's and motion vectors', `output`
/// the pictures'.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Create {
    pub device: Handle,
    pub color_format: u32,
    pub output_format: u32,
    pub depth_format: u32,
    pub motion_format: u32,
    pub ui_format: u32,
    pub input: [u32; 2],
    pub output: [u32; 2],
    pub reserved: u32,
    /// Out: the interpolator (retained; [`Release`] it), 0 if MetalFX made
    /// none.
    pub interpolator: Handle,
    /// Out: the `MTLTextureUsage` each texture needs at least: colour,
    /// output, depth, motion, UI.
    pub usage: [u32; 5],
    pub reserved2: u32,
    /// Out: why not, NUL-terminated.
    pub error: [u8; 256],
}

impl Default for Create {
    fn default() -> Create {
        Create {
            device: 0,
            color_format: 0,
            output_format: 0,
            depth_format: 0,
            motion_format: 0,
            ui_format: 0,
            input: [0; 2],
            output: [0; 2],
            reserved: 0,
            interpolator: 0,
            usage: [0; 5],
            reserved2: 0,
            error: [0; 256],
        }
    }
}

impl Create {
    /// [`Create::error`] as text.
    pub fn why(&self) -> String {
        let end = self
            .error
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.error.len());
        String::from_utf8_lossy(&self.error[..end]).into_owned()
    }
}

/// One in-between picture, encoded into `command_buffer` (no encoder open),
/// waiting for `fence` (0: none) and updating it. The textures are the
/// formats and sizes the interpolator was made for; `ui` 0 for none.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Encode {
    pub interpolator: Handle,
    pub command_buffer: Handle,
    pub fence: Handle,
    pub color: Handle,
    pub previous: Handle,
    pub depth: Handle,
    pub motion: Handle,
    pub ui: Handle,
    pub output: Handle,
    /// What turns the motion vectors into pixels (to where the pixel was the
    /// frame before).
    pub motion_scale: [f32; 2],
    pub jitter: [f32; 2],
    /// Seconds between the two pictures.
    pub delta_time: f32,
    pub near: f32,
    pub far: f32,
    /// Vertical, in degrees.
    pub fov_degrees: f32,
    pub aspect: f32,
    pub reset: u32,
    pub depth_reversed: u32,
    pub ui_composited: u32,
}

/// Lets go of an interpolator.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct Release {
    pub object: Handle,
}

const _: () = {
    assert!(size_of::<Supported>() == 16);
    assert!(size_of::<Signature>() == 1032);
    assert!(size_of::<Create>() == 336);
    assert!(std::mem::offset_of!(Create, interpolator) == 48);
    assert!(std::mem::offset_of!(Create, error) == 80);
    assert!(size_of::<Encode>() == 120);
    assert!(std::mem::offset_of!(Encode, motion_scale) == 72);
    assert!(size_of::<Release>() == 8);
};

/// `mangrovefx.dll`'s call, loaded once (Windows side).
#[cfg(windows)]
pub struct Client {
    call: unsafe extern "system" fn(u32, *mut std::ffi::c_void) -> i32,
    /// [`Supported::calls`] of its unix library.
    calls: u32,
}

#[cfg(windows)]
impl Client {
    /// The DLL's call, or why not: it is not on `WINEDLLPATH`, or it has
    /// no unix library behind it.
    pub fn get() -> Result<&'static Client, String> {
        static LOADED: std::sync::OnceLock<Result<Client, String>> = std::sync::OnceLock::new();
        LOADED
            .get_or_init(Self::load)
            .as_ref()
            .map_err(Clone::clone)
    }

    fn load() -> Result<Client, String> {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
        // By its path in each folder of WINEDLLPATH (Wine loads a builtin by
        // name only where a placeholder of it is in system32), then by name.
        let folders = std::env::var("WINEDLLPATH").unwrap_or_default();
        let paths = folders
            .split(':')
            .filter(|f| !f.is_empty())
            .map(|f| {
                format!(
                    "Z:{}\\x86_64-windows\\mangrovefx.dll",
                    f.trim_end_matches('/').replace('/', "\\")
                )
            })
            .chain(["mangrovefx.dll".to_owned()]);
        let mut module = std::ptr::null_mut();
        for path in paths {
            let wide: Vec<u16> = path.encode_utf16().chain([0]).collect();
            // SAFETY: a NUL-terminated name; the DLL's DllMain does nothing.
            module = unsafe { LoadLibraryW(wide.as_ptr()) };
            if !module.is_null() {
                break;
            }
        }
        if module.is_null() {
            return Err(
                "mangrovefx.dll did not load (tools/macos/build-mangrovefx.sh, and WINEDLLPATH naming its folder)"
                    .into(),
            );
        }
        // SAFETY: a loaded module and a NUL-terminated name.
        let f = unsafe { GetProcAddress(module, CALL.as_ptr().cast()) }
            .ok_or("mangrovefx.dll has no mangrove_fx_call")?;
        let mut client = Client {
            // SAFETY: the export has this signature (`crates/mangrovefx`).
            call: unsafe {
                std::mem::transmute::<
                    unsafe extern "system" fn() -> isize,
                    unsafe extern "system" fn(u32, *mut std::ffi::c_void) -> i32,
                >(f)
            },
            calls: 0,
        };
        let mut probe = Supported::default();
        // SAFETY: a call whose parameters are ours; device 0 asks nothing.
        let status = unsafe { client.call(code::SUPPORTED, &mut probe) };
        if status == 0xC000_0135_u32 as i32 {
            return Err(
                "mangrovefx.dll has no unix library (mangrovefx.so beside it, in x86_64-unix)"
                    .into(),
            );
        }
        client.calls = probe.calls;
        Ok(client)
    }

    /// Makes call `code` with `params`; Wine's `NTSTATUS`.
    ///
    /// # Safety
    /// `params` is the parameter type of `code`, its handles live.
    pub unsafe fn call<T>(&self, code: u32, params: &mut T) -> i32 {
        // SAFETY: by the caller.
        unsafe { (self.call)(code, std::ptr::from_mut(params).cast()) }
    }

    /// This process's code signature status (`csops` with
    /// `CS_OPS_STATUS`; [`CS_VALID`] among the flags when it is valid) and
    /// the executable it runs as, or `None` when the unix library is older
    /// than the call or `csops` did not answer.
    pub fn code_signature(&self) -> Option<CodeSignature> {
        if self.calls <= code::SIGNATURE {
            return None;
        }
        let mut p = Signature::default();
        // SAFETY: a call whose parameters are ours.
        let status = unsafe { self.call(code::SIGNATURE, &mut p) };
        if status != 0 || p.answered != 1 {
            return None;
        }
        let end = p.path.iter().position(|&b| b == 0).unwrap_or(p.path.len());
        Some(CodeSignature {
            status: p.status,
            executable: String::from_utf8_lossy(&p.path[..end]).into_owned(),
        })
    }

    /// Whether MetalFX has a frame interpolator for `device`.
    pub fn supported(&self, device: Handle) -> bool {
        let mut p = Supported {
            device,
            ..Default::default()
        };
        // SAFETY: a live device.
        unsafe { self.call(code::SUPPORTED, &mut p) == 0 && p.supported == 1 }
    }

    /// Makes an interpolator for `c` (its outputs filled in).
    pub fn create(&self, c: &mut Create) -> Result<Handle, String> {
        // SAFETY: a live device in `c`.
        let status = unsafe { self.call(code::CREATE, c) };
        if status == 0 && c.interpolator != 0 {
            Ok(c.interpolator)
        } else {
            Err(format!("{} ({status:#x})", c.why()))
        }
    }

    /// Encodes one in-between picture.
    ///
    /// # Safety
    /// As [`Encode`] says.
    pub unsafe fn encode(&self, e: &mut Encode) -> i32 {
        // SAFETY: by the caller.
        unsafe { self.call(code::ENCODE, e) }
    }

    /// Lets go of `object`.
    pub fn release(&self, object: Handle) {
        let mut p = Release { object };
        // SAFETY: an interpolator of `create`'s, released once.
        unsafe { self.call(code::RELEASE, &mut p) };
    }
}

/// The signature call reads this process's real `csops` status and the
/// executable it runs as: under Wine, Wine's loader. Needs `mangrovefx` on
/// `WINEDLLPATH` (`tools/macos/build-mangrovefx.sh`); says so and does
/// nothing without it. Prints what it read, so a run under a signed and an
/// unsigned Wine shows both.
#[cfg(all(test, windows))]
mod signature_tests {
    use super::*;

    #[test]
    fn the_signature_call_reads_the_loader() {
        let client = match Client::get() {
            Ok(client) => client,
            Err(why) => {
                eprintln!("the_signature_call_reads_the_loader: {why}; nothing run");
                return;
            }
        };
        let signature = client
            .code_signature()
            .expect("csops answers for our own process");
        eprintln!(
            "the_signature_call_reads_the_loader: status {:#x} (CS_VALID {}), executable {}",
            signature.status,
            signature.status & CS_VALID != 0,
            signature.executable
        );
        assert!(
            signature.executable.ends_with("/lib/wine/x86_64-unix/wine"),
            "{signature:?}"
        );
        assert!(client.calls >= CALLS);
    }
}
