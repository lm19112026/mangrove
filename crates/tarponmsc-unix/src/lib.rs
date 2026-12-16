//! The Mac side of `tarponmsc` (#221, `docs/backend.md`): a Wine unix
//! library that runs Apple's Metal Shader Converter for Tarpon's Windows
//! code, and makes the Metal objects winemetal cannot (render pipelines with
//! vertex descriptors, `pipeline`). Wine loads it as `lib/wine/x86_64-unix/tarponmsc.so` beside the
//! builtin `tarponmsc.dll` (`crates/tarponmsc`), and the DLL's calls arrive
//! here through `__wine_unix_call_funcs`, on the calling thread, in the same
//! address space: pointers cross unchanged.
//!
//! The converter is the user's own copy (`tarpon_shader::msc`): the one
//! inside the D3DMetal.framework of the Wine this library sits in
//! (`lib/external/D3DMetal.framework/Versions/A/Resources`), or
//! `TARPON_MSC_DYLIB`.

#![cfg(target_os = "macos")]

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::PathBuf;
use std::sync::OnceLock;

use tarpon_shader::msc::{Converter, InputElement, Purpose};

#[macro_use]
mod objc;
mod archive;
#[cfg(test)]
mod clock_probe_tests;
mod debug;
mod dock_icon;
mod dxbc;
#[cfg(test)]
mod fault4_tests;
pub mod hud;
mod icb;
#[cfg(test)]
mod icb_tests;
mod mtl4;
#[cfg(test)]
mod mtl4_tests;
mod pipeline;
mod plain;
#[cfg(test)]
mod plain_tests;
pub mod protprobe;
#[cfg(test)]
mod protprobe_tests;
mod residency;
pub mod rt;
pub mod rt_call;
#[cfg(test)]
mod rt_candidate_tests;
pub mod rt_exact;
pub mod rt_gather;
#[cfg(test)]
mod rt_gather_tests;
#[cfg(test)]
mod rt_preencode_tests;
#[cfg(test)]
mod rt_not_inited_tests;
pub mod rt_gpubuild;
pub(crate) mod rt_journal;
pub(crate) mod rt_kmap;
#[cfg(test)]
mod rt_kmap_tests;
pub(crate) mod rt_residency;
#[cfg(test)]
mod rt_residency_tests;
#[cfg(test)]
mod rt_gpubuild_tests;
pub mod rt_leafmap;
pub(crate) mod rt_ops;
pub(crate) mod rt_size;
pub(crate) mod rt_split;
pub mod rt_stage;
pub mod rt_call_split;
#[cfg(test)]
mod rt_leafmap_tests;
pub mod rt_rehydrate;
#[cfg(test)]
mod rt_tests;
mod sizes;
mod source;
mod thread_cpu;
#[cfg(test)]
mod thread_cpu_tests;
mod tiles;
#[cfg(test)]
mod tiles_tests;

/// One conversion, as both sides lay it out (`tarponmsc::ConvertParams`).
#[repr(C)]
pub struct ConvertParams {
    /// In: the DXIL container.
    pub dxil: *const u8,
    pub dxil_size: u64,
    /// In: the entry point's name, NUL-terminated.
    pub entry: *const c_char,
    /// In: a `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`, or null.
    pub root_signature: *const c_void,
    /// Out: the converter's `IRShaderStage`.
    pub stage: u32,
    pub reserved: u32,
    /// Out: the Metal library, owned here until `release`.
    pub metallib: *mut u8,
    pub metallib_size: u64,
    /// Out: the reflection as JSON, NUL-terminated, owned here until `release`.
    pub reflection: *mut c_char,
    /// Out: why it failed, NUL-terminated.
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<ConvertParams>() == 320);

/// A conversion for what a pipeline needs of a stage, as both sides lay it
/// out (`tarpon_metal::ConvertExParams`): unix call 5, freed by call 6.
#[repr(C)]
pub struct ConvertExParams {
    pub base: ConvertParams,
    /// In: 0 for a stage of its own, 1 for the vertex shader before a
    /// geometry shader, 2 for the geometry shader, 3 for a pixel shader
    /// with dual-source blending (`Purpose`).
    pub purpose: u32,
    /// In: the geometry shader's input primitives (`IRInputTopology`).
    pub topology: u32,
    /// In: the vertex buffers' layout, for the vertex shader's stage-in.
    pub layout: *const LayoutElement,
    pub layout_count: u64,
    /// Out: the vertex shader's stage-in function as a Metal library, owned
    /// here until call 6.
    pub stage_in: *mut u8,
    pub stage_in_size: u64,
}

/// One vertex input: its semantic's name (NUL-terminated) and the rest.
#[repr(C)]
pub struct LayoutElement {
    pub name: *const c_char,
    pub element: InputElement,
}

const _: () = assert!(size_of::<ConvertExParams>() == 360);
const _: () = assert!(size_of::<LayoutElement>() == 32);

/// `STATUS_SUCCESS`, and the failure every refusal reports
/// (`STATUS_UNSUCCESSFUL`).
const OK: u32 = 0;
const FAILED: u32 = 0xC000_0001;

/// The converter, loaded once.
fn converter() -> &'static Result<Converter, String> {
    static LOADED: OnceLock<Result<Converter, String>> = OnceLock::new();
    LOADED.get_or_init(|| Converter::load(&converter_path()))
}

/// `TARPON_MSC_DYLIB`, else the converter inside the D3DMetal of the Wine
/// this library belongs to (`<wine>/lib/wine/x86_64-unix/tarponmsc.so` →
/// `<wine>/lib/external/...`).
fn converter_path() -> PathBuf {
    if let Some(path) = std::env::var_os("TARPON_MSC_DYLIB") {
        return path.into();
    }
    #[repr(C)]
    struct DlInfo {
        fname: *const c_char,
        fbase: *mut c_void,
        sname: *const c_char,
        saddr: *mut c_void,
    }
    unsafe extern "C" {
        fn dladdr(addr: *const c_void, info: *mut DlInfo) -> i32;
    }
    let mut info = DlInfo {
        fname: std::ptr::null(),
        fbase: std::ptr::null_mut(),
        sname: std::ptr::null(),
        saddr: std::ptr::null_mut(),
    };
    // SAFETY: an address of this library's code; `info` outlives the call.
    let found = unsafe { dladdr(converter_path as *const c_void, &mut info) } != 0;
    let here = if found && !info.fname.is_null() {
        // SAFETY: dladdr's file name is a NUL-terminated path.
        PathBuf::from(
            unsafe { CStr::from_ptr(info.fname) }
                .to_string_lossy()
                .into_owned(),
        )
    } else {
        PathBuf::new()
    };
    here.parent()
        .and_then(|unix| unix.parent())
        .and_then(|wine| wine.parent())
        .unwrap_or(std::path::Path::new("."))
        .join("external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib")
}

fn fail(p: &mut ConvertParams, why: &str) -> u32 {
    fail_with(&mut p.error, why)
}

/// Unix call 0: converts `params`.
unsafe extern "C" fn convert(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `ConvertParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<ConvertParams>() };
    // SAFETY: as above.
    match unsafe { convert_for(p, Purpose::None) } {
        Ok(_) => OK,
        Err(why) => fail(p, &why),
    }
}

/// Converts `p` for `purpose`, filling its outputs; the stage-in function
/// (a vertex shader before a geometry shader) is handed back.
///
/// # Safety
/// `p`'s inputs are valid for the call.
unsafe fn convert_for(p: &mut ConvertParams, purpose: Purpose) -> Result<Vec<u8>, String> {
    p.metallib = std::ptr::null_mut();
    p.metallib_size = 0;
    p.reflection = std::ptr::null_mut();
    let converter = match converter() {
        Ok(c) => c,
        Err(why) => return Err(format!("no Metal Shader Converter: {why}")),
    };
    if p.dxil.is_null() || p.entry.is_null() {
        return Err("no DXIL or no entry point".into());
    }
    // SAFETY: the caller's DXIL and entry point, valid for the call.
    let (dxil, entry) = unsafe {
        (
            std::slice::from_raw_parts(p.dxil, p.dxil_size as usize),
            CStr::from_ptr(p.entry).to_string_lossy().into_owned(),
        )
    };
    let input = dxil;
    // Shader model 5 bytecode goes through Microsoft's DXBC converter first.
    let dxbc_converted;
    let dxil = if dxbc::is_dxbc(dxil) {
        dxbc_converted = dxbc::to_dxil(dxil, &converter_path())?;
        &dxbc_converted[..]
    } else {
        dxil
    };
    // SAFETY: the caller's root signature description (or null), valid
    // for the call.
    let out = unsafe { converter.convert_for(dxil, &entry, p.root_signature, purpose) }?;
    dump(input, dxil, &out.reflection);
    p.stage = out.stage;
    let lib = out.metallib.into_boxed_slice();
    p.metallib_size = lib.len() as u64;
    p.metallib = Box::into_raw(lib).cast();
    p.reflection = CString::new(out.reflection).unwrap_or_default().into_raw();
    p.error[0] = 0;
    Ok(out.stage_in)
}

/// Unix call 5: converts `params` (a `ConvertExParams`) for what its
/// pipeline needs (a geometry shader, dual-source blending).
unsafe extern "C" fn convert_ex(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `ConvertExParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<ConvertExParams>() };
    p.stage_in = std::ptr::null_mut();
    p.stage_in_size = 0;
    let layout: Vec<(&CStr, InputElement)> = if p.layout.is_null() {
        Vec::new()
    } else {
        // SAFETY: the caller's elements and names, valid for the call.
        unsafe { std::slice::from_raw_parts(p.layout, p.layout_count as usize) }
            .iter()
            // SAFETY: as above.
            .map(|e| (unsafe { CStr::from_ptr(e.name) }, e.element))
            .collect()
    };
    let purpose = match p.purpose {
        0 => Purpose::None,
        1 => Purpose::Vertex {
            topology: p.topology,
            layout: &layout,
        },
        2 => Purpose::Geometry {
            topology: p.topology,
        },
        3 => Purpose::DualSourcePixel,
        _ => return fail(&mut p.base, "an unknown purpose"),
    };
    // SAFETY: the caller's inputs, valid for the call.
    match unsafe { convert_for(&mut p.base, purpose) } {
        Ok(stage_in) => {
            if !stage_in.is_empty() {
                let lib = stage_in.into_boxed_slice();
                p.stage_in_size = lib.len() as u64;
                p.stage_in = Box::into_raw(lib).cast();
            }
            OK
        }
        Err(why) => fail(&mut p.base, &why),
    }
}

/// Unix call 6: frees what call 5 handed out in `params`.
unsafe extern "C" fn release_ex(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes the `ConvertExParams` call 5 filled.
    let p = unsafe { &mut *args.cast::<ConvertExParams>() };
    if !p.stage_in.is_null() {
        let len = p.stage_in_size as usize;
        // SAFETY: made by `convert_ex` from a boxed slice of this length.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p.stage_in, len)) });
        p.stage_in = std::ptr::null_mut();
    }
    // SAFETY: its first part is the `ConvertParams` call 5 filled.
    unsafe { release((&raw mut p.base).cast()) }
}

/// With `TARPON_DUMP_SHADERS` naming a directory, writes each shader as
/// given (`N.in`), as converted to DXIL (`N.dxil`) and the converter's
/// reflection (`N.json`), for looking into a translation.
fn dump(input: &[u8], dxil: &[u8], reflection: &str) {
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let Some(dir) = std::env::var_os("TARPON_DUMP_SHADERS") else {
        return;
    };
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = PathBuf::from(dir);
    let _ = std::fs::write(dir.join(format!("{n}.in")), input);
    let _ = std::fs::write(dir.join(format!("{n}.dxil")), dxil);
    let _ = std::fs::write(dir.join(format!("{n}.json")), reflection);
}

/// Unix call 1: frees what call 0 handed out in `params`.
unsafe extern "C" fn release(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes the `ConvertParams` call 0 filled.
    let p = unsafe { &mut *args.cast::<ConvertParams>() };
    if !p.metallib.is_null() {
        let len = p.metallib_size as usize;
        // SAFETY: made by `convert` from a boxed slice of this length.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(p.metallib, len)) });
        p.metallib = std::ptr::null_mut();
    }
    if !p.reflection.is_null() {
        // SAFETY: made by `convert` with `CString::into_raw`.
        drop(unsafe { CString::from_raw(p.reflection) });
        p.reflection = std::ptr::null_mut();
    }
    OK
}

/// Unix call 2: makes the render pipeline `params` describes.
unsafe extern "C" fn render_pipeline(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `PipelineParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<pipeline::PipelineParams>() };
    // SAFETY: as above.
    if unsafe { render_pipeline_with(p, None) }.is_some() {
        OK
    } else {
        FAILED
    }
}

/// Makes the render pipeline `p` describes, with `archive` if given
/// (`archive::pipeline`): whether it came from the archive, or `None` with
/// why not in `p.error`.
///
/// # Safety
/// `p`'s Metal objects are live for the call.
unsafe fn render_pipeline_with(
    p: &mut pipeline::PipelineParams,
    archive: Option<&archive::Archive>,
) -> Option<bool> {
    p.pso = 0;
    if p.device == 0 || (p.vertex == 0 && p.kind != 2) {
        fail_with(&mut p.error, "no device or no vertex (mesh) function");
        return None;
    }
    // SAFETY: the caller's Metal objects, live for the call.
    match unsafe { pipeline::make(p, archive) } {
        Ok(hit) => {
            p.error[0] = 0;
            Some(hit)
        }
        Err(why) => {
            fail_with(&mut p.error, &why);
            None
        }
    }
}

fn fail_with(error: &mut [u8; 256], why: &str) -> u32 {
    let n = why.len().min(error.len() - 1);
    error[..n].copy_from_slice(&why.as_bytes()[..n]);
    error[n] = 0;
    FAILED
}

/// Unix call 3: applies a batch of changes to a queue's residency set.
unsafe extern "C" fn residency(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `ResidencyParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<residency::ResidencyParams>() };
    if p.device == 0 || p.queue == 0 {
        return fail_with(&mut p.error, "no device or queue");
    }
    // SAFETY: the caller's Metal objects and arrays, live for the call.
    match unsafe { residency::apply(p) } {
        Ok(()) => {
            p.error[0] = 0;
            OK
        }
        Err(why) => fail_with(&mut p.error, &why),
    }
}

/// Unix call 4: command buffers that record encoder status, labels, debug
/// groups and reports of failed command buffers (`debug`).
unsafe extern "C" fn debug(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `DebugParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<debug::DebugParams>() };
    // SAFETY: the caller's objects and strings, live for the call.
    match unsafe { debug::run(p) } {
        Ok(()) => OK,
        Err(_) => FAILED,
    }
}

/// Unix call 7: the size and alignment Metal gives a resource in a heap.
unsafe extern "C" fn size_and_align(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `SizeParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<sizes::SizeParams>() };
    if p.device == 0 {
        return fail_with(&mut p.error, "no device");
    }
    // SAFETY: the caller's live device.
    match unsafe { sizes::size_and_align(p) } {
        Ok(()) => {
            p.error[0] = 0;
            OK
        }
        Err(why) => fail_with(&mut p.error, &why),
    }
}

/// Unix call 18: a texture made without GPU-optimized contents (`plain`).
unsafe extern "C" fn plain_texture(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `PlainTextureParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<plain::PlainTextureParams>() };
    if p.device == 0 {
        return fail_with(&mut p.error, "no device");
    }
    // SAFETY: the caller's live device.
    match unsafe { plain::create(p) } {
        Ok(()) => {
            p.error[0] = 0;
            OK
        }
        Err(why) => fail_with(&mut p.error, &why),
    }
}

/// Unix call 8: a Metal library compiled from its source (`source`).
unsafe extern "C" fn library_from_source(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `SourceParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<source::SourceParams>() };
    p.library = 0;
    if p.device == 0 || p.source.is_null() {
        return fail_with(&mut p.error, "no device or no source");
    }
    // SAFETY: the caller's live device and NUL-terminated source.
    match unsafe { source::compile(p) } {
        Ok(()) => {
            p.error[0] = 0;
            OK
        }
        Err(why) => fail_with(&mut p.error, &why),
    }
}

/// Unix call 11: Metal 4 placement heaps, placement sparse buffers and
/// their mappings (`tiles`).
unsafe extern "C" fn tiles(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `TilesParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<tiles::TilesParams>() };
    // SAFETY: the caller's Metal objects and arrays, live for the call.
    match unsafe { tiles::run(p) } {
        Ok(()) => {
            p.error[0] = 0;
            OK
        }
        Err(why) => fail_with(&mut p.error, &why),
    }
}

/// Unix call 12: Metal 4 command encoding for the title's compute and copy
/// work (`mtl4`, D6).
unsafe extern "C" fn mtl4(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes an `Mtl4Params` it owns for the call.
    let p = unsafe { &mut *args.cast::<mtl4::Mtl4Params>() };
    // SAFETY: the caller's Metal objects and command chain, live for the
    // call.
    match unsafe { mtl4::run(p) } {
        Ok(()) => {
            p.error[0] = 0;
            OK
        }
        Err(why) => fail_with(&mut p.error, &why),
    }
}

/// Unix call 13: indirect command buffers for `ExecuteIndirect`'s dispatches
/// (`icb`, D8).
unsafe extern "C" fn icb_call(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes an `IcbParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<icb::IcbParams>() };
    // SAFETY: the caller's Metal objects, live for the call.
    match unsafe { icb::run(p) } {
        Ok(()) => {
            p.error[0] = 0;
            OK
        }
        Err(why) => fail_with(&mut p.error, &why),
    }
}

/// Unix call 15: per-thread CPU times for the thread census
/// (`thread_cpu`).
unsafe extern "C" fn thread_cpu_call(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `ThreadCpuParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<thread_cpu::ThreadCpuParams>() };
    // SAFETY: the caller's thread array, live for the call.
    match unsafe { thread_cpu::run(p) } {
        Ok(()) => {
            p.error[0] = 0;
            OK
        }
        Err(why) => fail_with(&mut p.error, &why),
    }
}

/// Unix call 16: the native HUD (`hud`): attaches the panel over the swap
/// chain's window, updates it, takes it down.
unsafe extern "C" fn hud_call(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `HudParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<hud::HudParams>() };
    // SAFETY: the caller's stats, live for the call.
    match unsafe { hud::run(p) } {
        Ok(()) => {
            p.error[0] = 0;
            OK
        }
        Err(why) => fail_with(&mut p.error, &why),
    }
}

/// The pipeline archive's call numbers ([`archive::call`],
/// [`archive::pipeline`]).
pub const ARCHIVE_CALLS: [usize; 2] = [9, 10];

/// The tiles call's number ([`tiles`]).
pub const TILES_CALL: usize = 11;

/// The Metal 4 encoding call's number ([`mtl4`]).
pub const MTL4_CALL: usize = 12;

/// The indirect command buffer call's number ([`icb_call`]).
pub const ICB_CALL: usize = 13;

/// The env mirror call's number ([`archive::set_env`]).
pub const SET_ENV_CALL: usize = 14;

/// The thread CPU call's number ([`thread_cpu_call`]).
pub const THREAD_CPU_CALL: usize = 15;

/// The native HUD call's number ([`hud_call`]).
pub const HUD_CALL: usize = 16;

/// The ray-tracing call's number ([`rt_call`]).
pub const RT_CALL: usize = 17;

/// Unix call 17: ray tracing on Metal's acceleration structures
/// (`rt_call`).
unsafe extern "C" fn rt_unix_call(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes an `RtParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<rt_call::RtParams>() };
    // SAFETY: the caller's arrays, live for the call.
    match unsafe { rt_call::run(p) } {
        Ok(()) => {
            p.error[0] = 0;
            OK
        }
        Err(why) => fail_with(&mut p.error, &why),
    }
}

/// The plain texture call's number ([`plain_texture`]).
pub const PLAIN_TEXTURE_CALL: usize = 18;

/// The protect probe's call number ([`protprobe_call`]).
pub const PROTPROBE_CALL: usize = 19;

/// Unix call 19: the protect probe (`protprobe`, `TARPON_PROTECT_PROBE=2`).
unsafe extern "C" fn protprobe_call(args: *mut c_void) -> u32 {
    // SAFETY: the DLL passes a `ProbeParams` it owns for the call.
    let p = unsafe { &mut *args.cast::<protprobe::ProbeParams>() };
    // SAFETY: the caller's block, live for the call.
    match unsafe { protprobe::run(p) } {
        Ok(()) => {
            p.error[0] = 0;
            OK
        }
        Err(why) => fail_with(&mut p.error, &why),
    }
}

/// Wine's table of this library's calls, by number.
#[unsafe(no_mangle)]
pub static __wine_unix_call_funcs: [unsafe extern "C" fn(*mut c_void) -> u32; 20] = [
    convert,
    release,
    render_pipeline,
    residency,
    debug,
    convert_ex,
    release_ex,
    size_and_align,
    library_from_source,
    archive::call,
    archive::pipeline,
    tiles,
    mtl4,
    icb_call,
    archive::set_env,
    thread_cpu_call,
    hud_call,
    rt_unix_call,
    plain_texture,
    protprobe_call,
];

const _: () = assert!(ARCHIVE_CALLS[1] + 1 == TILES_CALL);
const _: () = assert!(TILES_CALL + 1 == MTL4_CALL);
const _: () = assert!(MTL4_CALL + 1 == ICB_CALL);
const _: () = assert!(ICB_CALL + 1 == SET_ENV_CALL);
const _: () = assert!(SET_ENV_CALL + 1 == THREAD_CPU_CALL);
const _: () = assert!(THREAD_CPU_CALL + 1 == HUD_CALL);
const _: () = assert!(HUD_CALL + 1 == RT_CALL);
const _: () = assert!(RT_CALL + 1 == PLAIN_TEXTURE_CALL);
const _: () = assert!(PLAIN_TEXTURE_CALL + 1 == PROTPROBE_CALL);
const _: () = assert!(PROTPROBE_CALL + 1 == __wine_unix_call_funcs.len());
