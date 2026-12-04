//! Shader model 5 bytecode (DXBC) to DXIL, for the Metal Shader Converter,
//! which reads only DXIL. Mangrove compiles its own helper shaders at run
//! time with `D3DCompile` for `cs_5_1`; D3DMetal takes those as they are.
//! Microsoft's DXBC converter (`dxilconv`, from DirectXShaderCompiler,
//! open source) ships inside the same D3DMetal.framework as the converter
//! (`libdxilconv.dylib`, x86-64), so it is loaded from there, or from
//! `MANGROVE_DXILCONV_DYLIB`.
//!
//! The converter is a COM object of DXC's non-Windows build. In the build
//! D3DMetal ships, `IDxbcConverter::Convert` follows `IUnknown`'s three
//! methods directly: no destructor slots between them, unlike newer DXC
//! (slot 5 faults, slot 3 converts; found with a dumped shader). Memory it
//! hands out is `malloc`'d (DXC's `CoTaskMemAlloc` off Windows).

use std::ffi::{CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

const RTLD_NOW: i32 = 2;

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn free(p: *mut c_void);
}

#[repr(C)]
struct Guid(u32, u16, u16, [u8; 8]);

/// `CLSID_DxbcConverter` and `IID_IDxbcConverter` (`DxbcConverter.h`).
const CLSID: Guid = Guid(
    0x4900_391e,
    0xb752,
    0x4edd,
    [0xa8, 0x85, 0x6f, 0xb7, 0x6e, 0x25, 0xad, 0xdb],
);
const IID: Guid = Guid(
    0x5f95_6ed5,
    0x78d1,
    0x4b15,
    [0x82, 0x47, 0xf7, 0x18, 0x76, 0x14, 0xa0, 0x41],
);

type Create = unsafe extern "C" fn(*const Guid, *const Guid, *mut *mut c_void) -> i32;
type Release = unsafe extern "C" fn(*mut c_void) -> u32;
type Convert = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    u32,
    *const u32,
    *mut *mut c_void,
    *mut u32,
    *mut *mut u32,
) -> i32;

/// `IUnknown`'s three methods, then `Convert`.
const RELEASE: usize = 2;
const CONVERT: usize = 3;

/// Whether `container` holds shader model 5 bytecode and no DXIL.
pub fn is_dxbc(container: &[u8]) -> bool {
    let word = |at: usize| -> Option<u32> {
        Some(u32::from_le_bytes(
            container.get(at..at + 4)?.try_into().ok()?,
        ))
    };
    if container.get(..4) != Some(b"DXBC") {
        return false;
    }
    let Some(parts) = word(28) else { return false };
    let (mut code, mut dxil) = (false, false);
    for i in 0..parts.min(64) as usize {
        let Some(offset) = word(32 + 4 * i) else {
            return false;
        };
        match container.get(offset as usize..offset as usize + 4) {
            Some(b"SHEX" | b"SHDR") => code = true,
            Some(b"DXIL") => dxil = true,
            _ => {}
        }
    }
    code && !dxil
}

/// The converter's `DxcCreateInstance`, loaded once.
fn create(beside: &Path) -> Result<Create, String> {
    static LOADED: OnceLock<Result<usize, String>> = OnceLock::new();
    let f = LOADED.get_or_init(|| {
        let path = std::env::var_os("MANGROVE_DXILCONV_DYLIB")
            .map(PathBuf::from)
            .unwrap_or_else(|| beside.with_file_name("libdxilconv.dylib"));
        let c = CString::new(path.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: a NUL-terminated path; the library stays loaded.
        let lib = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
        if lib.is_null() {
            return Err(format!("no DXBC converter at {}", path.display()));
        }
        // SAFETY: a loaded library and a NUL-terminated name.
        let f = unsafe { dlsym(lib, c"DxcCreateInstance".as_ptr()) };
        if f.is_null() {
            return Err("the DXBC converter has no DxcCreateInstance".into());
        }
        Ok(f as usize)
    });
    // SAFETY: DxcCreateInstance has this signature (dxcapi.h).
    f.clone()
        .map(|f| unsafe { std::mem::transmute::<usize, Create>(f) })
}

/// `container` (DXBC) as a DXIL container, converted by `dxilconv` found
/// beside the Metal Shader Converter at `beside`.
pub fn to_dxil(container: &[u8], beside: &Path) -> Result<Vec<u8>, String> {
    let create = create(beside)?;
    // SAFETY: DXC's COM calls with their signatures; every object and
    // buffer made here is released or freed here.
    unsafe {
        let mut conv: *mut c_void = std::ptr::null_mut();
        let hr = create(&CLSID, &IID, &mut conv);
        if hr < 0 || conv.is_null() {
            return Err(format!("no DXBC converter object ({hr:#x})"));
        }
        let vtable = *conv.cast::<*const usize>();
        let convert: Convert = std::mem::transmute::<usize, Convert>(*vtable.add(CONVERT));
        let release: Release = std::mem::transmute::<usize, Release>(*vtable.add(RELEASE));
        let mut out: *mut c_void = std::ptr::null_mut();
        let mut size = 0u32;
        let mut diag: *mut u32 = std::ptr::null_mut();
        let hr = convert(
            conv,
            container.as_ptr().cast(),
            container.len() as u32,
            std::ptr::null(),
            &mut out,
            &mut size,
            &mut diag,
        );
        let why = if diag.is_null() {
            String::new()
        } else {
            let mut s = String::new();
            let mut p = diag;
            while *p != 0 && s.len() < 400 {
                s.push(char::from_u32(*p).unwrap_or('?'));
                p = p.add(1);
            }
            free(diag.cast());
            s
        };
        release(conv);
        if hr < 0 || out.is_null() {
            if !out.is_null() {
                free(out);
            }
            return Err(format!(
                "the DXBC converter refused the shader ({hr:#x}) {why}"
            ));
        }
        let dxil = std::slice::from_raw_parts(out.cast::<u8>(), size as usize).to_vec();
        free(out);
        Ok(dxil)
    }
}

#[cfg(test)]
mod tests {
    /// A DXBC container at `MANGROVE_TEST_DXBC` converts with the DXBC
    /// converter beside the Metal Shader Converter at `MANGROVE_TEST_MSC`
    /// (both unset: nothing to check).
    #[test]
    fn converts_a_dumped_shader() {
        let Some(path) = std::env::var_os("MANGROVE_TEST_DXBC") else {
            return;
        };
        let bytes = std::fs::read(path).unwrap();
        assert!(super::is_dxbc(&bytes));
        let beside = std::path::PathBuf::from(std::env::var("MANGROVE_TEST_MSC").unwrap());
        let dxil = super::to_dxil(&bytes, &beside).unwrap();
        eprintln!("DXIL {} bytes, starts {:?}", dxil.len(), &dxil[..4]);
    }
}
