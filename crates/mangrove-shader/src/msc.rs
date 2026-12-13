//! Apple's Metal Shader Converter (`libmetalirconverter`): DXIL as the
//! translator emits it, to a Metal library and its reflection, for the Metal
//! host (#221, `docs/backend.md`, step 4).
//!
//! The library is Apple's and is never part of this repository: it is loaded
//! at run time from the user's own copy, the one inside the D3DMetal.framework
//! that `setup.sh` takes from the Game Porting Toolkit
//! (`target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources`),
//! or from `MANGROVE_MSC_DYLIB`. That copy is built for x86-64 only, so what
//! uses it is built for `x86_64-apple-darwin` and runs under Rosetta, outside
//! Wine: a Mac process, not a Windows one.
//!
//! Only calls whose arguments are opaque handles, byte buffers and strings
//! are used, so no struct of Apple's header is mirrored here: the shader's
//! stage comes from the converter itself, and the layout of its arguments
//! from the reflection's JSON.

use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};

unsafe extern "C" {
    fn dlopen(path: *const c_char, mode: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

const RTLD_NOW: i32 = 2;
/// `IRBytecodeOwnershipNone`: the converter reads the caller's bytes.
const OWNERSHIP_NONE: u32 = 0;

type Opaque = *mut c_void;

mod target;
use target::version_text;
pub use target::{
    Target, Verdict, check_mode, compare, tag as target_tag, wanted as wanted_target,
};

/// The converter's functions used here, as `metal_irconverter.h` declares them.
#[allow(non_snake_case)]
struct Fns {
    IRCompilerCreate: unsafe extern "C" fn() -> Opaque,
    IRCompilerDestroy: unsafe extern "C" fn(Opaque),
    IRObjectCreateFromDXIL: unsafe extern "C" fn(*const u8, usize, u32) -> Opaque,
    IRCompilerAllocCompileAndLink:
        unsafe extern "C" fn(Opaque, *const c_char, Opaque, *mut Opaque) -> Opaque,
    IRObjectGetMetalIRShaderStage: unsafe extern "C" fn(Opaque) -> u32,
    IRObjectDestroy: unsafe extern "C" fn(Opaque),
    IRMetalLibBinaryCreate: unsafe extern "C" fn() -> Opaque,
    IRMetalLibBinaryDestroy: unsafe extern "C" fn(Opaque),
    IRObjectGetMetalLibBinary: unsafe extern "C" fn(Opaque, u32, Opaque) -> bool,
    IRMetalLibGetBytecodeSize: unsafe extern "C" fn(Opaque) -> usize,
    IRMetalLibGetBytecode: unsafe extern "C" fn(Opaque, *mut u8) -> usize,
    IRShaderReflectionCreate: unsafe extern "C" fn() -> Opaque,
    IRShaderReflectionDestroy: unsafe extern "C" fn(Opaque),
    IRObjectGetReflection: unsafe extern "C" fn(Opaque, u32, Opaque) -> bool,
    IRShaderReflectionCopyJSONString: unsafe extern "C" fn(Opaque) -> *const c_char,
    IRShaderReflectionReleaseString: unsafe extern "C" fn(*const c_char),
    IRErrorGetCode: unsafe extern "C" fn(Opaque) -> u32,
    IRErrorDestroy: unsafe extern "C" fn(Opaque),
    IRRootSignatureCreateFromDescriptor: unsafe extern "C" fn(*const c_void, *mut Opaque) -> Opaque,
    IRRootSignatureDestroy: unsafe extern "C" fn(Opaque),
    IRCompilerSetGlobalRootSignature: unsafe extern "C" fn(Opaque, Opaque),
    IRCompilerSetCompatibilityFlags: unsafe extern "C" fn(Opaque, u32),
    /// Geometry emulation, which older converters may lack.
    emulation: Option<EmulationFns>,
    /// `IRCompilerSetDualSourceBlendingConfiguration`, likewise.
    IRCompilerSetDualSourceBlendingConfiguration: Option<unsafe extern "C" fn(Opaque, u32)>,
    /// `IRCompilerSupportUnAlignedTypedBuffers(IRCompiler*, bool)`, a C++
    /// function the converter exports without a header (D3DMetal's own
    /// conversions use it), likewise.
    support_unaligned_typed_buffers: Option<unsafe extern "C" fn(Opaque, bool)>,
    /// `IRCompilerSetMinimumGPUFamily(IRCompiler*, IRGPUFamily)`: what GPU
    /// the code is generated for ([`Target`]), likewise optional.
    IRCompilerSetMinimumGPUFamily: Option<unsafe extern "C" fn(Opaque, u32)>,
    /// `IRCompilerSetMinimumDeploymentTarget(IRCompiler*, IROperatingSystem,
    /// const char*)`, likewise.
    IRCompilerSetMinimumDeploymentTarget: Option<unsafe extern "C" fn(Opaque, u32, *const c_char)>,
}

/// The converter's functions for geometry shaders, run as Metal's object and
/// mesh stages (`metal_irconverter.h`, "Geometry and Tessellation
/// emulation").
#[allow(non_snake_case)]
struct EmulationFns {
    IRCompilerEnableGeometryAndTessellationEmulation: unsafe extern "C" fn(Opaque, bool),
    IRCompilerSetInputTopology: unsafe extern "C" fn(Opaque, u32),
    IRCompilerSetStageInGenerationMode: unsafe extern "C" fn(Opaque, u32),
    IRMetalLibSynthesizeStageInFunction:
        unsafe extern "C" fn(Opaque, Opaque, *const c_void, Opaque) -> bool,
}

/// `IRShaderStage`s used here.
pub const STAGE_VERTEX: u32 = 1;
pub const STAGE_GEOMETRY: u32 = 7;

/// `IROperatingSystem_macOS`.
const OS_MACOS: u32 = 0;

/// `IRStageInCodeGenerationModeUseSeparateStageInFunction`.
const SEPARATE_STAGE_IN: u32 = 1;
/// `IRDualSourceBlendingConfigurationForceEnabled`.
const DUAL_SOURCE_ENABLED: u32 = 1;

/// What a stage is converted for ([`Converter::convert_for`]).
#[derive(Clone, Copy, Debug)]
pub enum Purpose<'a> {
    /// A pixel shader of a pipeline that blends with its second output
    /// (D3D12's `SRC1_*` factors): `SV_Target1` becomes Metal's
    /// `[[color(0), index(1)]]`.
    DualSourcePixel,
    /// A stage of its own.
    None,
    /// The vertex shader of a pipeline with a geometry shader whose input
    /// primitives are `topology` (`IRInputTopology`: points 1, lines 2,
    /// triangles 3). It runs as the object stage of a Metal mesh pipeline
    /// and reads its inputs through a stage-in function made from `layout`
    /// ([`Converted::stage_in`]), which takes the vertex buffers from an
    /// `IRRuntimeVertexBuffers` table rather than Metal's vertex fetch.
    Vertex {
        topology: u32,
        layout: &'a [(&'a CStr, InputElement)],
    },
    /// A geometry shader of input primitives `topology`, run as the mesh
    /// stage after such a vertex shader.
    Geometry { topology: u32 },
}

/// One vertex input of a stage-in function: `IRInputElementDescriptor1`
/// (D3D12's `D3D12_INPUT_ELEMENT_DESC` without the semantic's name, its
/// offset resolved), field for field.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InputElement {
    pub semantic_index: u32,
    /// `IRFormat`, which is `DXGI_FORMAT`.
    pub format: u32,
    pub slot: u32,
    pub offset: u32,
    /// `IRInputClassification`: 0 per vertex, 1 per instance.
    pub class: u32,
    pub step_rate: u32,
}

/// `IRVersionedInputLayoutDescriptor` of version 1 (`IRInputLayoutDescriptor1`).
#[repr(C)]
struct InputLayout {
    version: u32,
    names: [*const c_char; 31],
    elements: [InputElement; 31],
    count: u32,
}

const _: () = assert!(size_of::<InputLayout>() == 1008);

/// `IRCompatibilityFlags` every conversion asks for, to behave as D3D12
/// does: reads out of bounds give zeros (`BoundsCheck`), minimum-LOD clamps
/// and sampler LOD biases apply, NaN and infinity are not optimised away
/// (`sin(NaN)` is NaN, not 0), and group memory stays coherent between the
/// threads of a group.
const COMPATIBILITY: u32 = 1 | (1 << 2) | (1 << 3) | (1 << 9) | (1 << 10);

/// Whether the bounds check stays in for the shader `dxil`
/// (`MANGROVE_IR_BOUNDS_CHECK=0` leaves it out of every shader;
/// `MANGROVE_IR_BOUNDS_CHECK_OFF=<digest>,<digest>…` out of the listed
/// ones only; D2 step 3's converter check, the plan's "further
/// approaches"): the converter's per-read clamping goes, and a read past a
/// buffer's or texture's end reads what is there instead of zero. A null
/// view reads zero only through that check, so no shader proves its reads
/// in bounds on its own: a constant index into a view of unknown size
/// proves nothing, and the sizes are the host's, bound at run time. The
/// decision is therefore per named shader, made by the tester who ran the
/// program on its recorded inputs with the check out and found every
/// output bit-identical, and the default leaves every check in.
fn bounds_check(dxil: &[u8]) -> bool {
    bounds_check_from(
        dxil,
        std::env::var("MANGROVE_IR_BOUNDS_CHECK").ok().as_deref(),
        std::env::var("MANGROVE_IR_BOUNDS_CHECK_OFF")
            .ok()
            .as_deref(),
    )
}

/// The private-data part (`PRIV`) of a container whose program proves its
/// reads of buffer views in bounds itself (`emit::BoundsProof`,
/// `lower::bounds`): it runs without the converter's checks.
pub(crate) use crate::emit::BOUNDS_PROVEN;

/// Whether `dxil` is a container with the [`BOUNDS_PROVEN`] part.
fn proven_in_bounds(dxil: &[u8]) -> bool {
    crate::dxbc::Container::parse(dxil)
        .ok()
        .and_then(|c| {
            c.part(crate::dxbc::FourCC(*b"PRIV"))
                .map(|p| p.data == BOUNDS_PROVEN)
        })
        .unwrap_or(false)
}

/// The first 8 bytes of a DXIL container's digest, in hex: the name the
/// profile lines and the dumps give a program (`cs 6ac953aa2863ac89`).
fn digest(dxil: &[u8]) -> String {
    dxil.get(4..12)
        .unwrap_or_default()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// [`bounds_check`] over the two switches' values: `all` is
/// `MANGROVE_IR_BOUNDS_CHECK` (only `0` takes every check out), `listed`
/// is `MANGROVE_IR_BOUNDS_CHECK_OFF`, a list of digests (hex, separated by
/// commas or spaces, `cs ` and `0x` prefixes allowed, case ignored); a
/// shader is left without the check only if its digest is in the list.
fn bounds_check_from(dxil: &[u8], all: Option<&str>, listed: Option<&str>) -> bool {
    if all == Some("0") || proven_in_bounds(dxil) {
        return false;
    }
    let Some(listed) = listed else {
        return true;
    };
    let mine = digest(dxil);
    if mine.is_empty() {
        return true;
    }
    !listed
        .split(|c: char| c == ',' || c.is_whitespace())
        .map(|name| {
            name.trim_start_matches("cs")
                .trim_start_matches("0x")
                .to_ascii_lowercase()
        })
        .any(|name| name == mine)
}

/// The flags [`bounds_check`] says: every D3D12 compatibility bit above,
/// and the bounds check out where it is off.
/// Offline measurement only (`examples/rootconvert`, never the game): the
/// `IRCompatibilityFlags` every conversion asks for instead of
/// [`COMPATIBILITY`]; `u32::MAX` keeps them.
pub static COMPATIBILITY_OVERRIDE: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(u32::MAX);

fn compatibility(bounds_check: bool) -> u32 {
    let mut flags = match COMPATIBILITY_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        u32::MAX => COMPATIBILITY,
        o => o,
    };
    if !bounds_check {
        flags &= !1;
    }
    flags
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bounds check comes out where the switch says, and only that
    /// bit: the LOD clamps, the NaN and the group memory stay.
    #[test]
    fn the_bounds_check_comes_out_where_the_switch_says() {
        let full = compatibility(true);
        assert_eq!(full, COMPATIBILITY);
        assert_eq!(full & 1, 1, "the bounds check reads out of bounds as zero");
        let lean = compatibility(false);
        assert_eq!(lean & 1, 0, "the check is out");
        assert_eq!(lean, full & !1, "and only that bit");
        assert_eq!(lean & !COMPATIBILITY, 0, "no other bit comes in");
    }

    /// A container with the digest `0x11 0x22 … 0x88` at bytes 4 to 12.
    fn container() -> Vec<u8> {
        let mut dxil = b"DXBC".to_vec();
        dxil.extend_from_slice(&[0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88]);
        dxil.extend_from_slice(&[0; 8]);
        dxil
    }

    /// The default keeps every check; `=0` takes every one out; the list
    /// takes out the listed shaders' only, by digest, however written.
    #[test]
    fn the_bounds_check_goes_per_listed_shader_only() {
        let this = container();
        let mut other = container();
        other[4] = 0x12;
        assert_eq!(digest(&this), "1122334455667788");
        // Unset: in everywhere.
        assert!(bounds_check_from(&this, None, None));
        assert!(bounds_check_from(&other, Some("1"), None));
        // Everywhere out.
        assert!(!bounds_check_from(&this, Some("0"), None));
        assert!(!bounds_check_from(&other, Some("0"), Some("")));
        // Listed: out for that digest only.
        let list = Some("0000000000000000, cs 1122334455667788");
        assert!(!bounds_check_from(&this, None, list));
        assert!(bounds_check_from(&other, None, list));
        // Spellings: a prefix, upper case, spaces and commas.
        for spelled in [
            "1122334455667788",
            "cs1122334455667788",
            "0x1122334455667788",
            "1122334455667788 aa,bb",
        ] {
            assert!(!bounds_check_from(&this, None, Some(spelled)), "{spelled}");
        }
        // A digest that only starts like it is another shader.
        assert!(bounds_check_from(&this, None, Some("11223344")));
        assert!(bounds_check_from(&this, None, Some("")));
        // No container, no digest: nothing to name, the check stays.
        assert!(bounds_check_from(b"x", None, Some("")));
    }
}

/// The converter, loaded.
pub struct Converter {
    fns: Fns,
}

/// What a conversion gives: the Metal stage the converter names (its
/// `IRShaderStage`), the Metal library's bytes, and the reflection as JSON
/// (entry point, thread group size, the top-level argument buffer's layout).
#[derive(Debug)]
pub struct Converted {
    pub stage: u32,
    pub metallib: Vec<u8>,
    pub reflection: String,
    /// A vertex shader's stage-in function as a Metal library
    /// ([`Purpose::Vertex`]); empty otherwise.
    pub stage_in: Vec<u8>,
}

impl Converter {
    /// Where the user's copy of the converter is: `MANGROVE_MSC_DYLIB`, else
    /// the one inside the Wine that `setup.sh` built in this checkout.
    pub fn default_path() -> PathBuf {
        std::env::var_os("MANGROVE_MSC_DYLIB").map(PathBuf::from).unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/wine-cx/lib/external/D3DMetal.framework/Versions/A/Resources/libmetalirconverter.dylib")
        })
    }

    /// Loads the converter at `path`.
    // Each `f!` transmutes to the type of the field it fills, which states
    // the function's C signature.
    #[allow(clippy::missing_transmute_annotations)]
    pub fn load(path: &Path) -> Result<Converter, String> {
        let c_path =
            CString::new(path.as_os_str().as_encoded_bytes()).map_err(|e| e.to_string())?;
        // SAFETY: a NUL-terminated path; loading runs the library's
        // initialisers, which only set the converter up.
        let lib = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
        if lib.is_null() {
            // SAFETY: dlerror's string is valid until the next dl call.
            let why = unsafe { CStr::from_ptr(dlerror()) }
                .to_string_lossy()
                .into_owned();
            return Err(format!("{}: {why}", path.display()));
        }
        macro_rules! f {
            ($name:ident) => {{
                let name = concat!(stringify!($name), "\0").as_ptr().cast();
                // SAFETY: a library we loaded and a NUL-terminated name.
                let p = unsafe { dlsym(lib, name) };
                if p.is_null() {
                    return Err(concat!("the converter has no ", stringify!($name)).into());
                }
                // SAFETY: the symbol has the C signature the field declares
                // (metal_irconverter.h).
                unsafe { std::mem::transmute::<*mut c_void, _>(p) }
            }};
        }
        Ok(Converter {
            fns: Fns {
                IRCompilerCreate: f!(IRCompilerCreate),
                IRCompilerDestroy: f!(IRCompilerDestroy),
                IRObjectCreateFromDXIL: f!(IRObjectCreateFromDXIL),
                IRCompilerAllocCompileAndLink: f!(IRCompilerAllocCompileAndLink),
                IRObjectGetMetalIRShaderStage: f!(IRObjectGetMetalIRShaderStage),
                IRObjectDestroy: f!(IRObjectDestroy),
                IRMetalLibBinaryCreate: f!(IRMetalLibBinaryCreate),
                IRMetalLibBinaryDestroy: f!(IRMetalLibBinaryDestroy),
                IRObjectGetMetalLibBinary: f!(IRObjectGetMetalLibBinary),
                IRMetalLibGetBytecodeSize: f!(IRMetalLibGetBytecodeSize),
                IRMetalLibGetBytecode: f!(IRMetalLibGetBytecode),
                IRShaderReflectionCreate: f!(IRShaderReflectionCreate),
                IRShaderReflectionDestroy: f!(IRShaderReflectionDestroy),
                IRObjectGetReflection: f!(IRObjectGetReflection),
                IRShaderReflectionCopyJSONString: f!(IRShaderReflectionCopyJSONString),
                IRShaderReflectionReleaseString: f!(IRShaderReflectionReleaseString),
                IRErrorGetCode: f!(IRErrorGetCode),
                IRErrorDestroy: f!(IRErrorDestroy),
                IRRootSignatureCreateFromDescriptor: f!(IRRootSignatureCreateFromDescriptor),
                IRRootSignatureDestroy: f!(IRRootSignatureDestroy),
                IRCompilerSetGlobalRootSignature: f!(IRCompilerSetGlobalRootSignature),
                IRCompilerSetCompatibilityFlags: f!(IRCompilerSetCompatibilityFlags),
                IRCompilerSetDualSourceBlendingConfiguration: {
                    let name = c"IRCompilerSetDualSourceBlendingConfiguration";
                    // SAFETY: a library we loaded and a NUL-terminated name.
                    let p = unsafe { dlsym(lib, name.as_ptr()) };
                    // SAFETY: the symbol has this C signature (metal_irconverter.h).
                    (!p.is_null()).then(|| unsafe {
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Opaque, u32)>(p)
                    })
                },
                support_unaligned_typed_buffers: {
                    let name = c"_Z38IRCompilerSupportUnAlignedTypedBuffersP10IRCompilerb";
                    // SAFETY: a library we loaded and a NUL-terminated name.
                    let p = unsafe { dlsym(lib, name.as_ptr()) };
                    // SAFETY: the symbol is `void (IRCompiler*, bool)`, which
                    // the C calling convention passes as this signature does.
                    (!p.is_null()).then(|| unsafe {
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Opaque, bool)>(p)
                    })
                },
                IRCompilerSetMinimumGPUFamily: {
                    let name = c"IRCompilerSetMinimumGPUFamily";
                    // SAFETY: a library we loaded and a NUL-terminated name.
                    let p = unsafe { dlsym(lib, name.as_ptr()) };
                    // SAFETY: the symbol has this C signature (metal_irconverter.h).
                    (!p.is_null()).then(|| unsafe {
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn(Opaque, u32)>(p)
                    })
                },
                IRCompilerSetMinimumDeploymentTarget: {
                    let name = c"IRCompilerSetMinimumDeploymentTarget";
                    // SAFETY: a library we loaded and a NUL-terminated name.
                    let p = unsafe { dlsym(lib, name.as_ptr()) };
                    // SAFETY: the symbol has this C signature (metal_irconverter.h).
                    (!p.is_null()).then(|| unsafe {
                        std::mem::transmute::<
                            *mut c_void,
                            unsafe extern "C" fn(Opaque, u32, *const c_char),
                        >(p)
                    })
                },
                emulation: (|| {
                    Ok::<_, String>(EmulationFns {
                        IRCompilerEnableGeometryAndTessellationEmulation: f!(
                            IRCompilerEnableGeometryAndTessellationEmulation
                        ),
                        IRCompilerSetInputTopology: f!(IRCompilerSetInputTopology),
                        IRCompilerSetStageInGenerationMode: f!(IRCompilerSetStageInGenerationMode),
                        IRMetalLibSynthesizeStageInFunction: f!(
                            IRMetalLibSynthesizeStageInFunction
                        ),
                    })
                })()
                .ok(),
            },
        })
    }

    /// The Metal library and reflection for the DXIL container `dxil`, whose
    /// entry point is `entry`, laid out as the converter chooses.
    pub fn convert(&self, dxil: &[u8], entry: &str) -> Result<Converted, String> {
        // SAFETY: no root signature.
        unsafe { self.convert_with(dxil, entry, std::ptr::null()) }
    }

    /// As [`Converter::convert`], with the arguments laid out as the root
    /// signature `root_signature` says: a `D3D12_VERSIONED_ROOT_SIGNATURE_DESC`,
    /// whose layout the converter's `IRVersionedRootSignatureDescriptor`
    /// shares field for field, or null for the converter's own layout.
    ///
    /// # Safety
    /// A non-null `root_signature` points to a valid description, and the
    /// parameters, ranges and samplers it points to, for the call.
    pub unsafe fn convert_with(
        &self,
        dxil: &[u8],
        entry: &str,
        root_signature: *const c_void,
    ) -> Result<Converted, String> {
        // SAFETY: by the caller.
        unsafe { self.convert_for(dxil, entry, root_signature, Purpose::None) }
    }

    /// As [`Converter::convert_with`], for the stage `purpose` says.
    ///
    /// # Safety
    /// As [`Converter::convert_with`].
    pub unsafe fn convert_for(
        &self,
        dxil: &[u8],
        entry: &str,
        root_signature: *const c_void,
        purpose: Purpose,
    ) -> Result<Converted, String> {
        let wanted = target::wanted();
        if wanted.is_default() {
            // SAFETY: by the caller.
            return unsafe {
                self.convert_target(dxil, entry, root_signature, purpose, Target::DEFAULT)
            };
        }
        if !target::check_mode() {
            // SAFETY: by the caller.
            return unsafe { self.convert_target(dxil, entry, root_signature, purpose, wanted) };
        }
        // Check mode: both, the default's the reference, the target's the
        // one used when it converts (and the default's when it does not).
        // SAFETY: by the caller.
        let base =
            unsafe { self.convert_target(dxil, entry, root_signature, purpose, Target::DEFAULT) };
        // SAFETY: by the caller.
        let other = unsafe { self.convert_target(dxil, entry, root_signature, purpose, wanted) };
        target::record(&base, &other);
        match (other, base) {
            (Ok(o), _) => Ok(o),
            (Err(_), base) => base,
        }
    }

    /// One conversion for `target` ([`Target::DEFAULT`]: the converter's
    /// own defaults), whatever `MANGROVE_MSC_TARGET` says.
    ///
    /// # Safety
    /// As [`Converter::convert_with`].
    pub unsafe fn convert_target(
        &self,
        dxil: &[u8],
        entry: &str,
        root_signature: *const c_void,
        purpose: Purpose,
        target: Target,
    ) -> Result<Converted, String> {
        let f = &self.fns;
        let entry = CString::new(entry).map_err(|e| e.to_string())?;
        if matches!(purpose, Purpose::DualSourcePixel)
            && f.IRCompilerSetDualSourceBlendingConfiguration.is_none()
        {
            return Err("this converter has no dual-source blending".into());
        }
        let emulated = match purpose {
            Purpose::None | Purpose::DualSourcePixel => None,
            _ => Some(
                f.emulation
                    .as_ref()
                    .ok_or("this converter has no geometry emulation")?,
            ),
        };
        // SAFETY: converter calls; every object made here is destroyed here,
        // and `dxil` outlives the object made over it.
        unsafe {
            let compiler = (f.IRCompilerCreate)();
            (f.IRCompilerSetCompatibilityFlags)(compiler, compatibility(bounds_check(dxil)));
            if let (Some(family), Some(set)) = (target.family, f.IRCompilerSetMinimumGPUFamily) {
                set(compiler, family);
            }
            if let (Some(version), Some(set)) =
                (target.macos, f.IRCompilerSetMinimumDeploymentTarget)
                && let Ok(version) = CString::new(version_text(version))
            {
                set(compiler, OS_MACOS, version.as_ptr());
            }
            // A typed buffer view starts where Metal can make a texture-buffer
            // view (an aligned offset), and the descriptor entry says how
            // many elements before the view's first that is (bits 32 to 39
            // of its metadata, `IRBufferView::textureViewOffsetInElements`).
            // The converted shader adds them to every typed access only
            // when asked to: without it, a view off the boundary read and
            // wrote the elements from the boundary.
            if let Some(unaligned) = f.support_unaligned_typed_buffers {
                unaligned(compiler, true);
            }
            if let (Purpose::DualSourcePixel, Some(dual)) =
                (purpose, f.IRCompilerSetDualSourceBlendingConfiguration)
            {
                dual(compiler, DUAL_SOURCE_ENABLED);
            }
            if let Some(e) = emulated {
                (e.IRCompilerEnableGeometryAndTessellationEmulation)(compiler, true);
                (e.IRCompilerSetStageInGenerationMode)(compiler, SEPARATE_STAGE_IN);
                if let Purpose::Vertex { topology, .. } | Purpose::Geometry { topology } = purpose {
                    (e.IRCompilerSetInputTopology)(compiler, topology);
                }
            }
            let mut signature: Opaque = std::ptr::null_mut();
            if !root_signature.is_null() {
                let mut error: Opaque = std::ptr::null_mut();
                signature = (f.IRRootSignatureCreateFromDescriptor)(root_signature, &mut error);
                if signature.is_null() {
                    let code = if error.is_null() {
                        u32::MAX
                    } else {
                        (f.IRErrorGetCode)(error)
                    };
                    if !error.is_null() {
                        (f.IRErrorDestroy)(error);
                    }
                    (f.IRCompilerDestroy)(compiler);
                    return Err(format!(
                        "the converter refused the root signature (error {code})"
                    ));
                }
                (f.IRCompilerSetGlobalRootSignature)(compiler, signature);
            }
            let input = (f.IRObjectCreateFromDXIL)(dxil.as_ptr(), dxil.len(), OWNERSHIP_NONE);
            let mut error: Opaque = std::ptr::null_mut();
            let output =
                (f.IRCompilerAllocCompileAndLink)(compiler, entry.as_ptr(), input, &mut error);
            let result = if output.is_null() {
                let code = if error.is_null() {
                    u32::MAX
                } else {
                    (f.IRErrorGetCode)(error)
                };
                Err(format!("the converter refused the program (error {code})"))
            } else {
                let stage = match purpose {
                    Purpose::None | Purpose::DualSourcePixel => {
                        (f.IRObjectGetMetalIRShaderStage)(output)
                    }
                    Purpose::Vertex { .. } => STAGE_VERTEX,
                    Purpose::Geometry { .. } => STAGE_GEOMETRY,
                };
                let lib = (f.IRMetalLibBinaryCreate)();
                let reflection = (f.IRShaderReflectionCreate)();
                let got = if !(f.IRObjectGetMetalLibBinary)(output, stage, lib) {
                    Err("no Metal library for the program's stage".to_string())
                } else {
                    let mut metallib = vec![0u8; (f.IRMetalLibGetBytecodeSize)(lib)];
                    (f.IRMetalLibGetBytecode)(lib, metallib.as_mut_ptr());
                    let json = if (f.IRObjectGetReflection)(output, stage, reflection) {
                        let s = (f.IRShaderReflectionCopyJSONString)(reflection);
                        let text = CStr::from_ptr(s).to_string_lossy().into_owned();
                        (f.IRShaderReflectionReleaseString)(s);
                        text
                    } else {
                        String::new()
                    };
                    // The stage-in function, from the vertex shader's reflection.
                    let stage_in = match (emulated, purpose) {
                        (Some(e), Purpose::Vertex { layout, .. }) => {
                            stage_in(f, e, compiler, reflection, layout)
                        }
                        _ => Ok(Vec::new()),
                    };
                    stage_in.map(|stage_in| Converted {
                        stage,
                        metallib,
                        reflection: json,
                        stage_in,
                    })
                };
                (f.IRShaderReflectionDestroy)(reflection);
                (f.IRMetalLibBinaryDestroy)(lib);
                (f.IRObjectDestroy)(output);
                got
            };
            if !error.is_null() {
                (f.IRErrorDestroy)(error);
            }
            (f.IRObjectDestroy)(input);
            (f.IRCompilerDestroy)(compiler);
            if !signature.is_null() {
                (f.IRRootSignatureDestroy)(signature);
            }
            result
        }
    }
}

/// The stage-in function of the vertex shader `reflection` describes, for
/// vertex buffers laid out as `layout` says, as a Metal library.
///
/// # Safety
/// `compiler` and `reflection` are live converter objects.
unsafe fn stage_in(
    f: &Fns,
    e: &EmulationFns,
    compiler: Opaque,
    reflection: Opaque,
    layout: &[(&CStr, InputElement)],
) -> Result<Vec<u8>, String> {
    if layout.len() > 31 {
        return Err("more than 31 vertex inputs".into());
    }
    let mut desc = InputLayout {
        version: 1,
        names: [std::ptr::null(); 31],
        elements: [InputElement::default(); 31],
        count: layout.len() as u32,
    };
    for (i, (name, element)) in layout.iter().enumerate() {
        desc.names[i] = name.as_ptr();
        desc.elements[i] = *element;
    }
    // SAFETY: converter calls on live objects; `desc` and the names it
    // points to outlive them.
    unsafe {
        let lib = (f.IRMetalLibBinaryCreate)();
        let made = (e.IRMetalLibSynthesizeStageInFunction)(
            compiler,
            reflection,
            (&raw const desc).cast(),
            lib,
        );
        let out = if made {
            let mut bytes = vec![0u8; (f.IRMetalLibGetBytecodeSize)(lib)];
            (f.IRMetalLibGetBytecode)(lib, bytes.as_mut_ptr());
            Ok(bytes)
        } else {
            Err("the converter made no stage-in function".to_string())
        };
        (f.IRMetalLibBinaryDestroy)(lib);
        out
    }
}
