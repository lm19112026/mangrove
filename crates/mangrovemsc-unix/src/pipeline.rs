//! Render pipelines made here, with the whole Metal API: winemetal's
//! `WMTRenderPipelineInfo` has no vertex descriptor, and the converter's
//! vertex shaders read their inputs through Metal's vertex fetch (attributes
//! from `kIRStageInAttributeStartIndex`, buffers from
//! `kIRVertexBufferBindPoint`). The pipeline handed back is an ordinary
//! `id<MTLRenderPipelineState>`, which winemetal's render encoder sets as
//! any other (`wmtcmd_render_setpso`).

use std::ffi::{CStr, c_char, c_void};

use crate::archive::{self, Archive};
use crate::objc::{Id, objc_autoreleasePoolPop, objc_autoreleasePoolPush, objc_getClass};

/// One color attachment's format and blending, in Metal's values
/// (`MTLPixelFormat`, `MTLBlendFactor`, `MTLBlendOperation`,
/// `MTLColorWriteMask`).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ColorState {
    pub format: u32,
    pub blend: u32,
    pub src_rgb: u32,
    pub dst_rgb: u32,
    pub op_rgb: u32,
    pub src_alpha: u32,
    pub dst_alpha: u32,
    pub op_alpha: u32,
    pub mask: u32,
}

/// A vertex attribute: Metal attribute index, `MTLVertexFormat`, byte
/// offset and buffer index.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Attribute {
    pub index: u32,
    pub format: u32,
    pub offset: u32,
    pub buffer: u32,
}

/// A vertex buffer layout: buffer index, stride, `MTLVertexStepFunction`
/// and step rate.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Layout {
    pub index: u32,
    pub stride: u32,
    pub step: u32,
    pub rate: u32,
}

/// A pipeline to make, as both sides lay it out (`mangrove_metal::PipelineParams`).
#[repr(C)]
pub struct PipelineParams {
    /// In: `id<MTLDevice>`.
    pub device: u64,
    /// In: the vertex function, or a mesh pipeline's mesh function.
    pub vertex: u64,
    /// In: a mesh pipeline's object function, or 0.
    pub object: u64,
    /// In: the fragment function, or 0.
    pub fragment: u64,
    /// In: 0 for a vertex pipeline, 1 for a mesh pipeline, 2 for a vertex
    /// pipeline with a geometry shader (as Metal's object and mesh stages,
    /// from the libraries below).
    pub kind: u32,
    pub samples: u32,
    /// In: depth and stencil attachments' `MTLPixelFormat`s (0 for none).
    pub depth: u32,
    pub stencil: u32,
    /// In: `MTLPrimitiveTopologyClass` (vertex pipelines).
    pub topology: u32,
    pub alpha_to_coverage: u32,
    pub rasterization: u32,
    /// In: a mesh pipeline's payload bytes.
    pub payload: u32,
    pub attributes: u32,
    pub layouts: u32,
    pub colors: [ColorState; 8],
    pub attribute: [Attribute; 31],
    pub layout: [Layout; 31],
    /// Out: `id<MTLRenderPipelineState>`, owned by the caller.
    pub pso: u64,
    /// Out: why it failed, NUL-terminated.
    pub error: [u8; 256],
    /// In (kind 2): the converter's libraries of the vertex shader (whose
    /// object function is `main.dxil_irconverter_object_shader`), of the
    /// geometry shader (`main`) and of the vertex shader's stage-in function
    /// (`irconverter_stage_in_shader`), and the vertex shader's output bytes.
    pub vertex_library: u64,
    pub geometry_library: u64,
    pub stage_in_library: u64,
    pub vertex_output_size: u32,
    pub reserved: u32,
}

const _: () = assert!(size_of::<PipelineParams>() == 1648);

/// `MTLDataTypeInt`, `MTLDataTypeBool`.
const DATA_INT: u64 = 29;
const DATA_BOOL: u64 = 53;

/// The function `name` of `library`, specialised with `constants` (or
/// plain without), retained; or why not.
///
/// # Safety
/// `library` is a live `id<MTLLibrary>`, `constants` an
/// `MTLFunctionConstantValues` or null.
unsafe fn function(library: Id, name: &CStr, constants: Id) -> Result<Id, String> {
    // SAFETY: Objective-C messages with their methods' signatures.
    unsafe {
        let class = objc_getClass(c"NSString".as_ptr());
        let name_s = send!(class, c"stringWithUTF8String:", name.as_ptr() => *const c_char; -> Id);
        let mut error: Id = std::ptr::null_mut();
        let f = if constants.is_null() {
            send!(library, c"newFunctionWithName:", name_s => Id; -> Id)
        } else {
            send!(
                library,
                c"newFunctionWithName:constantValues:error:",
                name_s => Id,
                constants => Id,
                &raw mut error => *mut Id;
                -> Id
            )
        };
        if f.is_null() {
            return Err(format!(
                "no function {} ({})",
                name.to_string_lossy(),
                describe(error)
            ));
        }
        Ok(f)
    }
}

/// An `NSError`'s description.
///
/// # Safety
/// `error` is an `NSError` or null.
pub(crate) unsafe fn describe(error: Id) -> String {
    if error.is_null() {
        return "Metal refused it".to_string();
    }
    // SAFETY: NSError and NSString methods with their signatures.
    unsafe {
        let text = send!(error, c"localizedDescription"; -> Id);
        let s = send!(text, c"UTF8String"; -> *const c_char);
        if s.is_null() {
            "Metal refused it".to_string()
        } else {
            CStr::from_ptr(s).to_string_lossy().into_owned()
        }
    }
}

/// A geometry pipeline's mesh render pipeline descriptor, as the converter's
/// runtime makes it (`IRRuntimeNewGeometryEmulationPipeline`): the vertex
/// shader as the object function, with the stage-in function linked to it,
/// and the geometry shader as the mesh function, both specialised without
/// tessellation and with the vertex shader's output size; the functions made
/// here go into `made`.
///
/// # Safety
/// `p`'s libraries and fragment function are live Metal objects.
unsafe fn geometry_descriptor(p: &PipelineParams, made: &mut Vec<Id>) -> Result<Id, String> {
    // SAFETY: Objective-C messages with their methods' signatures, on
    // objects made here (released by the caller through `made`) or the
    // caller's.
    unsafe {
        let class = objc_getClass(c"MTLFunctionConstantValues".as_ptr());
        let constants = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
        made.push(constants);
        let tessellation = false;
        let size = p.vertex_output_size as i32;
        send!(
            constants,
            c"setConstantValue:type:withName:",
            (&raw const tessellation).cast::<c_void>() => *const c_void,
            DATA_BOOL => u64,
            send!(objc_getClass(c"NSString".as_ptr()), c"stringWithUTF8String:", c"tessellationEnabled".as_ptr() => *const c_char; -> Id) => Id;
            -> ()
        );
        send!(
            constants,
            c"setConstantValue:type:withName:",
            (&raw const size).cast::<c_void>() => *const c_void,
            DATA_INT => u64,
            send!(objc_getClass(c"NSString".as_ptr()), c"stringWithUTF8String:", c"vertex_shader_output_size_fc".as_ptr() => *const c_char; -> Id) => Id;
            -> ()
        );
        let object = function(
            p.vertex_library as Id,
            c"main.dxil_irconverter_object_shader",
            constants,
        )?;
        made.push(object);
        let mesh = function(p.geometry_library as Id, c"main", constants)?;
        made.push(mesh);
        let stage_in = function(
            p.stage_in_library as Id,
            c"irconverter_stage_in_shader",
            std::ptr::null_mut(),
        )?;
        made.push(stage_in);

        let class = objc_getClass(c"MTLMeshRenderPipelineDescriptor".as_ptr());
        let desc = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
        send!(desc, c"setObjectFunction:", object => Id; -> ());
        send!(desc, c"setMeshFunction:", mesh => Id; -> ());
        if p.fragment != 0 {
            send!(desc, c"setFragmentFunction:", p.fragment as Id => Id; -> ());
        }
        let class = objc_getClass(c"MTLLinkedFunctions".as_ptr());
        let linked = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
        made.push(linked);
        let array =
            send!(objc_getClass(c"NSArray".as_ptr()), c"arrayWithObject:", stage_in => Id; -> Id);
        send!(linked, c"setFunctions:", array => Id; -> ());
        send!(desc, c"setObjectLinkedFunctions:", linked => Id; -> ());
        Ok(desc)
    }
}

/// Sets the color attachments, depth and stencil formats, samples, alpha to
/// coverage and rasterization of `desc` (either descriptor kind has them).
///
/// # Safety
/// `desc` is a render or mesh render pipeline descriptor.
unsafe fn attachments(desc: Id, p: &PipelineParams) {
    // SAFETY: methods of both descriptor kinds and of
    // MTLRenderPipelineColorAttachmentDescriptor, with their signatures.
    unsafe {
        let colors = send!(desc, c"colorAttachments"; -> Id);
        for (i, c) in p.colors.iter().enumerate() {
            if c.format == 0 {
                continue;
            }
            let a = send!(colors, c"objectAtIndexedSubscript:", i as u64 => u64; -> Id);
            send!(a, c"setPixelFormat:", u64::from(c.format) => u64; -> ());
            send!(a, c"setBlendingEnabled:", i8::from(c.blend != 0) => i8; -> ());
            send!(a, c"setSourceRGBBlendFactor:", u64::from(c.src_rgb) => u64; -> ());
            send!(a, c"setDestinationRGBBlendFactor:", u64::from(c.dst_rgb) => u64; -> ());
            send!(a, c"setRgbBlendOperation:", u64::from(c.op_rgb) => u64; -> ());
            send!(a, c"setSourceAlphaBlendFactor:", u64::from(c.src_alpha) => u64; -> ());
            send!(a, c"setDestinationAlphaBlendFactor:", u64::from(c.dst_alpha) => u64; -> ());
            send!(a, c"setAlphaBlendOperation:", u64::from(c.op_alpha) => u64; -> ());
            send!(a, c"setWriteMask:", u64::from(c.mask) => u64; -> ());
        }
        send!(desc, c"setDepthAttachmentPixelFormat:", u64::from(p.depth) => u64; -> ());
        send!(desc, c"setStencilAttachmentPixelFormat:", u64::from(p.stencil) => u64; -> ());
        send!(desc, c"setRasterSampleCount:", u64::from(p.samples.max(1)) => u64; -> ());
        send!(desc, c"setAlphaToCoverageEnabled:", i8::from(p.alpha_to_coverage != 0) => i8; -> ());
        send!(desc, c"setRasterizationEnabled:", i8::from(p.rasterization != 0) => i8; -> ());
    }
}

/// A mesh render pipeline of `desc` on `device`: as ever without
/// `archive`; with it, looked up in its archives first and, if Metal
/// compiled it, added to it. Whether it was found sets `hit`.
///
/// # Safety
/// `device` and `desc` are live; an autorelease pool is in place.
unsafe fn mesh_pso(
    device: Id,
    desc: Id,
    archive: Option<&Archive>,
    error: &mut Id,
    hit: &mut bool,
) -> Id {
    // SAFETY: Objective-C messages with their methods' signatures.
    unsafe {
        let make = |options: u64, error: &mut Id| {
            send!(
                device,
                c"newRenderPipelineStateWithMeshDescriptor:options:reflection:error:",
                desc => Id,
                options => u64,
                std::ptr::null_mut::<Id>() => *mut Id,
                error as *mut Id => *mut Id;
                -> Id
            )
        };
        if let Some(lookup) = archive.and_then(Archive::lookup)
            && archive::responds(desc, c"setBinaryArchives:")
        {
            send!(desc, c"setBinaryArchives:", lookup => Id; -> ());
            let found = make(archive::FAIL_ON_MISS, error);
            send!(desc, c"setBinaryArchives:", std::ptr::null_mut::<c_void>() => Id; -> ());
            *error = std::ptr::null_mut();
            if !found.is_null() {
                archive.inspect(|a| a.hit());
                *hit = true;
                return found;
            }
        }
        let pso = make(0, error);
        if let Some(a) = archive.filter(|_| !pso.is_null()) {
            a.add(desc, archive::Kind::Mesh);
        }
        pso
    }
}

/// A render pipeline of `desc` (an `MTLRenderPipelineDescriptor`) on
/// `device`, as [`mesh_pso`] makes a mesh one.
///
/// # Safety
/// As [`mesh_pso`].
unsafe fn render_pso(
    device: Id,
    desc: Id,
    archive: Option<&Archive>,
    error: &mut Id,
    hit: &mut bool,
) -> Id {
    // SAFETY: Objective-C messages with their methods' signatures.
    unsafe {
        if let Some(lookup) = archive.and_then(Archive::lookup) {
            send!(desc, c"setBinaryArchives:", lookup => Id; -> ());
            let found = send!(
                device,
                c"newRenderPipelineStateWithDescriptor:options:reflection:error:",
                desc => Id,
                archive::FAIL_ON_MISS => u64,
                std::ptr::null_mut::<Id>() => *mut Id,
                error as *mut Id => *mut Id;
                -> Id
            );
            send!(desc, c"setBinaryArchives:", std::ptr::null_mut::<c_void>() => Id; -> ());
            *error = std::ptr::null_mut();
            if !found.is_null() {
                archive.inspect(|a| a.hit());
                *hit = true;
                return found;
            }
        }
        let pso = send!(
            device,
            c"newRenderPipelineStateWithDescriptor:error:",
            desc => Id,
            error as *mut Id => *mut Id;
            -> Id
        );
        if let Some(a) = archive.filter(|_| !pso.is_null()) {
            a.add(desc, archive::Kind::Render);
        }
        pso
    }
}

/// Makes the pipeline `p` describes into `p.pso`, or says why not in
/// `p.error`; with `archive` (`MANGROVE_D3D12_PIPELINE_ARCHIVE`), looked up
/// in it first and added to it if Metal compiled it. Whether it came from
/// the archive.
///
/// # Safety
/// `p`'s device and functions are live Metal objects of this process.
pub unsafe fn make(p: &mut PipelineParams, archive: Option<&Archive>) -> Result<bool, String> {
    // SAFETY: Objective-C messages with their methods' signatures, on
    // objects made or retained here and released here; the autorelease pool
    // takes the rest.
    unsafe {
        let pool = objc_autoreleasePoolPush();
        let device = p.device as Id;
        let mut error: Id = std::ptr::null_mut();
        let mut hit = false;
        let pso = if p.kind == 2 {
            let mut made = Vec::new();
            let pso = match geometry_descriptor(p, &mut made) {
                Ok(desc) => {
                    attachments(desc, p);
                    let pso = mesh_pso(device, desc, archive, &mut error, &mut hit);
                    send!(desc, c"release"; -> ());
                    Ok(pso)
                }
                Err(why) => Err(why),
            };
            for o in made {
                send!(o, c"release"; -> ());
            }
            match pso {
                Ok(pso) => pso,
                Err(why) => {
                    objc_autoreleasePoolPop(pool);
                    return Err(why);
                }
            }
        } else if p.kind == 1 {
            let class = objc_getClass(c"MTLMeshRenderPipelineDescriptor".as_ptr());
            let desc = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
            if p.object != 0 {
                send!(desc, c"setObjectFunction:", p.object as Id => Id; -> ());
            }
            send!(desc, c"setMeshFunction:", p.vertex as Id => Id; -> ());
            if p.fragment != 0 {
                send!(desc, c"setFragmentFunction:", p.fragment as Id => Id; -> ());
            }
            send!(desc, c"setPayloadMemoryLength:", u64::from(p.payload) => u64; -> ());
            attachments(desc, p);
            let pso = mesh_pso(device, desc, archive, &mut error, &mut hit);
            send!(desc, c"release"; -> ());
            pso
        } else {
            let class = objc_getClass(c"MTLRenderPipelineDescriptor".as_ptr());
            let desc = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
            send!(desc, c"setVertexFunction:", p.vertex as Id => Id; -> ());
            if p.fragment != 0 {
                send!(desc, c"setFragmentFunction:", p.fragment as Id => Id; -> ());
            }
            send!(desc, c"setInputPrimitiveTopology:", u64::from(p.topology) => u64; -> ());
            attachments(desc, p);
            if p.attributes > 0 {
                let class = objc_getClass(c"MTLVertexDescriptor".as_ptr());
                let vd = send!(class, c"vertexDescriptor"; -> Id);
                let attrs = send!(vd, c"attributes"; -> Id);
                for a in &p.attribute[..(p.attributes as usize).min(31)] {
                    let d = send!(attrs, c"objectAtIndexedSubscript:", u64::from(a.index) => u64; -> Id);
                    send!(d, c"setFormat:", u64::from(a.format) => u64; -> ());
                    send!(d, c"setOffset:", u64::from(a.offset) => u64; -> ());
                    send!(d, c"setBufferIndex:", u64::from(a.buffer) => u64; -> ());
                }
                let layouts = send!(vd, c"layouts"; -> Id);
                for l in &p.layout[..(p.layouts as usize).min(31)] {
                    let d = send!(layouts, c"objectAtIndexedSubscript:", u64::from(l.index) => u64; -> Id);
                    send!(d, c"setStride:", u64::from(l.stride) => u64; -> ());
                    send!(d, c"setStepFunction:", u64::from(l.step) => u64; -> ());
                    send!(d, c"setStepRate:", u64::from(l.rate) => u64; -> ());
                }
                send!(desc, c"setVertexDescriptor:", vd => Id; -> ());
            }
            let pso = render_pso(device, desc, archive, &mut error, &mut hit);
            send!(desc, c"release"; -> ());
            pso
        };
        let result = if pso.is_null() {
            let why = if error.is_null() {
                "Metal refused the pipeline".to_string()
            } else {
                let text = send!(error, c"localizedDescription"; -> Id);
                let s = send!(text, c"UTF8String"; -> *const c_char);
                if s.is_null() {
                    "Metal refused the pipeline".to_string()
                } else {
                    CStr::from_ptr(s).to_string_lossy().into_owned()
                }
            };
            Err(why)
        } else {
            p.pso = pso as u64;
            Ok(hit)
        };
        objc_autoreleasePoolPop(pool);
        result
    }
}
