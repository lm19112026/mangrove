//! Indirect command buffers for `ExecuteIndirect`'s dispatches (D8 of
//! `plan-four-developments-2026-12-06.md`, `MANGROVE_D3D12_ICB=1` in
//! `mangrove-d3d12`).
//!
//! Today every record of an `ExecuteIndirect` is its own indirect dispatch
//! in the encoder (`dispatchThreadgroupsWithIndirectBuffer:`): N records, N
//! commands to encode on the CPU and N dispatches the GPU sets up one by
//! one. Here one kernel of ours reads the N records, bounds each the way the
//! clamp of `mangrove-gpu`'s `indirect.rs` does and **encodes** them into an
//! `MTLIndirectCommandBuffer`; one `executeCommandsInBuffer:withRange:` then
//! runs them all with the pipeline and the buffers the encoder has set
//! (`inheritPipelineState` and `inheritBuffers`: a command signature of
//! Mangrove's is one dispatch, so every record shares the title's pipeline
//! and root arguments and differs only in its group counts).
//!
//! - [`encode_pipeline`] makes the encode kernel's pipeline (its source
//!   compiled at run time, as [`crate::source`] does).
//! - [`new_buffer`] makes an ICB of commands of `ConcurrentDispatch` kind
//!   that inherits the pipeline and the buffers, and [`resource_id`] gives
//!   the `MTLResourceID` the encode kernel finds it by (in an argument
//!   buffer, [`CONTAINER_SIZE`] bytes).
//! - [`encode`] dispatches the encode kernel on an open compute encoder.
//! - [`execute`] runs the commands on an open compute encoder that has the
//!   dispatch's pipeline (made with `supportIndirectCommandBuffers`) and
//!   bindings set.
//!
//! A record with a zero count, or one past the bounds, is reset: its command
//! is a no-op. Every command after the first sets the barrier: the records
//! of a signature run one after the other, as the serial dispatches did.

use std::ffi::{CStr, c_char, c_void};

use crate::objc::{Id, objc_getClass};
use crate::pipeline::describe;

/// `MTLIndirectCommandTypeConcurrentDispatch`.
pub const COMMAND_CONCURRENT_DISPATCH: u64 = 32;
/// `MTLResourceStorageModePrivate`.
const STORAGE_PRIVATE: u64 = 2 << 4;
/// `MTLResourceUsageRead | MTLResourceUsageWrite`.
const USAGE_READ_WRITE: u64 = 3;

/// The bytes of the argument buffer the encode kernel finds the ICB in
/// (`buffer(2)`): the ICB's `MTLResourceID`, written by the caller.
#[cfg(test)]
pub const CONTAINER_SIZE: usize = 8;

/// The bytes of [`EncodeParams`].
pub const PARAMS_SIZE: usize = 32;

/// What the encode kernel is told (`buffer(1)`), as the kernel lays it out.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EncodeParams {
    /// The records to encode (the ICB has at least as many commands).
    pub records: u32,
    /// Words between the first words of two records (3 or more).
    pub stride_words: u32,
    /// The most groups in x a dispatch may have (`indirect.rs` `widest`:
    /// 65,535, or 2^20 under Wine).
    pub widest: u32,
    /// Unused.
    pub unused: u32,
    /// The pipeline's threads per group.
    pub threads: [u32; 3],
    /// Unused.
    pub unused2: u32,
}

const _: () = assert!(size_of::<EncodeParams>() == PARAMS_SIZE);

/// The most groups in all one dispatch may have (`indirect.rs`).
#[cfg(test)]
pub const GROUPS: u32 = 1 << 20;

/// The group counts the encode kernel runs for a record, as the kernel
/// works them out: x up to `widest` (else 65,535), y and z up to 65,535,
/// and none at all where the three together pass [`GROUPS`] (or one is
/// zero). The same bounds as `indirect.rs`' clamp; the model the kernel is
/// tested against.
#[cfg(test)]
pub fn bounded(record: [u32; 3], widest: u32) -> [u32; 3] {
    let x = if record[0] <= widest {
        record[0]
    } else {
        65_535
    };
    let (y, z) = (record[1].min(65_535), record[2].min(65_535));
    if (y != 0 && x > GROUPS / y) || (z != 0 && u64::from(x) * u64::from(y) > u64::from(GROUPS / z))
    {
        return [0; 3];
    }
    if x == 0 || y == 0 || z == 0 {
        return [0; 3];
    }
    [x, y, z]
}

/// The encode kernel's Metal source.
pub const ENCODE_SOURCE: &CStr = cr#"
#include <metal_stdlib>
using namespace metal;

struct Container {
    command_buffer commands [[id(0)]];
};

struct Params {
    uint records;
    uint stride_words;
    uint widest;
    uint unused;
    uint3 threads;
    uint unused2;
};

constant uint GROUPS = 1u << 20;

kernel void encode_dispatches(device const uint *records [[buffer(0)]],
                              constant Params &p [[buffer(1)]],
                              device Container *icb [[buffer(2)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= p.records) {
        return;
    }
    compute_command cmd(icb->commands, i);
    uint at = i * p.stride_words;
    uint3 g = uint3(records[at], records[at + 1u], records[at + 2u]);
    g = uint3(g.x <= p.widest ? g.x : 65535u, min(g.y, 65535u), min(g.z, 65535u));
    if ((g.y != 0u && g.x > GROUPS / g.y) || (g.z != 0u && g.x * g.y > GROUPS / g.z)) {
        g = uint3(0u, 0u, 0u);
    }
    if (g.x == 0u || g.y == 0u || g.z == 0u) {
        cmd.reset();
        return;
    }
    if (i > 0u) {
        cmd.set_barrier();
    }
    cmd.concurrent_dispatch_threadgroups(g, p.threads);
}
"#;

/// `NSRange`.
#[repr(C)]
#[derive(Clone, Copy)]
struct NsRange {
    location: u64,
    length: u64,
}

fn nsstring(s: &CStr) -> Id {
    // SAFETY: NSString's class method with a NUL-terminated string.
    unsafe {
        send!(
            objc_getClass(c"NSString".as_ptr()),
            c"stringWithUTF8String:",
            s.as_ptr() => *const c_char;
            -> Id
        )
    }
}

/// The pipeline of the encode kernel on `device` (+1, the caller's).
///
/// # Safety
/// `device` is a live `id<MTLDevice>`.
pub unsafe fn encode_pipeline(device: Id) -> Result<Id, String> {
    // SAFETY: Objective-C messages with their methods' signatures; objects
    // made here are released before returning, except the pipeline.
    unsafe {
        let mut error: Id = std::ptr::null_mut();
        let library = send!(
            device,
            c"newLibraryWithSource:options:error:",
            nsstring(ENCODE_SOURCE) => Id,
            std::ptr::null_mut::<c_void>() => Id,
            &raw mut error => *mut Id;
            -> Id
        );
        if library.is_null() {
            return Err(describe(error));
        }
        let function =
            send!(library, c"newFunctionWithName:", nsstring(c"encode_dispatches") => Id; -> Id);
        send!(library, c"release"; -> ());
        if function.is_null() {
            return Err("the encode kernel's library has no encode_dispatches".into());
        }
        let mut error: Id = std::ptr::null_mut();
        let pipeline = send!(
            device,
            c"newComputePipelineStateWithFunction:error:",
            function => Id,
            &raw mut error => *mut Id;
            -> Id
        );
        send!(function, c"release"; -> ());
        if pipeline.is_null() {
            return Err(describe(error));
        }
        Ok(pipeline)
    }
}

/// A pipeline over `function` of `library` that may run in an ICB's
/// commands (`supportIndirectCommandBuffers`) (+1, the caller's): what the
/// title's dispatch pipelines are made as for [`execute`].
///
/// # Safety
/// `device` and `function` are live Metal objects.
///
/// With `max_threads` not 0 the descriptor carries the threadgroup size
/// ([`crate::archive::threadgroup_hint`]).
pub unsafe fn icb_pipeline(device: Id, function: Id, max_threads: u32) -> Result<Id, String> {
    // SAFETY: Objective-C messages with their methods' signatures.
    unsafe {
        let class = objc_getClass(c"MTLComputePipelineDescriptor".as_ptr());
        let descriptor = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
        send!(descriptor, c"setComputeFunction:", function => Id; -> ());
        send!(descriptor, c"setSupportIndirectCommandBuffers:", true => bool; -> ());
        crate::archive::threadgroup_hint(descriptor, max_threads);
        let mut error: Id = std::ptr::null_mut();
        let pipeline = send!(
            device,
            c"newComputePipelineStateWithDescriptor:options:reflection:error:",
            descriptor => Id,
            0u64 => u64,
            std::ptr::null_mut::<c_void>() => Id,
            &raw mut error => *mut Id;
            -> Id
        );
        send!(descriptor, c"release"; -> ());
        if pipeline.is_null() {
            return Err(describe(error));
        }
        Ok(pipeline)
    }
}

/// An ICB of `max_commands` dispatch commands that inherits the pipeline and
/// the buffers of the encoder that executes it (+1, the caller's).
///
/// # Safety
/// `device` is a live `id<MTLDevice>`.
pub unsafe fn new_buffer(device: Id, max_commands: u64) -> Result<Id, String> {
    // SAFETY: Objective-C messages with their methods' signatures.
    unsafe {
        let class = objc_getClass(c"MTLIndirectCommandBufferDescriptor".as_ptr());
        let descriptor = send!(send!(class, c"alloc"; -> Id), c"init"; -> Id);
        send!(descriptor, c"setCommandTypes:", COMMAND_CONCURRENT_DISPATCH => u64; -> ());
        send!(descriptor, c"setInheritPipelineState:", true => bool; -> ());
        send!(descriptor, c"setInheritBuffers:", true => bool; -> ());
        let icb = send!(
            device,
            c"newIndirectCommandBufferWithDescriptor:maxCommandCount:options:",
            descriptor => Id,
            max_commands => u64,
            STORAGE_PRIVATE => u64;
            -> Id
        );
        send!(descriptor, c"release"; -> ());
        if icb.is_null() {
            return Err("Metal refused an indirect command buffer".into());
        }
        Ok(icb)
    }
}

/// The `MTLResourceID` of `icb`, which the encode kernel finds it by.
///
/// # Safety
/// `icb` is a live `id<MTLIndirectCommandBuffer>`.
pub unsafe fn resource_id(icb: Id) -> u64 {
    // SAFETY: `gpuResourceID` returns a struct of one 64-bit word.
    unsafe { send!(icb, c"gpuResourceID"; -> u64) }
}

/// Dispatches the encode kernel for `params.records` records on `encoder`
/// (an open `id<MTLComputeCommandEncoder>`): `records` at `records_offset`,
/// `params` (an [`EncodeParams`]) and `container` (the ICB's resource ID)
/// are `id<MTLBuffer>`s the caller keeps alive until the work is done. The
/// encoder's pipeline and bindings 0 to 2 are the kernel's from here; the
/// caller sets its own again before [`execute`].
///
/// # Safety
/// Live Metal objects; the buffers hold what is said above.
pub unsafe fn encode(
    encoder: Id,
    kernel: Id,
    icb: Id,
    records: (Id, u64),
    params: (Id, u64),
    container: (Id, u64),
    count: u32,
) {
    // SAFETY: Objective-C messages with their methods' signatures.
    unsafe {
        send!(encoder, c"setComputePipelineState:", kernel => Id; -> ());
        send!(encoder, c"setBuffer:offset:atIndex:", records.0 => Id, records.1 => u64, 0u64 => u64; -> ());
        send!(encoder, c"setBuffer:offset:atIndex:", params.0 => Id, params.1 => u64, 1u64 => u64; -> ());
        send!(encoder, c"setBuffer:offset:atIndex:", container.0 => Id, container.1 => u64, 2u64 => u64; -> ());
        send!(encoder, c"useResource:usage:", icb => Id, USAGE_READ_WRITE => u64; -> ());
        #[repr(C)]
        struct Size {
            width: u64,
            height: u64,
            depth: u64,
        }
        send!(
            encoder,
            c"dispatchThreads:threadsPerThreadgroup:",
            Size { width: u64::from(count), height: 1, depth: 1 } => Size,
            Size { width: 64, height: 1, depth: 1 } => Size;
            -> ()
        );
    }
}

/// Runs the first `count` commands of `icb` on `encoder`, which has the
/// pipeline and the bindings the commands inherit.
///
/// # Safety
/// Live Metal objects; the commands were encoded before in the command
/// buffer (behind a barrier of the ICB).
pub unsafe fn execute(encoder: Id, icb: Id, count: u64) {
    // SAFETY: Objective-C messages with their methods' signatures.
    unsafe {
        send!(encoder, c"useResource:usage:", icb => Id, 1u64 => u64; -> ());
        send!(
            encoder,
            c"executeCommandsInBuffer:withRange:",
            icb => Id,
            NsRange { location: 0, length: count } => NsRange;
            -> ()
        );
    }
}

/// One request, as both sides lay it out (`mangrove_metal::IcbParams`).
#[repr(C)]
pub struct IcbParams {
    /// In: what to do ([`NEW_KERNEL`] and on).
    pub op: u32,
    /// In ([`ENCODE`], [`EXECUTE`]): the records to encode or run.
    pub count: u32,
    /// In: `id<MTLDevice>`.
    pub device: u64,
    /// In ([`ENCODE`], [`EXECUTE`]): the open `id<MTLComputeCommandEncoder>`.
    pub encoder: u64,
    /// Out ([`NEW_KERNEL`]): the encode kernel's `id<MTLComputePipelineState>`;
    /// in ([`ENCODE`]).
    pub kernel: u64,
    /// Out ([`NEW_BUFFER`]): the new `id<MTLIndirectCommandBuffer>`; in
    /// ([`ENCODE`], [`EXECUTE`]).
    pub icb: u64,
    /// In ([`ENCODE`]): the records' `id<MTLBuffer>` and the byte offset.
    pub records: u64,
    pub records_offset: u64,
    /// In ([`ENCODE`]): the `id<MTLBuffer>` holding an [`EncodeParams`], at
    /// the byte offset.
    pub params: u64,
    pub params_offset: u64,
    /// In ([`ENCODE`]): the `id<MTLBuffer>` the encode kernel finds the ICB
    /// in, at the byte offset; [`NEW_BUFFER`] writes the ICB's resource ID at
    /// its start when it is not 0.
    pub container: u64,
    pub container_offset: u64,
    /// In ([`ICB_PIPELINE`], [`ICB_PIPELINE_SIZED`]): the `id<MTLFunction>`;
    /// out: the pipeline.
    pub function: u64,
    /// In ([`NEW_BUFFER`]): the most commands the ICB takes.
    pub max_commands: u64,
    /// Out ([`NEW_BUFFER`]): the ICB's `MTLResourceID`.
    pub resource_id: u64,
    /// Out: why a request failed, NUL-terminated.
    pub error: [u8; 256],
}

const _: () = assert!(size_of::<IcbParams>() == 8 + 13 * 8 + 256);

/// [`IcbParams::op`]: makes the encode kernel's pipeline.
pub const NEW_KERNEL: u32 = 0;
/// Makes an ICB of [`IcbParams::max_commands`] dispatch commands.
pub const NEW_BUFFER: u32 = 1;
/// Makes a pipeline of `function` that an ICB's commands may run.
pub const ICB_PIPELINE: u32 = 2;
/// Encodes the encode kernel's dispatch on `encoder`.
pub const ENCODE: u32 = 3;
/// Executes the first `count` commands of `icb` on `encoder`.
pub const EXECUTE: u32 = 4;
/// As [`ICB_PIPELINE`] with the threadgroup size [`IcbParams::count`]
/// (`MANGROVE_TG_HINT`).
pub const ICB_PIPELINE_SIZED: u32 = 5;

/// Runs the request `p`.
///
/// # Safety
/// `p`'s Metal objects are live and of the kinds its op takes.
pub unsafe fn run(p: &mut IcbParams) -> Result<(), String> {
    // SAFETY: by the caller.
    unsafe {
        match p.op {
            NEW_KERNEL => p.kernel = encode_pipeline(p.device as Id)? as u64,
            NEW_BUFFER => {
                let icb = new_buffer(p.device as Id, p.max_commands)?;
                p.icb = icb as u64;
                p.resource_id = resource_id(icb);
                if p.container != 0 {
                    let contents = send!(p.container as Id, c"contents"; -> *mut u8);
                    if contents.is_null() {
                        return Err("the container buffer has no CPU memory".into());
                    }
                    std::ptr::write_unaligned(
                        contents.add(p.container_offset as usize).cast::<u64>(),
                        p.resource_id,
                    );
                }
            }
            ICB_PIPELINE => p.function = icb_pipeline(p.device as Id, p.function as Id, 0)? as u64,
            ICB_PIPELINE_SIZED => {
                p.function = icb_pipeline(p.device as Id, p.function as Id, p.count)? as u64
            }
            ENCODE => encode(
                p.encoder as Id,
                p.kernel as Id,
                p.icb as Id,
                (p.records as Id, p.records_offset),
                (p.params as Id, p.params_offset),
                (p.container as Id, p.container_offset),
                p.count,
            ),
            EXECUTE => execute(p.encoder as Id, p.icb as Id, u64::from(p.count)),
            op => return Err(format!("no indirect command buffer request {op}")),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bounds_are_the_clamps() {
        assert_eq!(bounded([4, 2, 1], 65_535), [4, 2, 1]);
        assert_eq!(bounded([0, 2, 1], 65_535), [0; 3]);
        assert_eq!(bounded([4, 0, 1], 65_535), [0; 3]);
        // x past the widest is cut to 65,535; then 65,535 by 17 is past the groups.
        assert_eq!(bounded([70_000, 1, 1], 65_535), [65_535, 1, 1]);
        assert_eq!(bounded([70_000, 1, 1], 1 << 20), [70_000, 1, 1]);
        assert_eq!(bounded([u32::MAX, 1, 1], 65_535), [65_535, 1, 1]);
        assert_eq!(bounded([65_535, 17, 1], 65_535), [0; 3]);
        assert_eq!(bounded([1 << 10, 1 << 10, 1], 65_535), [1024, 1024, 1]);
        assert_eq!(bounded([1 << 10, 1 << 10, 2], 65_535), [0; 3]);
        assert_eq!(bounded([u32::MAX, u32::MAX, u32::MAX], 65_535), [0; 3]);
    }

    #[test]
    fn the_params_are_laid_out_as_the_kernel_reads_them() {
        let p = EncodeParams {
            records: 1,
            stride_words: 2,
            widest: 3,
            unused: 4,
            threads: [5, 6, 7],
            unused2: 8,
        };
        // SAFETY: plain words.
        let words: [u32; 8] = unsafe { std::mem::transmute(p) };
        assert_eq!(words, [1, 2, 3, 4, 5, 6, 7, 8]);
    }
}
