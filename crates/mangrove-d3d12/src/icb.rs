//! `ExecuteIndirect`'s dispatches through an `MTLIndirectCommandBuffer`
//! (`MANGROVE_D3D12_ICB=1`, D8 of `plan-four-developments-2026-12-06.md`;
//! the Mac side is `mangrovemsc-unix`'s `icb`).
//!
//! Each record of an `ExecuteIndirect` is otherwise its own indirect
//! dispatch ([`crate::exec`]'s `indirect_on_gpu`): N commands encoded on the
//! CPU and set up one by one by the GPU. With the switch a run of two or
//! more records of one signature becomes:
//!
//! 1. one dispatch of our encode kernel in a compute encoder of its own,
//!    which reads the records, bounds each as the clamp of `mangrove-gpu`'s
//!    `indirect.rs` does and encodes them into an ICB (the commands inherit
//!    the pipeline and the bindings of the executing encoder; a command
//!    after the first sets the barrier, so the records still run one after
//!    the other as the serial dispatches did);
//! 2. the title's pipeline (its twin made with
//!    `supportIndirectCommandBuffers`, [`pipeline`]) and bindings set as for
//!    any dispatch, and one `executeCommandsInBuffer:withRange:`.
//!
//! That replaces N indirect commands with one encode kernel and one execute.
//! A run that cannot take the path (no ICB call in this mangrovemsc, no
//! twin of the pipeline, Metal 4 runs, a count buffer, an arena that gives
//! no memory) is encoded as before.
//!
//! ICBs are pooled by capacity and come back when the command buffer that
//! used them is done ([`give_back`], at the release of what it held on to).

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use super::*;
use crate::submit::Batch;
use mangrove_metal::{ICB_CONTAINER_SIZE, ICB_PARAMS_SIZE, IcbParams, icb_op};

/// Whether `MANGROVE_D3D12_ICB=1` is set (off by default) and this
/// mangrovemsc has the call.
pub(crate) fn enabled(gpu: &Gpu) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let asked = std::env::var("MANGROVE_D3D12_ICB").is_ok_and(|v| v == "1");
        if !asked {
            return false;
        }
        if gpu.msc.is_some_and(Msc::has_icb) {
            eprintln!(
                "mangrove-d3d12: ExecuteIndirect's dispatches run as indirect command buffers \
                 (MANGROVE_D3D12_ICB=1)"
            );
            true
        } else {
            eprintln!(
                "mangrove-d3d12: MANGROVE_D3D12_ICB=1, but this mangrovemsc has no indirect \
                 command buffer call (tools/macos/build-mangrovemsc.sh): off"
            );
            false
        }
    })
}

/// Records fewer than this run as indirect dispatches as before.
pub(crate) const MIN_RECORDS: u64 = 2;

/// The most groups in x a record may have (the encode kernel cuts to 65,535
/// beyond it): the wide limit of `mangrove-gpu`'s `indirect.rs` under Wine
/// (an M5 Pro ran every group of indirect dispatches up to 2^20 wide).
const WIDEST: u32 = 1 << 20;

/// The most records of one ICB.
pub(crate) const MAX_RECORDS: u64 = 4096;

fn call(gpu: &Gpu, p: &mut IcbParams) -> Result<(), String> {
    let msc = gpu.msc.ok_or("no mangrovemsc")?;
    // SAFETY: the request's Metal objects are live and of the kinds its op
    // takes (the callers').
    unsafe { msc.icb(p) }
}

/// The encode kernel's pipeline, made once.
fn kernel(gpu: &Gpu) -> Option<Handle> {
    static PSO: OnceLock<Option<Handle>> = OnceLock::new();
    *PSO.get_or_init(|| {
        let mut p = IcbParams::new(icb_op::NEW_KERNEL);
        p.device = gpu.device;
        call(gpu, &mut p)
            .inspect_err(|why| eprintln!("mangrove-d3d12: the ICB encode kernel: {why}"))
            .ok()
            .map(|()| p.kernel)
    })
}

/// The twin of the compute function `name` of `metallib` that an ICB's
/// commands may run, or 0 (and why).
pub(crate) fn pipeline(
    gpu: &Gpu,
    metallib: &[u8],
    name: &std::ffi::CStr,
    hint: Option<mangrove_metal::tghint::Hint>,
) -> Handle {
    let made = (|| {
        let library = gpu
            .wm
            .library(gpu.device, metallib)
            .map_err(str::to_string)?;
        // SAFETY: winemetal calls on our live device and library.
        let function = unsafe { (gpu.wm.MTLLibrary_newFunction)(library, name.as_ptr()) };
        // SAFETY: the library made above, released once.
        unsafe { (gpu.wm.NSObject_release)(library) };
        if function == 0 {
            return Err("no such function in the library".to_string());
        }
        let mut p = IcbParams::new(icb_op::ICB_PIPELINE);
        p.device = gpu.device;
        p.function = function;
        // With a threadgroup-size hint the sized request first; a
        // mangrovemsc without it refuses and the plain one follows.
        let sized = hint.is_some_and(|h| {
            let mut q = IcbParams::new(icb_op::ICB_PIPELINE_SIZED);
            q.device = gpu.device;
            q.function = function;
            q.count = h.max_threads;
            if call(gpu, &mut q).is_ok() {
                p.function = q.function;
                true
            } else {
                false
            }
        });
        let made = if sized { Ok(()) } else { call(gpu, &mut p) };
        // SAFETY: the function made above, released once.
        unsafe { (gpu.wm.NSObject_release)(function) };
        made.map(|()| p.function)
    })();
    made.inspect_err(|why| eprintln!("mangrove-d3d12: no ICB twin of a pipeline: {why}"))
        .unwrap_or(0)
}

/// The ICBs made, by their capacity, with those free to take.
#[derive(Default)]
struct Pool {
    /// (commands, ICB, resource ID).
    free: Vec<(u64, Handle, u64)>,
    /// Every ICB made: its capacity and resource ID.
    all: HashMap<Handle, (u64, u64)>,
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);
/// Whether an ICB was ever made (nothing to give back before).
static MADE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn with_pool<R>(f: impl FnOnce(&mut Pool) -> R) -> R {
    let mut p = POOL.lock().unwrap_or_else(|e| e.into_inner());
    f(p.get_or_insert_with(Pool::default))
}

/// An ICB of at least `records` commands and its resource ID: a free one of
/// the smallest capacity that fits, else a new one of the next power of two
/// (at least 64).
fn take(gpu: &Gpu, records: u64) -> Option<(Handle, u64)> {
    let reused = with_pool(|p| {
        let best = p
            .free
            .iter()
            .enumerate()
            .filter(|(_, f)| f.0 >= records)
            .min_by_key(|(_, f)| f.0)
            .map(|(i, _)| i)?;
        let (_, icb, id) = p.free.swap_remove(best);
        Some((icb, id))
    });
    if reused.is_some() {
        return reused;
    }
    let capacity = records.next_power_of_two().max(64);
    let mut p = IcbParams::new(icb_op::NEW_BUFFER);
    p.device = gpu.device;
    p.max_commands = capacity;
    call(gpu, &mut p)
        .inspect_err(|why| eprintln!("mangrove-d3d12: an ICB was not made: {why}"))
        .ok()?;
    with_pool(|pool| pool.all.insert(p.icb, (capacity, p.resource_id)));
    MADE.store(true, std::sync::atomic::Ordering::Relaxed);
    Some((p.icb, p.resource_id))
}

/// Takes `h` back into the pool where it is an ICB: the command buffer that
/// used it is done. Whether it was one.
pub(crate) fn give_back(h: Handle) -> bool {
    if !MADE.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    with_pool(|p| match p.all.get(&h).copied() {
        Some((capacity, id)) => {
            p.free.push((capacity, h, id));
            true
        }
        None => false,
    })
}

/// Encodes the `n` records at `records` (`stride_words` words apart, three
/// of them the group counts) into an ICB, in a compute encoder of its own
/// that ends here, and returns the ICB, kept for the batch until its command
/// buffer is done; `None` where the run cannot take this path (nothing is
/// encoded then).
pub(crate) fn encode(
    batch: &mut Batch,
    records: (Handle, u64),
    n: u64,
    stride_words: u32,
    threads: [u64; 3],
) -> Option<Handle> {
    let gpu = batch.gpu;
    if !(MIN_RECORDS..=MAX_RECORDS).contains(&n) || batch.mtl4_ok() {
        return None;
    }
    let kernel = kernel(gpu)?;
    let (icb, id) = take(gpu, n)?;
    let params = batch.arena.take(gpu, ICB_PARAMS_SIZE as u64);
    let container = batch.arena.take(gpu, ICB_CONTAINER_SIZE as u64);
    let (Some((pbuf, poff, pcpu)), Some((cbuf, coff, ccpu))) = (params, container) else {
        with_pool(|p| {
            if let Some(&(capacity, id)) = p.all.get(&icb) {
                p.free.push((capacity, icb, id));
            }
        });
        return None;
    };
    // SAFETY: the arena's memory, of at least the bytes asked for, mapped for
    // the CPU and held by the batch until its command buffer is done.
    unsafe {
        let words = [
            n as u32,
            stride_words,
            WIDEST,
            0,
            threads[0] as u32,
            threads[1] as u32,
            threads[2] as u32,
            0,
        ];
        std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), pcpu, ICB_PARAMS_SIZE);
        std::ptr::copy_nonoverlapping(id.to_ne_bytes().as_ptr(), ccpu, ICB_CONTAINER_SIZE);
    }
    // The kernel's encoder: what the batch kept for the open one first, then
    // the kernel, which sets the encoder's pipeline and bindings 0 to 2 (so
    // none of them is known afterwards), and the encoder ends.
    let encoder = batch.compute_for_dispatch();
    batch.flush_compute(encoder);
    let mut p = IcbParams::new(icb_op::ENCODE);
    p.encoder = encoder;
    p.kernel = kernel;
    p.icb = icb;
    p.records = records.0;
    p.records_offset = records.1;
    p.params = pbuf;
    p.params_offset = poff;
    p.container = cbuf;
    p.container_offset = coff;
    p.count = n as u32;
    let encoded = call(gpu, &mut p);
    batch.compute_bound = [None; 3];
    batch.end_why = Some(actions::EndWhy::Ours);
    batch.end();
    if let Err(why) = encoded {
        eprintln!("mangrove-d3d12: the ICB encode kernel did not run: {why}");
        give_back(icb);
        return None;
    }
    batch.keep(icb);
    submit::add_kept(submit::S::IcbRuns, 1);
    submit::add_kept(submit::S::IcbRecords, n);
    Some(icb)
}

/// Runs the first `n` commands of `icb` on `encoder`, which has the title's
/// pipeline (its twin) and bindings set.
pub(crate) fn execute(gpu: &Gpu, encoder: Handle, icb: Handle, n: u64) {
    let mut p = IcbParams::new(icb_op::EXECUTE);
    p.encoder = encoder;
    p.icb = icb;
    p.count = n as u32;
    if let Err(why) = call(gpu, &mut p) {
        eprintln!("mangrove-d3d12: an ICB did not run: {why}");
    }
}
