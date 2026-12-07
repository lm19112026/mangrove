//! Hand-written native Metal kernels for the top GPU compute programs
//! (night shift, `night/hand`): where a recorded program's DXIL digest is
//! one of [`HANDS`], the kernel is our own MSL (`src/hand/*.metal`),
//! compiled at run time by mangrovemsc (`newLibraryWithSource:`, as
//! `kernels.rs` does for the presentation kernels), instead of the
//! converter's translation of the DXIL. Bit-identity against the
//! converter's `.metallib` on the recorded inputs is what keeps a hand
//! kernel: `tests/hand.rs` compares the two on every dispatch, and a
//! program with no hand kernel (or one whose library will not compile)
//! falls back to the converter's path unchanged.
//!
//! `MANGROVE_HANDMETAL=1` turns the selection on (off by default);
//! `MANGROVE_HANDMETAL_HASHES` narrows it to digest prefixes, so one
//! program can be tried while the rest stay on the converter.

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;

/// A hand kernel: the DXIL digest it replaces (a dump's file name prefix),
/// its MSL entry point, its thread group size, and its source.
struct Hand {
    digest: &'static str,
    entry: &'static str,
    threads: [u64; 3],
    source: &'static str,
}

/// The programs with a hand kernel, by digest. The digests name the
/// recorded inputs (`shader-dump-mt772/<digest>.in`); the same program
/// under an older container's digest gets another entry on the same
/// source.
const HANDS: &[Hand] = &[
    Hand {
        digest: "0c8b5a8c0c8c585e",
        entry: "tile_0c8b",
        threads: [16, 16, 1],
        source: include_str!("hand/tile0c8b.metal"),
    },
    Hand {
        digest: "bbbdac8631066c48",
        entry: "tile_bbbd",
        threads: [8, 8, 1],
        source: include_str!("hand/tilebbbd.metal"),
    },
    Hand {
        digest: "9b701b272a2544dc",
        entry: "tile_9b70",
        threads: [8, 8, 1],
        source: include_str!("hand/tile9b70.metal"),
    },
    Hand {
        digest: "6ac953aa2863ac89",
        entry: "light_6ac9",
        threads: [32, 1, 1],
        source: include_str!("hand/light6ac9.metal"),
    },
];

/// Whether the hand kernel of `digest` runs: `MANGROVE_HANDMETAL=1`, and
/// with `MANGROVE_HANDMETAL_HASHES` set, only for the digest prefixes it
/// lists. Read per call, so one process can make both pipelines.
fn wants(digest: &str) -> bool {
    if !std::env::var("MANGROVE_HANDMETAL").is_ok_and(|v| v == "1") {
        return false;
    }
    match std::env::var("MANGROVE_HANDMETAL_HASHES") {
        Ok(hashes) => hashes
            .split(',')
            .any(|p| !p.trim().is_empty() && digest.starts_with(p.trim())),
        Err(_) => true,
    }
}

/// The hand kernel of `digest` was made by the last [`pipeline`] call for
/// it: whether the hand path ran, or the converter silently took over.
/// `tests/hand.rs` asserts this rather than inferring it from identical
/// words, which a fallback would also show.
static MADE: OnceLock<Vec<AtomicBool>> = OnceLock::new();

fn made_at(at: usize, yes: bool) {
    MADE.get_or_init(|| HANDS.iter().map(|_| AtomicBool::new(false)).collect())[at]
        .store(yes, Ordering::Relaxed);
}

/// Whether the hand kernel of `digest` was the last pipeline made for it.
pub fn made(digest: &str) -> bool {
    let Some(at) = HANDS.iter().position(|hand| hand.digest == digest) else {
        return false;
    };
    MADE.get_or_init(|| HANDS.iter().map(|_| AtomicBool::new(false)).collect())[at]
        .load(Ordering::Relaxed)
}

/// The library of every hand kernel, made once: each its own, so one that
/// does not compile leaves the others alone.
fn libraries(gpu: &'static Gpu) -> &'static [Result<Handle, String>] {
    static LIBRARIES: OnceLock<Vec<Result<Handle, String>>> = OnceLock::new();
    LIBRARIES.get_or_init(|| {
        HANDS
            .iter()
            .map(|hand| {
                let msc = gpu
                    .msc
                    .ok_or("no mangrovemsc to compile the hand kernels")?;
                let source = format!("{}\0", hand.source);
                // SAFETY: the NUL-terminated source outlives the call.
                let source = std::ffi::CStr::from_bytes_with_nul(source.as_bytes())
                    .map_err(|_| "a NUL inside the hand kernel source")?;
                msc.library_from_source(gpu.device, source)
                    .map_err(|why| format!("{}: {why}", hand.entry))
            })
            .collect()
    })
}

/// The hand pipeline for `dxil`, or `None`: no hand kernel for its digest,
/// the switch off, its library without a PSO, or the entry missing.
pub(crate) fn pipeline(
    gpu: &'static Gpu,
    dxil: &[u8],
    root: &root::Parsed,
    device: ID3D12Device2,
) -> Option<Pipeline> {
    let digest = debug::digest(dxil);
    let at = HANDS.iter().position(|hand| hand.digest == digest)?;
    if !wants(&digest) {
        made_at(at, false);
        return None;
    }
    let hand = &HANDS[at];
    let started = std::time::Instant::now();
    let library = match libraries(gpu)[at].clone() {
        Ok(library) => library,
        Err(_) => {
            // The library said why when it was made (once); nothing here.
            made_at(at, false);
            return None;
        }
    };
    let entry = format!("{}\0", hand.entry);
    let name = std::ffi::CStr::from_bytes_with_nul(entry.as_bytes()).ok()?;
    let pso = gpu
        .wm
        .compute_pipeline_in(gpu.device, library, name)
        .inspect(|_| made_at(at, true))
        .inspect_err(|why| {
            made_at(at, false);
            eprintln!(
                "mangrove-d3d12: no Metal pipeline for {}: {why}",
                hand.entry
            );
        })
        .ok()?;
    submit::add_since(submit::S::PsoUs, started);
    // The root signature's own layout, unchecked against a reflection:
    // the hand kernel reads the argument buffer where the root signature
    // puts it, and there is no converter reflection to disagree with.
    let (args, args_len) = pipeline::layout(root, &[]);
    // Said always, not behind the debug switch: one line per hand pipeline
    // is the night's trail of which program ran which hand kernel.
    eprintln!("mangrove-d3d12: hand kernel {} for cs {digest}", hand.entry);
    Some(Pipeline {
        device,
        pso,
        threads: hand.threads,
        args,
        args_len,
        static_samplers: pipeline::static_samplers(root),
        icb_pso: 0,
        name: format!("hand {digest}"),
        graphics: None,
    })
}
