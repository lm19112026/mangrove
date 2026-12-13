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
/// its MSL entry point and its thread group size. The source is not in the
/// repository: it is derived from the title's shader (a statement-for-
/// statement transcription of the converter's program, `tools/hand/`), so it
/// lives next to the shader dumps and is read at run time from
/// `<hand dir>/<entry>.metal` ([`dir`]).
struct Hand {
    digest: &'static str,
    entry: &'static str,
    threads: [u64; 3],
    /// Bit-identical to the converter's program in `tests/hand.rs`: only
    /// proven kernels run under a plain `MANGROVE_HANDMETAL=1`; an unproven
    /// one runs only when `MANGROVE_HANDMETAL_HASHES` names it.
    proven: bool,
}

/// Where the hand kernels' sources are: `MANGROVE_HANDMETAL_DIR`, else
/// `~/Library/Caches/mangrove-bench/hand-msl`. `tools/hand/build.sh` fills it
/// from a shader dump.
pub fn dir() -> Option<std::path::PathBuf> {
    if let Some(dir) = std::env::var_os("MANGROVE_HANDMETAL_DIR") {
        return Some(dir.into());
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
    let mut dir = std::path::PathBuf::from(home);
    dir.push("Library/Caches/mangrove-bench/hand-msl");
    Some(dir)
}

/// The programs with a hand kernel, by digest. The digests name the
/// recorded inputs (`shader-dump-mt772/<digest>.in`). A program whose source
/// is not in the hand directory stays on the converter.
const HANDS: &[Hand] = &[
    Hand {
        digest: "0c8b5a8c0c8c585e",
        entry: "tile_0c8b",
        threads: [16, 16, 1],
        proven: false,
    },
    Hand {
        digest: "bbbdac8631066c48",
        entry: "tile_bbbd",
        threads: [8, 8, 1],
        proven: false,
    },
    Hand {
        digest: "9b701b272a2544dc",
        entry: "tile_9b70",
        threads: [8, 8, 1],
        proven: false,
    },
    Hand {
        digest: "ef070121145965cd",
        entry: "k_ef07",
        threads: [4, 64, 1],
        proven: false,
    },
    Hand {
        digest: "8779e238a75f9ce3",
        entry: "k_8779",
        threads: [64, 1, 1],
        proven: false,
    },
    Hand {
        digest: "634a9e3acf164079",
        entry: "k_634a",
        threads: [8, 8, 1],
        proven: false,
    },
    Hand {
        digest: "f591b86ec7073a41",
        entry: "k_f591",
        threads: [64, 1, 1],
        proven: false,
    },
    Hand {
        digest: "6ac953aa2863ac89",
        entry: "light_6ac9",
        threads: [32, 1, 1],
        proven: false,
    },
];

/// Whether the hand kernel of `digest` runs: `MANGROVE_HANDMETAL=1`, and
/// with `MANGROVE_HANDMETAL_HASHES` set, only for the digest prefixes it
/// lists. Read per call, so one process can make both pipelines.
fn wants(digest: &str) -> bool {
    let proven = HANDS.iter().any(|h| h.digest == digest && h.proven);
    if !std::env::var("MANGROVE_HANDMETAL").is_ok_and(|v| v == "1") {
        return false;
    }
    match std::env::var("MANGROVE_HANDMETAL_HASHES") {
        Ok(hashes) => hashes
            .split(',')
            .any(|p| !p.trim().is_empty() && digest.starts_with(p.trim())),
        Err(_) => proven,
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
                let path = dir()
                    .ok_or("no hand kernel folder (MANGROVE_HANDMETAL_DIR)")?
                    .join(format!("{}.metal", hand.entry));
                let source = std::fs::read_to_string(&path).map_err(|why| {
                    let why = format!("{}: {}: {why}", hand.entry, path.display());
                    eprintln!("mangrove-d3d12: hand kernel not made: {why}");
                    why
                })?;
                let source = format!("{source}\0");
                // SAFETY: the NUL-terminated source outlives the call.
                let source = std::ffi::CStr::from_bytes_with_nul(source.as_bytes())
                    .map_err(|_| "a NUL inside the hand kernel source")?;
                msc.library_from_source(gpu.device, source)
                    .map_err(|why| format!("{}: {why}", hand.entry))
                    .inspect_err(|why| eprintln!("mangrove-d3d12: hand kernel not made: {why}"))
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
    let hint =
        mangrove_metal::tghint::plan_run(&format!("hand {}", hand.entry), Some(hand.threads));
    let made = match (hint, gpu.msc) {
        // SAFETY: our live device and library.
        (Some(h), Some(msc)) => unsafe { msc.compute_hinted(gpu.wm, gpu.device, library, name, h) },
        _ => gpu
            .wm
            .compute_pipeline_in(gpu.device, library, name)
            .map_err(str::to_string),
    };
    let pso = made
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
        access: crate::g2::root_access(root),
        icb_pso: 0,
        name: format!("hand {digest}"),
        graphics: None,
    })
}
