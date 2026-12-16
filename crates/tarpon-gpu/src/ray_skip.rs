//! Ray passes left out while nothing builds the ray-tracing structures
//! (`TARPON_RAY_SKIP`, by default the activation and the shadow rays). The
//! idea is cool_fox's
//! (codec-d/cool_fox 8cc31ab3, `pipeline/make.rs` `left_out`); the code is
//! this line's own. Plain std, so its tests run everywhere.
//!
//! The title traces its reflections and the rays of its screen probes
//! against structures that its builder (`XboxBvhBuilder.dll`) makes every
//! frame. This line holds the builder back in every frame where it cannot
//! run whole (`crate::pipeline::held_back`, upstream #2118), and always
//! with `TARPON_HALVES_LOCAL=1` or `TARPON_HALVES_SHARED_LDS=1`. Then the
//! traces run against structures that were never built, and two kinds of
//! programs work on what they find:
//!
//! - `CS_RaytracingResolve_*` (technique `raytracingresolve_dispatch`, one
//!   program per material effect; 1,000 in the title's shader file): each
//!   shades the hits of its material, through an indirect dispatch whose
//!   records the tracing passes fill. With nothing built there is nothing
//!   to hit: in frame 1961 of an earlier run all six dispatches of one of
//!   them asked for no groups (`notes/frame-1961-analysis.md`). Each one
//!   still costs a bind, an argument refresh, the argument clamp's own
//!   dispatch and its barriers.
//! - `CS_ScreenProbes_ActivateRays_*` (one program, `39f0e9aeb156a61c`,
//!   a 71,816-byte container): it chooses the rays the screen probes trace.
//!   On a host without hardware ray tracing (M1 Max, upstream #756) what it
//!   chooses from a structure that was never built is uninitialized voxel
//!   memory: pink and orange noise over the indoor screen probes (the
//!   prison's cell block) and glowing hair in tile-shaped blocks.
//!
//! With a part on (unset is the two above), in a frame where the builder is
//! held back, its dispatches are left out: not bound, not clamped, not run,
//! and not counted as dropped; [`log`] counts them with the frame line. In a
//! frame where the builder runs they run as before. When the builder is not
//! requested (`TARPON_BVH_BUILDER` unset or `0`), selected ray-pass
//! pipelines not handled by the ambient stand-in are marked omitted before
//! the early-start path, so the title run does not request their translation
//! or queue host pipeline compilation. When the builder is requested,
//! ray-pass pipelines remain available to be made and kept ready. This
//! compile omission is limited to the selected passes; it does not change
//! offline prebuild commands or cache-key formats.
//!
//! Programs are known by name: the bytes of the name in the shader
//! container, as `crate::ambient` knows its programs. Only compute
//! containers are searched, and only while the switch is on.
//!
//! What the picture should lose (read in the notes and the code, not seen
//! in a run):
//! - The resolves: nothing, as long as their records ask for no groups.
//!   The ambient stand-in does not replace their output: it replaces what
//!   `CS_ScreenProbes_TemporalResolve` writes and holds down what
//!   `CS_UpdateHistory` writes (`crate::ambient_set`), and neither name is
//!   one of those two. Their output (a 1280x720 R11G11B10 image, by the
//!   target dumps' names) is still read by the reflection passes after
//!   them (a guess from the names). If a trace does find something in an
//!   unbuilt structure, those texels keep what the image held before the
//!   resolves instead of a material's shading of a false hit.
//! - The activation: its ray choice feeds the rest of the probe chain,
//!   which ends in `CS_ScreenProbes_TemporalResolve`. With
//!   `TARPON_AMBIENT=1` the light image that program writes is replaced
//!   whole, so that light should not change; the program's other images
//!   (it writes several) may. Without the stand-in, the title's own
//!   indirect light changes to whatever the probes hold without new rays.
//!   Belobug's fork, which leaves this program out when no rays run
//!   (6986a57, AMD), found that the picture lost light, shadows and
//!   reflections when it ran. So `activate` and `resolve` can be left out
//!   on their own.
//!
//! - The local lights' shadow rays (`CS_RaytraceShadows_Mixed`,
//!   `CS_TraceShadowRays_*`): traced against what the structures held,
//!   they mark whole light tiles lit for a frame now and then. In the
//!   cell, on an M1 Max, the picture flashed white in radial rays and
//!   tiles 6.5 to 9.7 times per 100 frames with them, 1.6 without (all
//!   left in the opening cutscene); the ceiling lights stay.
//!
//! Unset or empty: `activate` and `shadow`, the two whose reads of a
//! structure that was never built the picture cannot keep. Every frame is
//! one where the builder is held back by default (`TARPON_BVH_BUILDER=1`
//! is what lets it run, upstream #2118), so this is the default that needs
//! no workaround; in a frame where the builder runs nothing is left out,
//! whichever way the switch is set.
//!
//! `TARPON_RAY_SKIP=0` or `off`: nothing is left out, the behaviour before
//! this default (the passes run against unbuilt structures, so the noise
//! above comes back).
//!
//! `TARPON_RAY_SKIP=1` (or `on`, `all`): the resolves and the activation
//! (the shadow rays stay on unless they are named);
//! `resolve`, `activate` or `shadow`: exactly those parts, in place of the
//! default, and parts combine with commas (`resolve,activate,shadow` is all
//! three). So `activate,shadow` is the default written out, and `shadow`
//! alone leaves the activation in. Nothing here runs but one check of a
//! stored value per container, per pipeline and per report while the
//! switch is off.

// Used by `crate::pipeline` and `crate::draw`, which are only built for
// Windows.
#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// The resolves of the reflection hits, one per material (a bit of what a
/// program is to this module).
pub(crate) const RESOLVE: u8 = 1;
/// The screen probes' ray activation.
pub(crate) const ACTIVATE: u8 = 2;
/// The local lights' shadow rays.
pub(crate) const SHADOW: u8 = 4;
/// Set in a pipeline's kind: every ray-pass program of it has its traversal replaced by a ray
/// query (`TARPON_RT_QUERY`), so it may run with the Metal structure bound instead of being left out.
pub(crate) const QUERY: u8 = 8;
/// Any other program with a BVH walk (the reflection and GI traces, ...): with `TARPON_RT_QUERY` it is left out
/// until a Metal top level is bound for it (when its traversal is lowered), and always when it is not lowered
/// (its plain walk must not read the structures the exact BVH leaves in memory).
pub(crate) const TRACE: u8 = 16;
/// The parts, in the order the counts below keep them.
const PARTS: [u8; 3] = [RESOLVE, ACTIVATE, SHADOW];

/// The parts left out when `TARPON_RAY_SKIP` is unset or empty: the screen
/// probes' activation and the shadow rays, the two whose work on a
/// structure that was never built the picture cannot keep (upstream #756).
/// Nothing is left out in a frame where the builder runs, whatever this is.
pub(crate) const DEFAULT: u8 = ACTIVATE | SHADOW;

/// The programs' names, as their shader containers hold them (followed by
/// a part of their own and `_Wrapped`).
const NAMES: [(u8, &[u8]); 4] = [
    (RESOLVE, b"CS_RaytracingResolve"),
    (ACTIVATE, b"CS_ScreenProbes_ActivateRays"),
    (SHADOW, b"CS_RaytraceShadows_Mixed"),
    (SHADOW, b"CS_TraceShadowRays"),
];

/// The parts `value` of `TARPON_RAY_SKIP` turns on, and whether it was
/// understood (a value that is not understood turns nothing on).
fn parts(value: Option<&str>) -> (u8, bool) {
    let value = value.map(str::trim).unwrap_or_default();
    if value.is_empty() || value == "0" || value.eq_ignore_ascii_case("off") {
        return (0, true);
    }
    let mut parts = 0;
    for part in value.split(',').map(str::trim) {
        parts |= match part.to_ascii_lowercase().as_str() {
            "1" | "on" | "all" => RESOLVE | ACTIVATE,
            "resolve" => RESOLVE,
            "activate" => ACTIVATE,
            "shadow" => SHADOW,
            _ => return (0, false),
        };
    }
    (parts, true)
}

/// The parts that are on, read once.
///
/// Unset or empty is [`DEFAULT`] (`activate` and `shadow`), so that a run
/// on a host without hardware ray tracing needs no workaround; `0` or `off`
/// is nothing, the behaviour before that default. Any other value names its
/// parts ([`parts`]).
pub(crate) fn on() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| {
        let value = std::env::var("TARPON_RAY_SKIP").ok();
        let (on, understood) = effective(value.as_deref());
        if !understood {
            tracing::warn!(
                value = value.as_deref().unwrap_or_default(),
                "TARPON_RAY_SKIP takes 0, 1, resolve, activate or shadow: nothing is left out"
            );
        }
        on
    })
}

/// What `value` of `TARPON_RAY_SKIP` leaves out, and whether it was
/// understood: unset or empty is [`DEFAULT`], any other value is its own
/// ([`parts`]).
fn effective(value: Option<&str>) -> (u8, bool) {
    if value.map(str::trim).unwrap_or_default().is_empty() {
        return (DEFAULT, true);
    }
    parts(value)
}

/// The programs the parts leave out, named, joined; `None` for none.
fn what(parts: u8) -> Option<String> {
    let what: Vec<&str> = PARTS
        .into_iter()
        .filter(|p| parts & p != 0)
        .map(|p| match p {
            RESOLVE => {
                "CS_RaytracingResolve (the shading of reflection hits, one program per material)"
            }
            ACTIVATE => "CS_ScreenProbes_ActivateRays (the screen probes' choice of rays)",
            _ => "CS_RaytraceShadows_Mixed and CS_TraceShadowRays (the local lights' shadow rays)",
        })
        .collect();
    if what.is_empty() {
        return None;
    }
    Some(what.join(" and "))
}

/// The line said at start when something is left out.
fn start_line(parts: u8) -> Option<String> {
    what(parts).map(|what| {
        format!(
            "TARPON_RAY_SKIP: in frames where the BVH builder is held back, dispatches of {what} \
             are left out; their pipelines are not compiled unless TARPON_BVH_BUILDER=1"
        )
    })
}

/// The line said at start when nothing was set: the default, and the value
/// that turns it off.
fn default_line(parts: u8) -> Option<String> {
    what(parts).map(|what| {
        format!(
            "TARPON_RAY_SKIP: by default, in frames where the BVH builder is held back, \
             dispatches of {what} are left out (their pipelines are not compiled unless \
             TARPON_BVH_BUILDER=1); \
             TARPON_RAY_SKIP=0 runs them"
        )
    })
}

/// Says what is left out, once, when the host device is ready.
pub(crate) fn announce() {
    let value = std::env::var("TARPON_RAY_SKIP").ok();
    let named = !value
        .as_deref()
        .map(str::trim)
        .unwrap_or_default()
        .is_empty();
    let line = if named {
        start_line(on())
    } else {
        default_line(on())
    };
    if let Some(line) = line {
        tracing::info!("{line}");
    }
}

/// Walk programs of the scene's own lighting, never gated (their absence blacks the picture).
const CORE_WALKS: [&[u8]; 2] = [b"CS_ComputeClosestDepth", b"CS_LaserLightShadowRaytracing"];

/// `TARPON_RT_TRACE_GATE=1` or `strict` (default OFF): the [`TRACE`] part. Its programs are left out until a
/// structure is bound, which only helps if their pipelines are made at all (see [`keep_compiled`]): while the
/// BVH builder is not asked for, `pipeline::make::compile_omission` never compiles a pipeline with a ray-pass
/// kind, so a gated program could never run after the gate lifts.
pub(crate) fn trace_gate() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("TARPON_RT_TRACE_GATE").is_ok_and(|v| matches!(v.trim(), "1" | "strict"))
    })
}

/// A pipeline whose ray passes are lowered to ray queries (or a trace pass) is compiled like any other instead of
/// being omitted for good while the builder is not asked for. On whenever `TARPON_RT_QUERY` is on;
/// `TARPON_RT_NO_OMIT=0` restores the omission. A pass whose walk is not lowered keeps the old omission.
pub(crate) fn keep_compiled(kind: u8) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(windows)]
        let query = crate::shader_cache::rt_query();
        #[cfg(not(windows))]
        let query = false;
        query && std::env::var("TARPON_RT_NO_OMIT").map_or(true, |v| v.trim() != "0")
    }) && kind & (QUERY | TRACE) != 0
}

/// `TARPON_RT_TRACE_GATE=strict`: a walk that is not lowered stays left out for good.
pub(crate) fn strict() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_RT_TRACE_GATE").is_ok_and(|v| v.trim() == "strict"))
}

/// `TARPON_RT_LEFTOUT_MAP=0` (default on): a left-out ray pass does not bind the title-memory page table.
pub(crate) fn leftout_map() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_RT_LEFTOUT_MAP").map_or(true, |v| v.trim() != "0"))
}

/// What the program of shader container `container` is to this module:
/// bits of [`RESOLVE`] and [`ACTIVATE`], 0 for nothing.
fn kind_of(container: &[u8]) -> u8 {
    let named = NAMES
        .iter()
        .filter(|(_, name)| container.windows(name.len()).any(|w| w == *name))
        .fold(0, |kind, (k, _)| kind | k);
    // Any other walk program: a trace pass ([`TRACE`]). `TARPON_RT_TRACE_GATE=0` turns this part off (the walk
    // programs run as before it existed). The deferred lighting's own walk programs are not trace passes of a
    // feature: leaving them out leaves the lighting black.
    #[cfg(windows)]
    if named == 0
        && trace_gate()
        && crate::shader_cache::rt_query()
        && !CORE_WALKS
            .iter()
            .any(|n| container.windows(n.len()).any(|w| w == *n))
        && crate::shader_cache::container_has_walk(container)
    {
        return TRACE;
    }
    named
}

/// Dispatches of query-translated ray passes: run on the Metal structure, and left out because none was bound yet.
static QUERY_RAN: AtomicU64 = AtomicU64::new(0);
static QUERY_WAITED: AtomicU64 = AtomicU64::new(0);

/// Dispatches of ray passes by pipeline (their shaders' hashes) since the last frame line: (left out, run).
static PER_PIPELINE: std::sync::LazyLock<Mutex<std::collections::BTreeMap<String, (u64, u64)>>> =
    std::sync::LazyLock::new(Default::default);

/// A ray-pass dispatch of the pipeline whose shaders are `shaders` was left out (`ran` false) or run.
pub(crate) fn note_dispatch(shaders: String, ran: bool) {
    let mut m = PER_PIPELINE.lock().unwrap_or_else(|e| e.into_inner());
    let e = m.entry(shaders).or_default();
    if ran {
        e.1 += 1;
    } else {
        e.0 += 1;
    }
}

pub(crate) fn note_query_run(ran: bool) {
    let c = if ran { &QUERY_RAN } else { &QUERY_WAITED };
    if c.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!(
            ran,
            "TARPON_RT_QUERY: the first query-translated ray pass dispatch {}",
            if ran {
                "runs on the Metal structure"
            } else {
                "is left out: no Metal top level is bound yet"
            }
        );
    }
}

/// Hashes of the programs a ray query replaces ([`QUERY`]).
static QUERY_PROGRAMS: std::sync::LazyLock<Mutex<std::collections::HashSet<String>>> =
    std::sync::LazyLock::new(Default::default);

/// The programs seen so far that a part that is on leaves out, by their
/// hash as logged.
static PROGRAMS: Mutex<Option<HashMap<String, u8>>> = Mutex::new(None);

/// Programs known so far, by part ([`PARTS`]).
static KNOWN: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// The title passed the shader container `container` of `stage` for the
/// first time, `hash` as logged: remembered if a part that is on leaves
/// its program out. Nothing while the switch is off.
pub(crate) fn note_program(stage: &str, hash: &str, container: &[u8]) {
    let on = known_parts();
    if on == 0 || stage != "compute" {
        return;
    }
    let kind = kind_of(container) & on;
    if kind == 0 {
        return;
    }
    // A program whose traversal the ray query replaces (checked once, here).
    #[cfg(windows)]
    if crate::shader_cache::rt_query() {
        let verdict = tarpon_shader::emit::rt_query_check(container);
        tracing::info!(
            hash,
            part = name(kind & (RESOLVE | ACTIVATE | SHADOW | TRACE)),
            "TARPON_RT_QUERY: a ray-pass program: {}",
            match &verdict {
                Ok(()) => "its traversal is replaced by a ray query".to_owned(),
                Err(why) if why == "no traversal region" => {
                    "no walk of its own: runs with the lowered ones once a Metal structure is bound"
                        .to_owned()
                }
                Err(why) => format!("left as it is (stays skipped): {why}"),
            }
        );
        // A ray pass with no walk of its own (the resolves, the activation, the screen-space shadow
        // passes) consumes what the lowered walks wrote: with the ray query serving the walks it runs
        // like them, once a Metal structure is bound. Only a program whose walk could not be lowered
        // stays left out.
        if verdict.is_ok()
            || verdict
                .as_ref()
                .is_err_and(|why| why == "no traversal region")
        {
            QUERY_PROGRAMS
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(hash.to_owned());
        }
    }
    if kind & TRACE != 0 && TRACE_KNOWN.fetch_add(1, Ordering::Relaxed) == 0 {
        tracing::info!(
            hash,
            "the first trace program with a walk, left out until a Metal top level is bound for it (TARPON_RT_QUERY)"
        );
    }
    for (i, part) in PARTS.into_iter().enumerate() {
        if kind & part != 0 && KNOWN[i].fetch_add(1, Ordering::Relaxed) == 0 {
            tracing::info!(
                hash,
                "the first program TARPON_RAY_SKIP leaves out while the BVH builder is held back: {}",
                name(part)
            );
        }
    }
    PROGRAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(hash.to_owned(), kind);
}

fn name(part: u8) -> &'static str {
    match part {
        ACTIVATE => "CS_ScreenProbes_ActivateRays",
        SHADOW => "CS_RaytraceShadows_Mixed or CS_TraceShadowRays",
        TRACE => "a trace pass with a walk of its own",
        _ => "CS_RaytracingResolve",
    }
}

/// The parts whose programs are remembered: those a switch leaves out, and
/// all of them while the BVH builder is asked for (`TARPON_BVH_BUILDER=1`),
/// because the GPU guard (`tarpon_metal::gpu_guard`) may drop ray tracing
/// in the middle of the run and then every ray pass must be left out, whatever
/// `TARPON_RAY_SKIP` says ([`crate::pipeline::ray_pass_left_out`]).
fn known_parts() -> u8 {
    static ASKED: OnceLock<bool> = OnceLock::new();
    let asked = *ASKED.get_or_init(|| std::env::var("TARPON_BVH_BUILDER").is_ok_and(|v| v == "1"));
    #[cfg(windows)]
    let query = crate::shader_cache::rt_query();
    #[cfg(not(windows))]
    let query = false;
    if (asked && tarpon_metal::gpu_guard::mode() != tarpon_metal::gpu_guard::Mode::Off) || query {
        RESOLVE | ACTIVATE | SHADOW | TRACE
    } else {
        on()
    }
}

/// What a title pipeline of the shaders with these hashes is to this
/// module (0: nothing, and always while the switch is off).
pub(crate) fn kind<'a>(hashes: impl Iterator<Item = &'a str>) -> u8 {
    if known_parts() == 0 {
        return 0;
    }
    let programs = PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(programs) = programs.as_ref() else {
        return 0;
    };
    let hashes: Vec<&str> = hashes.collect();
    let kind = hashes
        .iter()
        .filter_map(|hash| programs.get(*hash))
        .fold(0, |kind, k| kind | k);
    let queries = QUERY_PROGRAMS.lock().unwrap_or_else(|e| e.into_inner());
    let known: Vec<&&str> = hashes
        .iter()
        .filter(|h| programs.contains_key(**h))
        .collect();
    if kind != 0 && !known.is_empty() && known.iter().all(|h| queries.contains(**h)) {
        kind | QUERY
    } else {
        kind
    }
}

/// Trace-pass programs known, and their dispatches left out since the last [`log`] ([`TRACE`]).
static TRACE_KNOWN: AtomicU64 = AtomicU64::new(0);
static TRACE_LEFT: AtomicU64 = AtomicU64::new(0);

/// Dispatches left out since the last [`log`], by part.
static LEFT_OUT: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// Dispatches left out since the start of the run (never reset; the HUD's count).
static LEFT_ALL: AtomicU64 = AtomicU64::new(0);

/// What the HUD says about the ray passes: query-translated dispatches run on the Metal structure so far, ray-pass
/// dispatches left out so far, and the programs a ray query replaces that were seen.
pub(crate) fn hud_counts() -> (u64, u64, u64) {
    let lowered = QUERY_PROGRAMS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .len() as u64;
    (
        QUERY_RAN.load(Ordering::Relaxed),
        LEFT_ALL.load(Ordering::Relaxed),
        lowered,
    )
}

/// A dispatch of a pipeline of `kind` was left out: counted with its
/// first part.
pub(crate) fn left_out(kind: u8) {
    LEFT_ALL.fetch_add(1, Ordering::Relaxed);
    if kind & TRACE != 0 {
        TRACE_LEFT.fetch_add(1, Ordering::Relaxed);
        return;
    }
    if let Some(i) = PARTS.iter().position(|p| kind & p != 0) {
        LEFT_OUT[i].fetch_add(1, Ordering::Relaxed);
    }
}

/// The line logged with the frame line, `left` dispatches left out over
/// `frames` frames and `known` programs seen, by part.
fn frame_line(left: [u64; 3], frames: f64, known: [u64; 3]) -> String {
    let [resolve, activate, shadow] = left.map(|n| n as f64 / frames.max(1.0));
    format!(
        "ray passes left out while the BVH builder is held back (TARPON_RAY_SKIP): \
         {resolve:.1} CS_RaytracingResolve, {activate:.1} CS_ScreenProbes_ActivateRays and \
         {shadow:.1} shadow-ray dispatches/frame; programs known {}, {} and {}",
        known[0], known[1], known[2]
    )
}

/// With the frame line, over `frames` frames: the dispatches left out.
/// Nothing while the switch is off.
pub(crate) fn log(frames: f64) {
    if on() == 0 {
        return;
    }
    let left = LEFT_OUT.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
    let known = KNOWN.each_ref().map(|n| n.load(Ordering::Relaxed));
    tracing::info!("{}", frame_line(left, frames, known));
    let trace_known = TRACE_KNOWN.load(Ordering::Relaxed);
    if trace_known > 0 {
        tracing::info!(
            "trace passes with a walk (TARPON_RT_QUERY): {:.1} dispatches/frame left out (unbound or not lowered); programs known {trace_known}",
            TRACE_LEFT.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0)
        );
    }
    #[cfg(windows)]
    if crate::shader_cache::rt_query() {
        let m = std::mem::take(&mut *PER_PIPELINE.lock().unwrap_or_else(|e| e.into_inner()));
        let mut lines: Vec<String> = m
            .iter()
            .map(|(k, (left, ran))| {
                format!(
                    "{k}: {:.1} left out, {:.1} run per frame",
                    *left as f64 / frames.max(1.0),
                    *ran as f64 / frames.max(1.0)
                )
            })
            .collect();
        lines.truncate(8);
        tracing::info!(
            ran = QUERY_RAN.load(Ordering::Relaxed),
            waited = QUERY_WAITED.load(Ordering::Relaxed),
            "TARPON_RT_QUERY: ray-pass dispatches by pipeline: [{}]",
            lines.join("; ")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_names_its_parts() {
        assert_eq!(parts(None), (0, true));
        assert_eq!(parts(Some("")), (0, true));
        assert_eq!(parts(Some(" 0 ")), (0, true));
        assert_eq!(parts(Some("OFF")), (0, true));
        assert_eq!(parts(Some("1")), (RESOLVE | ACTIVATE, true));
        assert_eq!(parts(Some("all")), (RESOLVE | ACTIVATE, true));
        assert_eq!(parts(Some("resolve")), (RESOLVE, true));
        assert_eq!(parts(Some(" Activate ")), (ACTIVATE, true));
        assert_eq!(parts(Some("resolve, activate")), (RESOLVE | ACTIVATE, true));
        assert_eq!(parts(Some("shadow")), (SHADOW, true));
        assert_eq!(parts(Some("1,shadow")), (RESOLVE | ACTIVATE | SHADOW, true));
        assert_eq!(parts(Some("yes")), (0, false));
        assert_eq!(parts(Some("resolve,x")), (0, false));
    }

    /// Unset or empty is the default: the activation and the shadow rays,
    /// so that a host without hardware ray tracing needs no workaround.
    /// `0` and `off` name nothing, so the passes run as they did before.
    #[test]
    fn unset_is_the_activation_and_the_shadow_rays() {
        assert_eq!(effective(None), (ACTIVATE | SHADOW, true));
        assert_eq!(effective(Some("")), (ACTIVATE | SHADOW, true));
        assert_eq!(effective(Some("   ")), (ACTIVATE | SHADOW, true));
        assert_eq!(effective(Some("0")), (0, true));
        assert_eq!(effective(Some(" off ")), (0, true));
        // A named value is exactly its parts, in place of the default.
        assert_eq!(effective(Some("activate")), (ACTIVATE, true));
        assert_eq!(effective(Some("activate,shadow")), (DEFAULT, true));
        assert_eq!(effective(Some("resolve")), (RESOLVE, true));
        assert_eq!(effective(Some("yes")), (0, false));
    }

    /// The default line names its parts and the value that runs them.
    #[test]
    fn the_default_line_says_how_to_turn_it_off() {
        let line = default_line(DEFAULT).unwrap();
        assert!(line.starts_with("TARPON_RAY_SKIP: "), "{line}");
        assert!(
            line.contains("by default") && line.contains("ActivateRays"),
            "{line}"
        );
        assert!(
            line.contains("shadow rays") && line.contains("TARPON_RAY_SKIP=0"),
            "{line}"
        );
        assert!(
            line.contains("pipelines are not compiled unless TARPON_BVH_BUILDER=1"),
            "{line}"
        );
        assert_eq!(default_line(0), None);
    }

    /// Programs are known by their name anywhere in the container, as the
    /// title's shader file names them; others are nothing here.
    #[test]
    fn programs_are_known_by_name() {
        let container = |name: &str| {
            let mut c = vec![0u8; 300];
            c.extend_from_slice(name.as_bytes());
            c.extend_from_slice(b"_Wrapped\0\x01\x02");
            c
        };
        assert_eq!(
            kind_of(&container("CS_RaytracingResolve_a56bfb9c")),
            RESOLVE
        );
        assert_eq!(
            kind_of(&container("CS_ScreenProbes_ActivateRays_d60186e6")),
            ACTIVATE
        );
        assert_eq!(
            kind_of(&container("CS_ScreenProbes_ActivateProbes_9083c094")),
            0
        );
        assert_eq!(
            kind_of(&container("CS_ScreenProbes_TraceRays_RayBinning_BVH")),
            0
        );
        assert_eq!(kind_of(&container("CS_RaytraceVBuffer")), 0);
        assert_eq!(
            kind_of(&container("CS_RaytraceShadows_Mixed_22f3acbc")),
            SHADOW
        );
        assert_eq!(
            kind_of(&container("CS_TraceShadowRays_Checkerboard_c568be8a")),
            SHADOW
        );
        assert_eq!(kind_of(&container("CS_RTDistantShadowTrace32_Tiled")), 0);
        assert_eq!(kind_of(&container("CS_RaytracingResolv")), 0);
        assert_eq!(kind_of(b""), 0);
    }

    /// Nothing left out is a program the ambient stand-in follows (it works
    /// right after their dispatches), and none of those is left out.
    #[test]
    fn the_ambient_stand_ins_programs_are_never_left_out() {
        use crate::ambient_set::{PROGRAM, REFLECTED, SKY, role_of};
        for (_, name) in NAMES {
            assert_eq!(role_of(name), 0, "{}", String::from_utf8_lossy(name));
        }
        for name in [PROGRAM, REFLECTED, SKY] {
            assert_eq!(kind_of(name), 0, "{}", String::from_utf8_lossy(name));
        }
        // Nor one the estimate follows (`TARPON_AMBIENT=estimate`).
        use crate::ambient_estimate_set as estimate;
        for (_, name) in NAMES {
            assert_eq!(
                estimate::role_of(name),
                0,
                "{}",
                String::from_utf8_lossy(name)
            );
        }
        for name in [estimate::RADIANCE_PROGRAM, estimate::AIR_PROGRAM] {
            assert_eq!(kind_of(name), 0, "{}", String::from_utf8_lossy(name));
        }
    }

    #[test]
    fn the_lines_say_what_is_left_out() {
        assert_eq!(start_line(0), None);
        let both = start_line(RESOLVE | ACTIVATE).unwrap();
        assert!(
            both.starts_with("TARPON_RAY_SKIP: ")
                && both.contains("CS_RaytracingResolve")
                && both.contains("ActivateRays")
                && both.contains("pipelines are not compiled unless TARPON_BVH_BUILDER=1"),
            "{both}"
        );
        assert!(!start_line(RESOLVE).unwrap().contains("ActivateRays"));
        assert!(!start_line(ACTIVATE).unwrap().contains("RaytracingResolve"));
        let shadow = start_line(SHADOW).unwrap();
        assert!(
            shadow.contains("shadow rays") && !shadow.contains("Resolve"),
            "{shadow}"
        );
        let line = frame_line([3_160, 10, 25], 10.0, [278, 1, 2]);
        assert!(line.contains(" 316.0 CS_RaytracingResolve, 1.0 CS_ScreenProbes_ActivateRays and 2.5 shadow-ray dispatches/frame; programs known 278, 1 and 2"), "{line}");
    }
}
