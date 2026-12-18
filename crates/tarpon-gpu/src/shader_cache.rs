//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by what the
//! translation depends on ([`build`]), so a changed translator never serves
//! an old translation, while rebuilding the rest of Tarpon keeps them.
//! Each translator's entries are in a folder of their own, named by the
//! start of that key: older translators' folders can be deleted whole.
//! Entries go through `tarpon-pipeline`'s content-addressed cache, which
//! writes them atomically; an entry that does not read back is translated
//! again. A container that does not translate is kept too, with the reason,
//! so it is not tried again on every run.
//!
//! `tarpon translate --cache` fills the same cache ahead of a run, through
//! [`host_shader`].
//!
//! The entry is our own encoding of [`HostShader`]; this file's text is part
//! of the key, so changing the encoding invalidates every entry.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use tarpon_pipeline::{Cache, Converter};
use tarpon_shader::emit::{
    BufferBinding, Features, HeapIndexSource, HostShader, ScalarSource, StaticSampler, UserData,
};
use tarpon_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in a folder of `dir` from now on: the folder
/// of this translator, `None` if it cannot be opened. The folder is named
/// after what every translation of the run depends on ([`build`]), or, under
/// [`per_shader_keys`], after [`core_build`] (the per-shader options key on
/// the programs that carry them).
pub fn use_shader_cache(dir: PathBuf) -> Option<PathBuf> {
    let key = if per_shader_keys() {
        *core_build()
    } else {
        *build()
    };
    let dir = dir.join(&blake3::Hash::from(key).to_hex()[..16]);
    match Cache::open(&dir) {
        Ok(cache) => {
            tracing::info!(dir = %dir.display(), "shader cache");
            let _ = CACHE.set(cache);
            Some(dir)
        }
        Err(e) => {
            tracing::warn!(error = %e, "no shader cache");
            None
        }
    }
}

/// Shaders found in the cache and translated since the start.
pub fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What tells one set of translations from another ([`build`],
/// [`core_build`]). The warming of host pipelines keeps it beside them, so
/// that a change of the translator makes the warmed ones stale.
pub(crate) fn translation() -> [u8; 32] {
    if per_shader_keys() {
        *core_build()
    } else {
        *build()
    }
}

/// Whether each entry keys on the options its own container's translation can
/// depend on (`TARPON_SHADER_KEYS=per-shader`): an option change then
/// re-keys only the programs the option touches, not all of them. Off by
/// default until measured; the old path keys every entry on all of them.
fn per_shader_keys() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = matches!(
            std::env::var("TARPON_SHADER_KEYS").as_deref(),
            Ok("per-shader") | Ok("1")
        );
        if on {
            tracing::info!(
                "TARPON_SHADER_KEYS=per-shader: the shader cache keys each entry on the options its own program's translation can depend on ([tarpon_shader::emit::Features])"
            );
        }
        on
    })
}

/// What a translation depends on besides its container: the translator
/// (`tarpon_shader::SOURCE_HASH`: its sources, manifest, the lock file and
/// the compiler), the entry's encoding (this file's text) and the
/// translation settings (the loop limit, which a diagnostics build can
/// change at run time, and whether the host's waves are 32 lanes at most,
/// [`host_wave32`]).
fn build() -> &'static [u8; 32] {
    static BUILD: OnceLock<[u8; 32]> = OnceLock::new();
    BUILD.get_or_init(|| {
        let limit = tarpon_shader::emit::loop_limit();
        if limit != tarpon_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "TARPON_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let k = base_key(limit, host_wave32(), tarpon_shader::emit::vmem_align4());
        // The wave ticket (`TARPON_THREAD_TICKET`): the old path keys every
        // translation on it; the per-shader keys gate it on a program's
        // group ([`Features::TICKET`]).
        let k = if tarpon_shader::emit::thread_ticket() {
            let mut h = blake3::Hasher::new();
            h.update(&k);
            h.update(b"wave ticket");
            *h.finalize().as_bytes()
        } else {
            k
        };
        // Reciprocals by the host's own (`TARPON_SHADER_FAST_RCP`):
        // entries of their own, the others' keys unchanged.
        let k = if tarpon_shader::emit::fast_rcp() {
            tracing::info!(
                "v_rcp_f32 takes the host's reciprocal, not a correctly rounded division (TARPON_SHADER_FAST_RCP)"
            );
            let mut h = blake3::Hasher::new();
            h.update(&k);
            h.update(b"fast rcp");
            *h.finalize().as_bytes()
        } else {
            k
        };
        // Typed buffer views read and written as raw views
        // (`TARPON_TYPED_AS_RAW`): entries of their own, the others' keys
        // unchanged.
        let k = if tarpon_shader::emit::typed_as_raw() {
            tracing::info!("typed buffer views are made raw views, converted in the shaders (TARPON_TYPED_AS_RAW)");
            let mut h = blake3::Hasher::new();
            h.update(&k);
            h.update(b"typed as raw");
            *h.finalize().as_bytes()
        } else {
            k
        };
        // Wide ray-tracing work-list records (`TARPON_RT_ENTRY_WIDE`):
        // entries of their own, the others' keys unchanged.
        let k = if tarpon_shader::rt_entry::rt_entry_wide() {
            tracing::info!("ray-tracing work-list records are 18-bit entries (TARPON_RT_ENTRY_WIDE)");
            let mut h = blake3::Hasher::new();
            h.update(&k);
            h.update(b"rt entry wide");
            *h.finalize().as_bytes()
        } else {
            k
        };
        // 16-bit multiply-adds as native halves (`TARPON_SHADER_F16_FMA`):
        // entries of their own, the others' keys unchanged.
        let k = if tarpon_shader::emit::f16_fma() {
            tracing::info!(
                "v_fma_f16 and v_fmac_f16 run as one native half multiply-add (TARPON_SHADER_F16_FMA)"
            );
            let mut h = blake3::Hasher::new();
            h.update(&k);
            h.update(b"f16 fma");
            *h.finalize().as_bytes()
        } else {
            k
        };
        // Redundant merges (`TARPON_SHADER_SPILL`): entries of their own for
        // each level, the others' keys unchanged.
        let k = match tarpon_shader::emit::shader_spill() {
            0 => k,
            level => {
                tracing::info!(level, "TARPON_SHADER_SPILL: redundant merges taken out");
                let mut h = blake3::Hasher::new();
                h.update(&k);
                h.update(b"shader spill");
                h.update(&[level]);
                *h.finalize().as_bytes()
            }
        };
        // Guarded runs as branches (`TARPON_SHADER_GUARDS`): entries of
        // their own for each run size, the others' keys unchanged.
        let k = match tarpon_shader::emit::shader_guards() {
            0 => k,
            min => {
                tracing::info!(min, "TARPON_SHADER_GUARDS: guarded runs as branches");
                let mut h = blake3::Hasher::new();
                h.update(&k);
                h.update(b"shader guards");
                h.update(&(min as u64).to_le_bytes());
                *h.finalize().as_bytes()
            }
        };
        // Register pressure (`TARPON_SHADER_REGPRESS`): entries of their
        // own for each mask, the others' keys unchanged.
        let k = match tarpon_shader::emit::shader_regpress() {
            0 => k,
            mask => {
                tracing::info!(mask, "TARPON_SHADER_REGPRESS: register pressure passes on");
                let mut h = blake3::Hasher::new();
                h.update(&k);
                h.update(b"shader regpress");
                h.update(&[mask]);
                *h.finalize().as_bytes()
            }
        };
        // Exact shortcuts and diagnostics (`TARPON_SHADER_OPT`): entries of
        // their own for each mask, the others' keys unchanged.
        let k = match tarpon_shader::emit::shader_opt::shader_opt() {
            0 => k,
            mask => {
                tracing::info!(mask, "TARPON_SHADER_OPT: shader shortcuts on");
                let mut h = blake3::Hasher::new();
                h.update(&k);
                h.update(b"shader opt");
                h.update(&mask.to_le_bytes());
                *h.finalize().as_bytes()
            }
        };
        // Fewer integer instructions (`TARPON_SHADER_INTOPS`): entries of
        // their own for each mask, the others' keys unchanged.
        let k = match tarpon_shader::emit::intops::intops() {
            0 => k,
            mask => {
                tracing::info!(mask, "TARPON_SHADER_INTOPS: integer-op rewrites on");
                let mut h = blake3::Hasher::new();
                h.update(&k);
                h.update(b"shader intops");
                h.update(&mask.to_le_bytes());
                *h.finalize().as_bytes()
            }
        };
        // Console float rules dropped (`TARPON_SHADER_FLOATRULES`, not
        // exact): entries of their own for each mask, the others' keys
        // unchanged.
        let k = match tarpon_shader::emit::floatrules::floatrules() {
            0 => k,
            mask => {
                tracing::info!(mask, "TARPON_SHADER_FLOATRULES: console float rules dropped");
                let mut h = blake3::Hasher::new();
                h.update(&k);
                h.update(b"shader floatrules");
                h.update(&mask.to_le_bytes());
                *h.finalize().as_bytes()
            }
        };
        // Views read by their records (`TARPON_RECORDS=1`, `emit::records_abi`):
        // entries of their own, the others' keys unchanged. Both switches
        // together: the typed-as-raw key keyed again, so each of the four
        // settings has its own entries.
        // Records v2 (`TARPON_RECORDS=2`) translates otherwise again.
        if tarpon_shader::emit::records_on() {
            let mut h = blake3::Hasher::new();
            h.update(&k);
            h.update(if tarpon_shader::emit::records_v2() { b"records 2".as_slice() } else { b"records".as_slice() });
            *h.finalize().as_bytes()
        } else {
            k
        }
    })
}

/// Whether translations are for a host of 32-lane waves: the host GPU's
/// (made here if it is not yet: the cache belongs to the GPU it was filled
/// on, as the pipeline library does); none without one.
fn host_wave32() -> bool {
    #[cfg(test)]
    if std::env::var_os("TARPON_TEST_CPU_SHADER_TRANSLATION").is_some() {
        // The isolated linked-cache fixture translates without opening a D3D12 device.
        return false;
    }
    crate::host::host().is_some_and(crate::backend::HostGpu::wave32)
}

/// This file, whose `encode` and `decode` define the entries.
const ENCODING: &[u8] = include_bytes!("shader_cache.rs");

/// The translator, the entry's encoding, the loop limit, the host's waves
/// and the vmem alignment: what every translation of a run depends on
/// besides its container and the per-shader switches ([`build`],
/// [`core_build`]).
fn base_key(limit: u32, wave32: bool, vmem_align4: bool) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(tarpon_shader::SOURCE_HASH.as_bytes());
    h.update(blake3::hash(ENCODING).as_bytes());
    h.update(&limit.to_le_bytes());
    h.update(&[u8::from(wave32), u8::from(vmem_align4)]);
    *h.finalize().as_bytes()
}

/// What every translation of a run depends on besides its container and the
/// per-shader switches: [`base_key`] and the records mode. The folder of the
/// per-shader keys ([`per_shader_keys`]) is named after it, and so is every
/// entry of its path; the per-shader options themselves key on the programs
/// that carry them ([`relevant_build`]).
fn core_build() -> &'static [u8; 32] {
    static CORE: OnceLock<[u8; 32]> = OnceLock::new();
    CORE.get_or_init(|| {
        let limit = tarpon_shader::emit::loop_limit();
        let k = base_key(limit, host_wave32(), tarpon_shader::emit::vmem_align4());
        // Records mode: entries of their own, as `build` keys it.
        if tarpon_shader::emit::records_on() {
            let mut h = blake3::Hasher::new();
            h.update(&k);
            h.update(if tarpon_shader::emit::records_v2() {
                b"records 2".as_slice()
            } else {
                b"records".as_slice()
            });
            *h.finalize().as_bytes()
        } else {
            k
        }
    })
}

/// The option values one container's translation can depend on: the ones
/// every translation keys on, and the ones the container's [`Features`] name
/// (`tarpon_shader::emit`, noted at the sites where an option changes the
/// translation). An option a container does not carry stays out of its key,
/// so changing it does not re-key the container's entry.
fn relevant_build(options: &tarpon_shader::emit::Options, features: Features) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    // Every translation: the caller's constants and the per-pipeline setting.
    h.update(&[u8::from(options.view_marks)]);
    h.update(&[match options.write_marks {
        tarpon_shader::emit::WriteMarks::All => 0,
        tarpon_shader::emit::WriteMarks::HeapOnly => 1,
        tarpon_shader::emit::WriteMarks::None => 2,
    }]);
    h.update(&[u8::from(options.per_vertex_center)]);
    h.update(&[u8::from(options.thread_limits)]);
    // (Only a pair's programs carry it, so no other key moves.)
    if options.bounds_proof != tarpon_shader::emit::BoundsProof::Off {
        h.update(b"bounds proof");
        h.update(&[options.bounds_proof as u8]);
    }
    if tarpon_shader::emit::cap_barriers_refused() {
        h.update(b"cap barriers");
    }
    if tarpon_shader::emit::heap_indices_in_range() {
        h.update(b"heap indices in range");
    }
    // Redundant merges (`TARPON_SHADER_SPILL`): any program can change, so
    // every entry keys on a level other than 0.
    match tarpon_shader::emit::shader_spill() {
        0 => {}
        level => {
            h.update(b"shader spill");
            h.update(&[level]);
        }
    }
    // Guarded runs as branches (`TARPON_SHADER_GUARDS`): any program can
    // change, so every entry keys on a run size other than 0.
    match tarpon_shader::emit::shader_guards() {
        0 => {}
        min => {
            h.update(b"shader guards");
            h.update(&(min as u64).to_le_bytes());
        }
    }
    // Wide ray-tracing work-list records (`TARPON_RT_ENTRY_WIDE`): any
    // compute program can change, so every entry keys on it.
    if tarpon_shader::rt_entry::rt_entry_wide() {
        h.update(b"rt entry wide");
    }
    // Register pressure (`TARPON_SHADER_REGPRESS`): any program can
    // change, so every entry keys on a mask other than 0.
    match tarpon_shader::emit::shader_regpress() {
        0 => {}
        mask => {
            h.update(b"shader regpress");
            h.update(&[mask]);
        }
    }
    // The halves waiting for each other (`halves_paired`) is only asked for
    // a program a first attempt refused, whose recorded features need not
    // name the wave64 option: keyed unconditionally, so that the refusal
    // cached under the same key without it is not taken for its answer.
    if options.halves_paired {
        h.update(b"halves paired");
    }
    // One program's features: the option's value only where its feature is.
    let mut option = |bit: Features, on: bool, tag: &[u8]| {
        if features.contains(bit) {
            h.update(&[u8::from(on)]);
            if on {
                h.update(tag);
            }
        }
    };
    option(
        Features::F16_FMA,
        tarpon_shader::emit::f16_fma(),
        b"f16 fma",
    );
    option(Features::RCP, tarpon_shader::emit::fast_rcp(), b"fast rcp");
    option(
        Features::TYPED_RAW,
        tarpon_shader::emit::typed_as_raw(),
        b"typed as raw",
    );
    option(Features::ATOMICS, options.atomic_locks, b"atomic locks");
    option(
        Features::ATOMICS,
        options.atomic_lock_rounds,
        b"atomic lock rounds",
    );
    option(Features::ATOMICS, options.atomic_umax, b"atomic umax");
    option(Features::ATOMICS, options.racy_minmax, b"racy minmax");
    option(
        Features::BIAS,
        options.bias_as_gradients,
        b"bias as gradients",
    );
    option(Features::WAVE64, options.narrow_waves, b"narrow waves");
    option(
        Features::WAVE64,
        options.disable_literal_halves,
        b"literal halves disabled",
    );
    option(
        Features::WAVE64,
        options.halves_rendezvous,
        b"halves rendezvous",
    );
    option(
        Features::WAVE64,
        options.halves_first_meet,
        b"halves first meets",
    );
    option(
        Features::WAVE64,
        options.halves_reduce_meet,
        b"halves reduction meets",
    );
    option(
        Features::WAVE64,
        options.halves_wide_meet,
        b"halves wide meets",
    );
    option(
        Features::WAVE64,
        options.halves_free_flow,
        b"halves free flow",
    );
    if options.halves_exchange != 0 {
        option(Features::WAVE64, true, &[b'x', options.halves_exchange]);
    }
    option(
        Features::TICKET,
        tarpon_shader::emit::thread_ticket(),
        b"wave ticket",
    );
    option(
        Features::UAV_SIZE,
        options.uav_size_level0,
        b"uav size level 0",
    );
    option(
        Features::ROOT_VIEW,
        tarpon_shader::emit::root_bounds(),
        b"root view bounds",
    );
    // The shortcut mask, for the programs a bit can change.
    if features.contains(Features::OPT) {
        h.update(b"shader opt");
        h.update(&tarpon_shader::emit::shader_opt::shader_opt().to_le_bytes());
    }
    // The integer-op rewrites (`TARPON_SHADER_INTOPS`), for the programs
    // a bit can change.
    if features.contains(Features::INTOPS) {
        let mask = tarpon_shader::emit::intops::intops();
        if mask != 0 {
            h.update(b"shader intops");
            h.update(&mask.to_le_bytes());
        }
    }
    // The dropped console float rules (`TARPON_SHADER_FLOATRULES`), for
    // the programs a bit can change.
    if features.contains(Features::FLOATRULES) {
        let mask = tarpon_shader::emit::floatrules::floatrules();
        if mask != 0 {
            h.update(b"shader floatrules");
            h.update(&mask.to_le_bytes());
        }
    }
    *h.finalize().as_bytes()
}

/// Whether translations put 64-bit image atomics under locks: under Wine,
/// whose D3DMetal claims the atomics and leaves the texels untouched.
/// `TARPON_ATOMIC_LOCKS=0` or `1` overrides.
fn atomic_locks() -> bool {
    static LOCKS: OnceLock<bool> = OnceLock::new();
    *LOCKS.get_or_init(|| match std::env::var("TARPON_ATOMIC_LOCKS").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// The write marks [`TARPON_DIRECT_WRITE_MARKS`] forces, if it names one
/// (`emit`, "Write marks"): `heap-only` leaves the tables' views unmarked,
/// `none` leaves every write unmarked (D2 step 3 of the plan: a program
/// whose written views are all read in place), anything else marks all, as
/// today. Unset, each pipeline's marks are decided from the views' kinds
/// ([`per_pipeline_write_marks`]); the morning's `d2s3-new` run measures
/// whether the top four are such programs at all.
pub(crate) fn write_marks_override() -> Option<tarpon_shader::emit::WriteMarks> {
    static MARKS: OnceLock<Option<tarpon_shader::emit::WriteMarks>> = OnceLock::new();
    *MARKS.get_or_init(
        || match std::env::var("TARPON_DIRECT_WRITE_MARKS").as_deref() {
            Ok("heap-only") => Some(tarpon_shader::emit::WriteMarks::HeapOnly),
            Ok("none") => Some(tarpon_shader::emit::WriteMarks::None),
            Ok(_) => Some(tarpon_shader::emit::WriteMarks::All),
            Err(_) => None,
        },
    )
}

/// The marks a container's pipeline needs (D2 step 3 of the plan): the
/// marks' per-store atomics exist for the copy-back of host copies, and a
/// program that writes no unordered view at all — or whose written
/// unordered views all have no host copy (read in place, zero copy) —
/// copies nothing back, and the marks are no cost of it
/// ([`WriteMarks::None`]). A written unordered view and a host copy
/// somewhere in the current views: `All`; no unordered view recorded yet
/// (a pipeline made before the title binds its first heap): `All` too,
/// the state is unknown. Which written view has the copy is a per-slot
/// fact of the dispatch, and narrowing it further is the follow-up. An
/// unknown (a tracking failure, a second program in the container, a
/// container that does not parse) keeps `All`, as today.
pub(crate) fn per_pipeline_write_marks(container: &[u8]) -> tarpon_shader::emit::WriteMarks {
    let Ok(c) = tarpon_shader::Container::parse(container) else {
        return tarpon_shader::emit::WriteMarks::All;
    };
    let Some(part) = c
        .part(tarpon_shader::FourCC::DXIL)
        .or(c.part(tarpon_shader::FourCC::ACCC))
    else {
        return tarpon_shader::emit::WriteMarks::All;
    };
    let Ok(programs) = tarpon_shader::native_programs(part.data) else {
        return tarpon_shader::emit::WriteMarks::All;
    };
    let Some(program) = programs.iter().find(|p| {
        matches!(
            p.stage,
            HwStage::Vs | HwStage::Ps | HwStage::Ms | HwStage::Cs
        )
    }) else {
        return tarpon_shader::emit::WriteMarks::All;
    };
    if programs.len() > 1 {
        // Another stage in the container could store through a shared view.
        return tarpon_shader::emit::WriteMarks::All;
    }
    let (written, unknown) = crate::pipeline::written_used(program, &program.used);
    let writes_uav = unknown
        || written
            .iter()
            .zip(&program.used)
            .any(|(&w, u)| w && u.kind == tarpon_shader::ResourceType::Uav);
    marks_for(writes_uav, crate::descriptor::uav_host_copy_state())
}

/// The marks [`per_pipeline_write_marks`] decides from the two facts it
/// knows: whether the container writes an unordered view, and what the
/// current unordered views say about host copies ([`None`]: none recorded
/// yet — a pipeline made before the title binds its first heap). Nothing
/// written: [`WriteMarks::None`]. Written and the state unknown or a host
/// copy somewhere: `All` (which written view has the copy is a per-slot
/// fact of the dispatch, and narrowing it further is the follow-up).
/// Written and every current view read in place: `None`, the plan's
/// per-pipeline decision; a view changing kind after the pipeline is the
/// staleness edge.
fn marks_for(writes_uav: bool, host_copy_uav: Option<bool>) -> tarpon_shader::emit::WriteMarks {
    if writes_uav && host_copy_uav.unwrap_or(true) {
        tarpon_shader::emit::WriteMarks::All
    } else {
        tarpon_shader::emit::WriteMarks::None
    }
}

/// Whether the lanes of a wave first try their 64-bit atomics' locks in
/// rounds before the lanes still not done take turns (`emit`, "Atomic
/// locks"; #240): wherever [`atomic_locks`] are on. In the game the rounds
/// took a world frame from 7.9 to 2.5 s on an M2 Max, from 5.29 to 0.71 s
/// on an M4 Pro and from 2.9 to 0.88 s on an M4, and left no GPU resets.
/// `TARPON_ATOMIC_LOCK_ROUNDS=0` goes back to the turns alone.
fn atomic_lock_rounds() -> bool {
    static ROUNDS: OnceLock<bool> = OnceLock::new();
    *ROUNDS.get_or_init(|| {
        let var = std::env::var("TARPON_ATOMIC_LOCK_ROUNDS").ok();
        rounds_on(atomic_locks(), var.as_deref())
    })
}

/// Whether a glc-clear 64-bit `umax` first reduces each texel's lanes of
/// a wave to their maximum key, one representative locking (`emit`,
/// "Atomic locks"; #240): opt-in while it is measured,
/// `TARPON_ATOMIC_UMAX=1`. Only with [`atomic_lock_rounds`].
fn atomic_umax() -> bool {
    static UMAX: OnceLock<bool> = OnceLock::new();
    *UMAX.get_or_init(|| {
        atomic_lock_rounds() && std::env::var("TARPON_ATOMIC_UMAX").as_deref() == Ok("1")
    })
}

/// Whether a compute or mesh program's glc-clear 64-bit min or max runs
/// without its lock (`tarpon_shader::emit::Options::racy_minmax`):
/// `TARPON_ATOMIC_RACY=1`, opt-in. On an M1 Max the hair visibility pass
/// (`CS_VisHair`) costs ~158 ms of a ~517 ms GPU frame (leaving the pass
/// out), and without the locks the frame took ~29 ms less GPU
/// (docs/m1-max.md, 2026-11-27). Only with [`atomic_locks`].
fn racy_minmax() -> bool {
    static RACY: OnceLock<bool> = OnceLock::new();
    *RACY.get_or_init(|| {
        let on = atomic_locks() && crate::switch::on("TARPON_ATOMIC_RACY");
        if on {
            tracing::info!("TARPON_ATOMIC_RACY=1: compute programs' 64-bit min/max without locks");
        }
        on
    })
}

/// The rounds, given whether the locks are on and
/// `TARPON_ATOMIC_LOCK_ROUNDS`: on with the locks unless it is `0`.
fn rounds_on(locks: bool, var: Option<&str>) -> bool {
    locks && var != Some("0")
}

/// Whether compute shaders' biased samples run as scaled gradient samples:
/// under Wine, whose D3DMetal ignores the bias there (#30).
/// `TARPON_BIAS_AS_GRADIENTS=0` or `1` overrides.
fn bias_as_gradients() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(
        || match std::env::var("TARPON_BIAS_AS_GRADIENTS").as_deref() {
            Ok("0") => false,
            Ok("1") => true,
            _ => under_wine(),
        },
    )
}

/// Whether translations take wave64 programs to run in 32-lane host waves:
/// under Wine, whose D3DMetal reports 32 lanes and ignores `WaveSize(64)`.
/// `TARPON_NARROW_WAVES=0` or `1` overrides. Also what the offline
/// `translate --wave32` follows, so its results match `run`'s.
pub fn narrow_waves() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("TARPON_NARROW_WAVES").as_deref() {
        Ok("0") => false,
        Ok("1") => true,
        _ => under_wine(),
    })
}

/// Whether the two 32-lane halves of a console wave64 pass each other
/// values in divergent code by waiting for each other on group-shared
/// memory (`tarpon_shader::emit::Options::halves_rendezvous`): on, wherever
/// programs run in halves. `TARPON_HALVES_RENDEZVOUS=0` goes back to
/// refusing such programs.
fn halves_rendezvous() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_HALVES_RENDEZVOUS").as_deref() != Ok("0"))
}

/// `TARPON_HALVES_FIRST_MEET=1`: first-lane reads in divergent code meet
/// between the halves too (`tarpon_shader::emit::Options::halves_first_meet`).
fn halves_first_meet() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_HALVES_FIRST_MEET"))
}

/// `TARPON_HALVES_REDUCE_MEET=1`: whole-wave reductions in divergent code
/// meet between the halves too
/// (`tarpon_shader::emit::Options::halves_reduce_meet`).
fn halves_reduce_meet() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_HALVES_REDUCE_MEET"))
}

/// `TARPON_HALVES_WIDE_MEET=1`: the halves meet downstream of a divergent
/// region's cycles too (`tarpon_shader::emit::Options::halves_wide_meet`).
fn halves_wide_meet() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("TARPON_HALVES_WIDE_MEET"))
}

/// Whether a program of several console waves that no other form translates
/// is tried with each wave's halves waiting for each other
/// (`tarpon_shader::emit::Options::halves_paired`, `lower::pair`): on,
/// wherever programs run in halves. `TARPON_HALVES_PAIRED=0` goes back to
/// refusing such programs (their dispatches are then dropped). The integrated
/// load hangs of 14 Dec were not the pairing (a run without it hung too).
fn halves_paired_wanted() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_HALVES_PAIRED").as_deref() != Ok("0"))
}

/// Whether wave64 compute shaders whose group is one console wave (33 to 64
/// threads) keep only the per-lane translation.
fn literal_halves_disabled() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| std::env::var("TARPON_LITERAL_HALVES").as_deref() == Ok("0"))
}

/// Whether a size query on a writable image asks for level 0 in every
/// program (`Options::uav_size_level0`): only with
/// `TARPON_UAV_SIZE_LEVEL0=1`. D3DMetal answers the undefined level DXC
/// writes with a size of 0, so a program that computes with that size
/// goes wrong: the title's shadow min/max program (`07f451a14b13fecb`)
/// writes one flat value and sun shadows get 16x16-tile edges. Level 0
/// in every program also changed the TAA disocclusion mask (speckles on
/// skin), so a list of shader hashes instead of `1` turns it on for those
/// programs only ([`uav_size_level0_for`]).
fn uav_size_level0() -> bool {
    uav_size_rule().0
}

/// Whether the program in `container` gets the level-0 size query: with
/// `TARPON_UAV_SIZE_LEVEL0=1`, or when the variable lists its hash (16
/// digits, as the log prints shader hashes; several with commas).
fn uav_size_level0_for(container: &[u8]) -> bool {
    let (all, only) = uav_size_rule();
    *all || (!only.is_empty() && only.contains(&blake3::hash(container).to_hex()[..16].to_owned()))
}

fn uav_size_rule() -> &'static (bool, Vec<String>) {
    static RULE: OnceLock<(bool, Vec<String>)> = OnceLock::new();
    RULE.get_or_init(|| {
        let rule = uav_size(std::env::var("TARPON_UAV_SIZE_LEVEL0").ok().as_deref());
        if rule.0 {
            tracing::info!("TARPON_UAV_SIZE_LEVEL0=1: size queries on writable images ask for level 0");
        } else if !rule.1.is_empty() {
            tracing::info!(
                programs = ?rule.1,
                "TARPON_UAV_SIZE_LEVEL0: size queries on writable images ask for level 0 in these programs only"
            );
        }
        rule
    })
}

/// `TARPON_UAV_SIZE_LEVEL0`'s rule: `1` is every program; a list of
/// 16-digit shader hashes is those programs; anything else is off.
fn uav_size(value: Option<&str>) -> (bool, Vec<String>) {
    let value = value.unwrap_or_default().trim();
    if value == "1" {
        return (true, Vec::new());
    }
    let hashes: Vec<String> = value
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .collect();
    if hashes
        .iter()
        .all(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        (false, hashes)
    } else {
        (false, Vec::new())
    }
}

/// Whether this runs under Wine (on a Mac: D3DMetal's D3D12).
#[cfg(windows)]
pub(crate) fn under_wine() -> bool {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: ntdll is always loaded; both names end with a NUL.
    unsafe {
        GetProcAddress(
            GetModuleHandleA(c"ntdll.dll".as_ptr().cast()),
            c"wine_get_version".as_ptr().cast(),
        )
    }
    .is_some()
}

#[cfg(not(windows))]
pub(crate) fn under_wine() -> bool {
    false
}

/// [`build`] for translations with host workarounds (atomic locks, their
/// rounds and umax reduction, bias as gradients, narrow waves, level-0
/// size queries on writable images, literal halves, and unclamped heap
/// indices): their own cache entries, one per combination.
pub(crate) fn translation_build(options: tarpon_shader::emit::Options) -> &'static [u8; 32] {
    // Free-flow halves (`TARPON_SHADER_WAVE=meet`): their own entries,
    // keyed over the same translation without it.
    if options.halves_free_flow {
        type Free = std::collections::HashMap<[u8; 32], &'static [u8; 32]>;
        static FREE: OnceLock<Mutex<Free>> = OnceLock::new();
        let plain = translation_build(tarpon_shader::emit::Options {
            halves_free_flow: false,
            ..options
        });
        let mut keyed = FREE
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        return keyed.entry(*plain).or_insert_with(|| {
            let mut h = blake3::Hasher::new();
            h.update(plain);
            h.update(b"halves free flow");
            Box::leak(Box::new(*h.finalize().as_bytes()))
        });
    }
    // The programs of a bounds-proof pair: their own entries, one per form
    // (`tarpon_shader::emit::BoundsProof`), keyed as the same translation
    // without it.
    if options.bounds_proof != tarpon_shader::emit::BoundsProof::Off {
        static PAIR: [OnceLock<[u8; 32]>; 2] = [const { OnceLock::new() }; 2];
        let form = options.bounds_proof as usize - 1;
        return PAIR[form].get_or_init(|| {
            let plain = tarpon_shader::emit::Options {
                bounds_proof: tarpon_shader::emit::BoundsProof::Off,
                ..options
            };
            let mut h = blake3::Hasher::new();
            h.update(translation_build(plain));
            h.update(b"bounds proof");
            h.update(&[form as u8]);
            *h.finalize().as_bytes()
        });
    }
    // The halves waiting for each other (`halves_paired`): their own entries,
    // keyed over the same translation without it.
    if options.halves_paired {
        type Paired = std::collections::HashMap<[u8; 32], &'static [u8; 32]>;
        static PAIRED: OnceLock<Mutex<Paired>> = OnceLock::new();
        let plain = translation_build(tarpon_shader::emit::Options {
            halves_paired: false,
            ..options
        });
        let mut keyed = PAIRED
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        return keyed.entry(*plain).or_insert_with(|| {
            let mut h = blake3::Hasher::new();
            h.update(plain);
            h.update(b"halves paired");
            Box::leak(Box::new(*h.finalize().as_bytes()))
        });
    }
    // A ray-query translation keys on that over the key of the same options without it.
    if options.rt_query {
        #[allow(clippy::type_complexity)]
        static KEYED: OnceLock<
            Mutex<std::collections::HashMap<(bool, [u8; 32]), &'static [u8; 32]>>,
        > = OnceLock::new();
        let plain = translation_build(tarpon_shader::emit::Options {
            rt_query: false,
            rt_alpha: false,
            ..options
        });
        let mut keyed = KEYED
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        return keyed.entry((options.rt_alpha, *plain)).or_insert_with(|| {
            let mut h = blake3::Hasher::new();
            h.update(plain);
            h.update(b"rt query");
            if options.rt_alpha {
                // The alpha-exact translation (`TARPON_RT_ALPHA`) is another program.
                h.update(b" alpha");
            }
            // (the diagnostic slot resolution makes another translation)
            h.update(&[u8::from(tarpon_shader::rtslots::resolve_by_hash())]);
            Box::leak(Box::new(*h.finalize().as_bytes()))
        });
    }
    // A halves-exchange variant (`TARPON_SHADER2`) keys on its bits over
    // the key of the same options without it.
    if options.halves_exchange != 0 {
        type Variants = std::collections::HashMap<(u8, [u8; 32]), &'static [u8; 32]>;
        static VARIANTS: OnceLock<Mutex<Variants>> = OnceLock::new();
        let plain = translation_build(tarpon_shader::emit::Options {
            halves_exchange: 0,
            depth_bounds: false,
            ..options
        });
        let mut keyed = VARIANTS
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        return keyed
            .entry((options.halves_exchange, *plain))
            .or_insert_with(|| {
                let mut h = blake3::Hasher::new();
                h.update(plain);
                h.update(b"halves exchange");
                h.update(&[options.halves_exchange]);
                Box::leak(Box::new(*h.finalize().as_bytes()))
            });
    }
    let locks = options.atomic_locks;
    let bias = options.bias_as_gradients;
    let narrow = options.narrow_waves;
    let rounds = locks && options.atomic_lock_rounds;
    let umax = rounds && options.atomic_umax;
    let racy = locks && options.racy_minmax;
    let uav_level0 = options.uav_size_level0;
    let no_literal = options.host_wave32 && options.disable_literal_halves;
    // Only where programs run in halves does the rendezvous change them.
    let apart = options.host_wave32 && !options.halves_rendezvous;
    let cap_barriers = tarpon_shader::emit::cap_barriers_refused();
    let root_bounds = tarpon_shader::emit::root_bounds();
    let heap_in_range = tarpon_shader::emit::heap_indices_in_range();
    let limits = options.thread_limits;
    let first_meet = options.host_wave32 && options.halves_rendezvous && options.halves_first_meet;
    let reduce_meet =
        options.host_wave32 && options.halves_rendezvous && options.halves_reduce_meet;
    let wide_meet = options.host_wave32 && options.halves_rendezvous && options.halves_wide_meet;
    if !locks
        && !bias
        && !narrow
        && !no_literal
        && !uav_level0
        && !apart
        && !cap_barriers
        && !heap_in_range
        && !root_bounds
        && !limits
        && !first_meet
        && !reduce_meet
        && !wide_meet
    {
        return build();
    }
    static BUILDS: [OnceLock<[u8; 32]>; 65536] = [const { OnceLock::new() }; 65536];
    let n = usize::from(locks)
        | usize::from(bias) << 1
        | usize::from(narrow) << 2
        | usize::from(rounds) << 3
        | usize::from(umax) << 4
        | usize::from(no_literal) << 5
        | usize::from(uav_level0) << 6
        | usize::from(apart) << 7
        | usize::from(cap_barriers) << 8
        | usize::from(limits) << 9
        | usize::from(racy) << 10
        | usize::from(first_meet) << 11
        | usize::from(root_bounds) << 12
        | usize::from(reduce_meet) << 13
        | usize::from(wide_meet) << 14
        | usize::from(heap_in_range) << 15;
    BUILDS[n].get_or_init(|| {
        let mut h = blake3::Hasher::new();
        h.update(build());
        if locks {
            h.update(b"atomic locks");
        }
        if rounds {
            h.update(b"atomic lock rounds");
        }
        if umax {
            h.update(b"atomic umax");
        }
        if racy {
            h.update(b"racy minmax");
        }
        if bias {
            h.update(b"bias as gradients");
        }
        if narrow {
            h.update(b"narrow waves");
        }
        if uav_level0 {
            h.update(b"uav size level 0");
        }
        if no_literal {
            h.update(b"literal halves disabled");
        }
        if apart {
            h.update(b"no halves rendezvous");
        }
        if first_meet {
            h.update(b"halves first-lane meets");
        }
        if reduce_meet {
            h.update(b"halves reduction meets");
        }
        if wide_meet {
            h.update(b"halves wide meets");
        }
        if cap_barriers {
            h.update(b"cap barriers refused");
        }
        if heap_in_range {
            h.update(b"heap indices in range");
        }
        if limits {
            h.update(b"thread limits");
        }
        if root_bounds {
            h.update(b"root view bounds");
        }
        *h.finalize().as_bytes()
    })
}

/// The options of the free-flow halves (`TARPON_SHADER_WAVE=meet`,
/// [`tarpon_shader::emit::Options::halves_free_flow`]) for a translation
/// asked for with `options`, or none: the switch is off, the host's waves
/// are not 32 lanes, the halves may not meet, or `options` already are.
fn free_flow(options: tarpon_shader::emit::Options) -> Option<tarpon_shader::emit::Options> {
    free_flow_when(tarpon_shader::emit::shader_wave(), options)
}

/// Whether the program in `container` keeps the predicated halves under
/// `TARPON_SHADER_WAVE=meet`: `TARPON_SHADER_WAVE_KEEP` lists its hash
/// (16 digits, as the log prints shader hashes; several with commas).
/// For programs the free flow makes slower (f27e6827's `14264103296aa43a`:
/// 24 us, its meets cost more than the predication).
fn wave_kept(container: &[u8]) -> bool {
    static KEEP: OnceLock<Vec<String>> = OnceLock::new();
    let keep = KEEP
        .get_or_init(|| wave_keep_list(std::env::var("TARPON_SHADER_WAVE_KEEP").ok().as_deref()));
    !keep.is_empty() && keep.contains(&blake3::hash(container).to_hex()[..16].to_owned())
}

/// `TARPON_SHADER_WAVE_KEEP`'s list: 16-digit hashes; a list with a
/// wrong entry is no list.
fn wave_keep_list(value: Option<&str>) -> Vec<String> {
    let value = value.unwrap_or_default().trim();
    if value.is_empty() {
        return Vec::new();
    }
    let hashes: Vec<String> = value
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .collect();
    if hashes
        .iter()
        .all(|h| h.len() == 16 && h.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        hashes
    } else {
        Vec::new()
    }
}

/// [`free_flow`] with the switch's value given.
fn free_flow_when(
    on: bool,
    options: tarpon_shader::emit::Options,
) -> Option<tarpon_shader::emit::Options> {
    (on && options.host_wave32 && options.halves_rendezvous && !options.halves_free_flow).then_some(
        tarpon_shader::emit::Options {
            halves_free_flow: true,
            halves_first_meet: true,
            halves_reduce_meet: true,
            halves_wide_meet: true,
            ..options
        },
    )
}

/// `TARPON_RT_QUERY=1` (off by default): the traversal loops of the ray-tracing
/// programs become any-hit ray queries over the structure the host binds at
/// `tarpon_shader::emit::TLAS_VIEW` (`tarpon_shader::rtlower`).
pub fn rt_query() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_RT_QUERY").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("TARPON_RT_QUERY=1: traversal loops of the known shape become ray queries over the Metal top level; other ray passes stay skipped");
        }
        on
    })
}

/// `TARPON_RT_ALPHA=1` (off by default, with `TARPON_RT_QUERY=1`): the ray-pass programs run on Metal's candidates with
/// every triangle a candidate, so the title's own leaf code (alpha test of non-opaque geometry, face culling,
/// instance masks and flags) decides, instead of a forced-opaque query that commits alpha-tested geometry as solid;
/// the Metal bottom levels carry the title's per-geometry opaque flags (`tarponmsc-unix` `rt_gather`).
pub fn rt_alpha() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("TARPON_RT_ALPHA").is_ok_and(|v| v.trim() == "1");
        if on {
            tracing::info!("TARPON_RT_ALPHA=1: ray-pass programs use the candidate loop first (the title decides alpha, culling and masks); bottom levels carry the title's opaque flags");
        }
        on
    })
}

pub(crate) fn runtime_options() -> tarpon_shader::emit::Options {
    // Writes through views mark their pages: copy-backs compare only those
    // (`crate::shadow::copy_back_marks`).
    // Under Wine (D3DMetal), 64-bit image atomics run under locks: its own
    // leave the texels untouched (`emit`, "Atomic locks"). On a host of
    // 32-lane waves, wave64 programs run in halves (`build` keys on it).
    tarpon_shader::emit::Options {
        view_marks: true,
        write_marks: write_marks_override().unwrap_or(tarpon_shader::emit::WriteMarks::All),
        atomic_locks: atomic_locks(),
        atomic_lock_rounds: atomic_lock_rounds(),
        atomic_umax: atomic_umax(),
        racy_minmax: racy_minmax(),
        bias_as_gradients: bias_as_gradients(),
        host_wave32: host_wave32(),
        narrow_waves: narrow_waves(),
        disable_literal_halves: literal_halves_disabled(),
        per_vertex_center: false,
        uav_size_level0: uav_size_level0(),
        halves_rendezvous: halves_rendezvous(),
        halves_first_meet: halves_first_meet(),
        halves_reduce_meet: halves_reduce_meet(),
        halves_wide_meet: halves_wide_meet(),
        halves_paired: false,
        halves_free_flow: false,
        halves_exchange: 0,
        depth_bounds: false,
        // Set per container, where it has a walk to replace (`host_shader_with`): the key of every other
        // translation, the prebuilt pipeline list included, stays what it was without ray tracing.
        rt_query: false,
        rt_alpha: false,
        // Only for the pipelines a dispatch counted in threads needs it
        // for (`crate::pipeline::thread_limited`).
        thread_limits: false,
        // Only for the pipelines of a pair (`crate::pipeline::bounds_pair`).
        bounds_proof: tarpon_shader::emit::BoundsProof::Off,
    }
}

/// The translation of a console shader container, from the cache when
/// there is one, and whether it came from there.
pub fn host_shader(container: &[u8]) -> (Result<HostShader, String>, bool) {
    host_shader_with(container, runtime_options())
}

/// Whether a refusal may hide a first-lane read in divergent code, the one
/// thing [`Options::halves_first_meet`] changes
/// (`tarpon_shader::emit::lower::halves::FIRST_ACROSS`): the reason names
/// one, or it is the whole-wave form's own (`lower::retry`), tried after the
/// form that splits the halves refused, whose own reason it replaces. A
/// reason that names a lane mask or a reduction is left alone: the meet form
/// does not change those.
fn first_lane_may_meet(why: &str) -> bool {
    why.contains("a first-lane read of a value that may differ between 32-lane halves")
        || why.contains("literal wave64 halves")
}

/// Whether the fallback tries again at all: on, unless
/// `TARPON_HALVES_FIRST_MEET=0` turns it off (the switch's own `1` makes
/// every translation meet from the first attempt, in [`halves_first_meet`]).
fn meeting_first_lanes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("TARPON_HALVES_FIRST_MEET").as_deref() != Ok("0"))
}

/// Whether a refusal names a whole-wave reduction or prefix in divergent
/// code across the halves, which [`Options::halves_reduce_meet`] changes
/// (`tarpon_shader::emit::lower::halves`, "a wave reduction over both
/// 32-lane halves").
fn reduction_may_meet(why: &str) -> bool {
    why.contains("a wave reduction over both 32-lane halves")
}

/// Whether a refusal names a lane mask read as data, which a ballot's site
/// downstream of a loop in a divergent region, or in a region inside
/// another, refuses for until [`Options::halves_wide_meet`] lets the halves
/// meet there (`tarpon_shader::emit::lower::meet`, "Wide meets").
fn lane_mask_may_meet(why: &str) -> bool {
    why.contains("a lane mask read as data")
}

/// Whether the fallback's second attempt has reductions meet: while
/// `TARPON_HALVES_REDUCE_MEET` is not set. Set, it says itself which
/// programs meet: `1` every one from the first attempt, a list of hashes
/// those alone (to find the program a meet breaks), `0` none.
fn meeting_reductions() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_HALVES_REDUCE_MEET").is_none())
}

/// Whether the fallback's second attempt has the halves meet in wide
/// regions too: while `TARPON_HALVES_WIDE_MEET` is not set (set, it
/// decides alone, as [`halves_wide_meet`]).
fn meeting_wide() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TARPON_HALVES_WIDE_MEET").is_none())
}

/// The options to translate a program refused for `why` with once more, or
/// none. First its first-lane reads meeting between the halves where the
/// reason may hide one (`first_lanes`: [`meeting_first_lanes`]). Then, for
/// a reduction across the halves, a lane mask read as data, or a first-lane
/// read the first attempt left, its reductions (`reductions`:
/// [`meeting_reductions`]) and its sites in wide regions (`wide`:
/// [`meeting_wide`]) meeting too, with its first-lane reads: a program's
/// next refusal is often another of these (GTA VI's tiled sun shadows:
/// `CS_ShadowRenderTiledCascadesCBPPPC` refuses for a first-lane read, then
/// for a lane mask past a loop, then for a reduction). Each answer turns
/// more meets on, so a caller that asks again with each refusal stops.
fn meet_again(
    why: &str,
    options: tarpon_shader::emit::Options,
    first_lanes: bool,
    reductions: bool,
    wide: bool,
) -> Option<tarpon_shader::emit::Options> {
    // Programs not split into halves have nothing to meet.
    if !options.host_wave32 || !options.halves_rendezvous {
        return None;
    }
    if first_lanes && !options.halves_first_meet && first_lane_may_meet(why) {
        return Some(tarpon_shader::emit::Options {
            halves_first_meet: true,
            ..options
        });
    }
    let first = options.halves_first_meet || first_lanes;
    let reduce = options.halves_reduce_meet || reductions;
    let wide = options.halves_wide_meet || wide;
    let more = (reduce && !options.halves_reduce_meet) || (wide && !options.halves_wide_meet);
    let may =
        reduction_may_meet(why) || lane_mask_may_meet(why) || (first && first_lane_may_meet(why));
    if more && may {
        return Some(tarpon_shader::emit::Options {
            halves_first_meet: first,
            halves_reduce_meet: reduce,
            halves_wide_meet: wide,
            ..options
        });
    }
    None
}

/// [`host_shader`] and, where that refuses a wave64 program for a first-lane
/// read, a whole-wave reduction or a lane mask in divergent code, the
/// translation of its first-lane reads ([`Options::halves_first_meet`]) and
/// then also its reductions ([`Options::halves_reduce_meet`]) and its sites
/// in wide regions ([`Options::halves_wide_meet`]) meeting between the
/// halves ([`meet_again`]).
///
/// A program that refuses has no host pipeline, and every draw and every
/// `ExecuteIndirect` that names its pipeline is dropped whole
/// (`crate::pipeline::host_pipeline`, [`crate::draw`], [`crate::list`]); the
/// mac fork (64bitmango) translated such programs instead
/// (kept at the console's wave size where it could not halve them), so its
/// pipelines exist and their executions run. The meet form lays the two
/// halves' first-lane reads out on group-shared memory as a lane mask's
/// ballot already is (`tarpon_shader::emit::lower::meet`), with the
/// console's first active lane: the lower half's first lane there, else the
/// upper half's; a reduction's halves each reduce their own lanes and meet
/// on the results there, a half with no lane there giving the identity. A
/// program whose halves still cannot meet refuses as before, and its draws
/// stay dropped. Programs that translate without meets are not touched.
pub fn host_shader_meeting_first_lanes(container: &[u8]) -> (Result<HostShader, String>, bool) {
    let (first, cached) = host_shader(container);
    let Err(why) = &first else {
        return (first, cached);
    };
    let mut why = why.clone();
    let mut options = runtime_options();
    while let Some(next) = meet_again(
        &why,
        options,
        meeting_first_lanes(),
        meeting_reductions(),
        meeting_wide(),
    ) {
        options = next;
        match host_shader_with(container, options) {
            (Ok(meeting), cached_meeting) => {
                say_meeting(container, options);
                return (Ok(meeting), cached_meeting);
            }
            (Err(again), _) => why = again,
        }
    }
    // A program of several console waves whose waves take different paths
    // has no block where a group barrier can pass values between a wave's
    // halves: they wait for each other on group-shared words instead.
    if halves_paired_wanted() && options.host_wave32 && options.halves_rendezvous {
        let paired = tarpon_shader::emit::Options {
            halves_paired: true,
            ..options
        };
        if let (Ok(made), cached_paired) = host_shader_with(container, paired) {
            let hash = blake3::hash(container).to_hex()[..16].to_owned();
            tracing::info!(
                hash,
                "a first-lane read, lane mask or lane read in divergent code waits for the other half of its wave: the program runs"
            );
            return (Ok(made), cached_paired);
        }
    }
    (first, cached)
}

/// Once per program: the run's log says which refused programs now run,
/// and with which meets.
fn say_meeting(container: &[u8], options: tarpon_shader::emit::Options) {
    static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let hash = blake3::hash(container).to_hex()[..16].to_owned();
    let first_time = {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.contains(&hash) {
            false
        } else {
            said.push(hash.clone());
            true
        }
    };
    if !first_time {
        return;
    }
    if options.halves_reduce_meet || options.halves_wide_meet {
        tracing::info!(
            hash,
            reductions = options.halves_reduce_meet,
            wide = options.halves_wide_meet,
            "reductions and wide regions in divergent code meet between the halves: the program runs"
        );
    } else {
        tracing::info!(
            hash,
            "a first-lane read in divergent code meets between the halves: the program runs"
        );
    }
}

/// [`host_shader`] made as `options` say (cached under their own key); with
/// `TARPON_SHADER2` on, a program of the allow-list is made as its variant
/// says instead ([`crate::shader2`]), and any failure of the variant leaves
/// the translation the options give.
/// Whether `container` has a BVH node test, remembered by the container's digest.
pub(crate) fn container_has_walk(container: &[u8]) -> bool {
    static SEEN: OnceLock<Mutex<std::collections::HashMap<[u8; 32], bool>>> = OnceLock::new();
    let digest = *blake3::hash(container).as_bytes();
    let mut seen = SEEN
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *seen
        .entry(digest)
        .or_insert_with(|| tarpon_shader::emit::has_bvh_walk(container))
}

/// Says once per container what the ray-query translation made of its walk: lowered (which form) or the plain
/// walk and why (`rt: <hash> <name> lowered (...) / plain walk (...)`), so a run shows every walk program's fate.
fn log_rt_verdict(container: &[u8]) {
    static SAID: OnceLock<Mutex<std::collections::HashSet<[u8; 32]>>> = OnceLock::new();
    let full = *blake3::hash(container).as_bytes();
    if !SAID
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(full)
    {
        return;
    }
    // The program's name as its container holds it: the first `CS_` identifier.
    let name = container
        .windows(3)
        .position(|w| w == b"CS_")
        .map(|at| {
            let rest = &container[at..];
            let end = rest
                .iter()
                .position(|b| !(b.is_ascii_alphanumeric() || *b == b'_'))
                .unwrap_or(rest.len());
            String::from_utf8_lossy(&rest[..end]).into_owned()
        })
        .unwrap_or_default();
    // A translation taken from the cache has no verdict of this run: the analysis says what it was made of.
    let verdict = tarpon_shader::emit::rt_verdict(container).unwrap_or_else(|| {
        match tarpon_shader::emit::rt_query_check(container) {
            Ok(()) => "lowered (from the translation cache; analysis: lowerable)".to_owned(),
            Err(why) => format!("plain walk (from the translation cache; analysis: {why})"),
        }
    });
    tracing::info!(
        "rt: {} {name} {verdict}",
        &blake3::Hash::from(full).to_hex()[..16]
    );
}

/// `TARPON_RT_QUERY_PLAIN=<hash>[,<hash>..]` (diagnostic, off by default): the programs whose first 16 hex digits of
/// the container's blake3 (the hash `rt: ` log lines print) are listed keep their plain walk over the exact BVH
/// instead of the ray query, to tell a lowering fault from a data fault by running the title's own traversal.
fn rt_query_plain(container: &[u8]) -> bool {
    static LIST: OnceLock<Vec<String>> = OnceLock::new();
    let list = LIST.get_or_init(|| {
        std::env::var("TARPON_RT_QUERY_PLAIN")
            .map(|v| {
                v.split(',')
                    .map(|x| x.trim().to_ascii_lowercase())
                    .filter(|x| !x.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    });
    if list.is_empty() {
        return false;
    }
    let hex = blake3::hash(container).to_hex();
    list.iter().any(|h| hex.starts_with(h.as_str()))
}

pub(crate) fn host_shader_with(
    container: &[u8],
    options: tarpon_shader::emit::Options,
) -> (Result<HostShader, String>, bool) {
    // `TARPON_RT_QUERY=1`: only a container with a BVH walk is translated (and keyed) with the ray query.
    let options = if rt_query()
        && !options.rt_query
        && container_has_walk(container)
        && !rt_query_plain(container)
    {
        tarpon_shader::emit::Options {
            rt_query: true,
            rt_alpha: rt_alpha(),
            ..options
        }
    } else {
        options
    };
    // `TARPON_SHADER_WAVE=meet`: halves without lockstep predication,
    // their exchanges meeting (every meet on); where that is refused, the
    // translation the options give.
    if let Some(free) = free_flow(options).filter(|_| !wave_kept(container)) {
        let made = host_shader_with(container, free);
        if made.0.is_ok() {
            return made;
        }
    }
    let base = host_shader_plain(container, options);
    if options.rt_query {
        log_rt_verdict(container);
    }
    if options.halves_exchange != 0 {
        return base;
    }
    let remat = crate::shader2::remat_handles();
    if !crate::shader2::enabled() && remat == crate::shader2::Remat::Off {
        return base;
    }
    let Ok(host) = &base.0 else { return base };
    let named = crate::shader2::enabled()
        .then(|| crate::shader2::variant_of(host))
        .flatten();
    let rematerialise = crate::shader2::remat_wanted(host);
    let Some(variant) = named.or_else(|| {
        rematerialise.then(|| crate::shader2::Variant {
            digest: crate::shader2::digest_of(&host.dxil),
            name: "remat".to_owned(),
            bits: tarpon_shader::emit::halves_exchange::REMAT_HANDLES,
            variant_digest: None,
        })
    }) else {
        return base;
    };
    let variant = crate::shader2::Variant {
        bits: variant.bits
            | if rematerialise {
                tarpon_shader::emit::halves_exchange::REMAT_HANDLES
            } else {
                0
            },
        ..variant
    };
    match host_shader_plain(
        container,
        tarpon_shader::emit::Options {
            halves_exchange: variant.bits,
            depth_bounds: false,
            ..options
        },
    ) {
        (Ok(made), cached) if crate::shader2::same_interface(host, &made) => {
            crate::shader2::chosen(&variant, host, &made);
            if crate::shader2::checking() {
                base
            } else {
                (Ok(made), cached)
            }
        }
        (Ok(_), _) => {
            crate::shader2::refused(&variant, "the variant's interface differs from the base's");
            base
        }
        (Err(why), _) => {
            crate::shader2::refused(&variant, &why);
            base
        }
    }
}

/// [`host_shader_with`] without the `TARPON_SHADER2` selection.
fn host_shader_plain(
    container: &[u8],
    options: tarpon_shader::emit::Options,
) -> (Result<HostShader, String>, bool) {
    let mut options = options;
    // One program at a time, if the switch lists hashes.
    options.uav_size_level0 = uav_size_level0_for(container);
    // The switch unset: each pipeline's write marks from the views' kinds
    // (D2 step 3 of the plan); the switch set, its value for every
    // pipeline (runtime_options already took it).
    #[cfg(any(windows, test))]
    if write_marks_override().is_none() {
        options.write_marks = per_pipeline_write_marks(container);
    }
    if per_shader_keys() {
        return match CACHE.get() {
            Some(cache) => host_shader_per_shader(cache, container, options),
            None => {
                let (made, _) = tarpon_shader::emit::translate_with_features(container, options);
                (made.map_err(|e| e.to_string()), false)
            }
        };
    }
    let translate = |c: &[u8]| {
        let made = tarpon_shader::emit::translate_with(c, options);
        (made.map_err(|e| e.to_string()), Features::EMPTY)
    };
    let build = translation_build(options);
    match CACHE.get() {
        Some(cache) => cached(cache, build, container, translate),
        None => (translate(container).0, false),
    }
}

/// [`host_shader_with`]'s per-shader path ([`per_shader_keys`]): the entry
/// keys on the options the container's translation can depend on
/// ([`Features`]), so an option change re-keys only the programs the option
/// touches. The features of a container are kept beside it in the cache's
/// folder, read before an entry's key is known and kept whole after a
/// translation reports them; a container whose features are unknown is
/// translated once, its features kept, and its translation put under the key
/// they name.
fn host_shader_per_shader(
    cache: &Cache,
    container: &[u8],
    options: tarpon_shader::emit::Options,
) -> (Result<HostShader, String>, bool) {
    let core = *core_build();
    let translate = |c: &[u8]| {
        let (made, features) = tarpon_shader::emit::translate_with_features(c, options);
        (made.map_err(|e| e.to_string()), features)
    };
    match read_features(cache, container) {
        Some(features) => {
            let relevant = relevant_build(&options, features);
            cached_per_shader(cache, &core, &relevant, container, translate)
        }
        None => {
            let (result, features) = translate(container);
            write_features(cache, container, features);
            let relevant = relevant_build(&options, features);
            let input = [&core[..], &relevant[..], container].concat();
            let made = Made {
                bytes: encode(&result),
            };
            match cache.get_or_convert(&made, &input) {
                Ok(path) => {
                    MISSES.fetch_add(1, Ordering::Relaxed);
                    tracing::debug!(path = %path.display(), "shader translated and cached");
                }
                Err(e) => {
                    tracing::warn!(error = format!("{e:#}"), "shader cache entry not written");
                }
            }
            (result, false)
        }
    }
}

/// The cache entry's converter: the key's header and the container in, the
/// encoded translation (or refusal) out. `ran` tells a miss from a hit;
/// `made` keeps a miss's translation, so the entry just written is not read
/// back (the first read of a new file costs about as much as a small
/// translation where a virus scanner looks at it: 0.5-3 ms here). `skip` is
/// the header in front of the container: the build hash on the old path, the
/// core and the relevant options on the per-shader one.
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
    made: Mutex<Option<(Result<HostShader, String>, Features)>>,
    skip: usize,
    version: u32,
}

impl<F: Fn(&[u8]) -> (Result<HostShader, String>, Features) + Send + Sync> Converter
    for Translate<F>
{
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        self.version
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let (made, features) = (self.translate)(&input[self.skip..]);
        let bytes = encode(&made);
        *self.made.lock().unwrap_or_else(|e| e.into_inner()) = Some((made, features));
        Ok(bytes)
    }
}

/// The per-shader entries' converter version: their key's header is the core
/// and the relevant options, not the build hash, so their entries are of
/// their own even where an old entry's bytes could collide.
const PER_SHADER_ENTRY: u32 = 2;

/// A [`Converter`] for a translation already made (the per-shader cold path:
/// the translation ran before the key its features name was known), under
/// the per-shader entries' `id` and `version`.
struct Made {
    bytes: Vec<u8>,
}

impl Converter for Made {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        PER_SHADER_ENTRY
    }
    fn convert(&self, _: &[u8]) -> anyhow::Result<Vec<u8>> {
        Ok(self.bytes.clone())
    }
}

/// The features of one container's translation, kept beside it in the cache's
/// folder: read before an entry's key is known, kept whole after a
/// translation reports them.
struct FeaturesRecord(Features);

impl Converter for FeaturesRecord {
    fn id(&self) -> &'static str {
        "shader.features"
    }
    fn version(&self) -> u32 {
        1
    }
    fn convert(&self, _: &[u8]) -> anyhow::Result<Vec<u8>> {
        Ok(self.0.0.to_le_bytes().to_vec())
    }
}

fn read_features(cache: &Cache, container: &[u8]) -> Option<Features> {
    let path = cache.get(&FeaturesRecord(Features::EMPTY), container)?;
    let bytes = crate::read_file(&path).ok()?;
    let [a, b, c, d]: [u8; 4] = bytes.try_into().ok()?;
    Some(Features(u32::from_le_bytes([a, b, c, d])))
}

fn write_features(cache: &Cache, container: &[u8], features: Features) {
    if let Err(e) = cache.get_or_convert(&FeaturesRecord(features), container) {
        tracing::warn!(
            error = format!("{e:#}"),
            "shader features record not written"
        );
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> (Result<HostShader, String>, Features) + Send + Sync,
) -> (Result<HostShader, String>, bool) {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
        made: Mutex::new(None),
        skip: 32,
        version: 1,
    };
    let made = || {
        converter
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    };
    for _ in 0..2 {
        let path = match cache.get_or_convert(&converter, &input) {
            Ok(path) => path,
            Err(e) => {
                tracing::warn!(error = format!("{e:#}"), "shader cache entry not written");
                break;
            }
        };
        if let Some((shader, _)) = made() {
            MISSES.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader translated and cached");
            return (shader, false);
        }
        if let Some(shader) = crate::read_file(&path).ok().and_then(|b| decode(&b)) {
            let hit = !converter.ran.load(Ordering::Relaxed);
            let (counter, what) = if hit {
                (&HITS, "from the cache")
            } else {
                (&MISSES, "translated and cached")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return (shader, hit);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    // A translation whose entry could not be written is not made again.
    (
        made()
            .map(|(shader, _)| shader)
            .unwrap_or_else(|| (converter.translate)(container).0),
        false,
    )
}

/// [`cached`] under the per-shader key ([`host_shader_per_shader`]): the
/// header is the core and the relevant options, and a miss's translation
/// reports the container's features, which the record keeps whole.
fn cached_per_shader(
    cache: &Cache,
    core: &[u8; 32],
    relevant: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> (Result<HostShader, String>, Features) + Send + Sync,
) -> (Result<HostShader, String>, bool) {
    let input = [&core[..], &relevant[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
        made: Mutex::new(None),
        skip: 64,
        version: PER_SHADER_ENTRY,
    };
    let made = || {
        converter
            .made
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    };
    for _ in 0..2 {
        let path = match cache.get_or_convert(&converter, &input) {
            Ok(path) => path,
            Err(e) => {
                tracing::warn!(error = format!("{e:#}"), "shader cache entry not written");
                break;
            }
        };
        if let Some((shader, features)) = made() {
            MISSES.fetch_add(1, Ordering::Relaxed);
            // The translation reported the container's features: keep the
            // record whole (a refusal's translation sees fewer sites than
            // the retry's).
            let whole =
                read_features(cache, container).map_or(features, |known| known.union(features));
            write_features(cache, container, whole);
            tracing::debug!(path = %path.display(), "shader translated and cached");
            return (shader, false);
        }
        if let Some(shader) = crate::read_file(&path).ok().and_then(|b| decode(&b)) {
            let hit = !converter.ran.load(Ordering::Relaxed);
            let (counter, what) = if hit {
                (&HITS, "from the cache")
            } else {
                (&MISSES, "translated and cached")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return (shader, hit);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    // A translation whose entry could not be written is not made again.
    (
        made()
            .map(|(shader, _)| shader)
            .unwrap_or_else(|| (converter.translate)(container).0),
        false,
    )
}

/// A [`Converter`] for [`kept`]: `make`'s bytes for a container.
struct Keep<F> {
    id: &'static str,
    version: u32,
    make: F,
    made: Mutex<Option<Vec<u8>>>,
}

impl<F: Fn() -> Vec<u8> + Send + Sync> Converter for Keep<F> {
    fn id(&self) -> &'static str {
        self.id
    }
    fn version(&self) -> u32 {
        self.version
    }
    fn convert(&self, _: &[u8]) -> anyhow::Result<Vec<u8>> {
        let bytes = (self.make)();
        *self.made.lock().unwrap_or_else(|e| e.into_inner()) = Some(bytes.clone());
        Ok(bytes)
    }
}

/// What `make` works out about `container`, kept beside its translation
/// (the translator's folder, so a changed translator starts again; `id`
/// and `version` name the working-out, which the caller bumps when its
/// answer changes), and whether it was read rather than made. Without a
/// cache, or where an entry cannot be written or read, `make`'s answer.
pub(crate) fn kept(
    id: &'static str,
    version: u32,
    container: &[u8],
    make: impl Fn() -> Vec<u8> + Send + Sync,
) -> (Vec<u8>, bool) {
    let keep = Keep {
        id,
        version,
        make,
        made: Mutex::new(None),
    };
    let Some(cache) = CACHE.get() else {
        return ((keep.make)(), false);
    };
    let path = cache.get_or_convert(&keep, container);
    if let Some(bytes) = keep.made.lock().unwrap_or_else(|e| e.into_inner()).take() {
        return (bytes, false);
    }
    match path.ok().and_then(|path| crate::read_file(&path).ok()) {
        Some(bytes) => (bytes, true),
        None => ((keep.make)(), false),
    }
}

const MAGIC: &[u8; 4] = b"VSH3";
/// A container that does not translate: the reason follows.
const REFUSED: &[u8; 4] = b"VSHE";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists; a refusal is its
/// reason's text.
fn encode(translation: &Result<HostShader, String>) -> Vec<u8> {
    let s = match translation {
        Ok(s) => s,
        Err(reason) => return [REFUSED.as_slice(), reason.as_bytes()].concat(),
    };
    // Every field by name: a field added to `HostShader` must be added here
    // (and to `decode`).
    let HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_srv_bytes,
        memory,
        memory_writes,
        memory_stores,
        view_addresses,
        heap,
        heap_writes,
        heap_index_sources,
        view_marks,
        half_views,
    } = s;
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|x| x == stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, dxil.len() as u32);
    out.extend(dxil);
    word(&mut out, user_data.len() as u32);
    for u in user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, samplers.len() as u32);
    for sampler in samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, static_samplers.len() as u32);
    for t in static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [root_cbvs, root_srvs, root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, root_srv_bytes.len() as u32);
    for &(slot, end) in root_srv_bytes {
        word(&mut out, u32::from(slot));
        word(&mut out, end);
    }
    word(
        &mut out,
        u32::from(*memory)
            | u32::from(*memory_writes) << 1
            | u32::from(*view_addresses) << 2
            | u32::from(*heap) << 3
            | u32::from(*heap_writes) << 4
            | u32::from(*view_marks) << 5
            | u32::from(*memory_stores) << 6,
    );
    let encode_binding = |out: &mut Vec<u8>, b: BufferBinding| match b {
        BufferBinding::Table {
            slot,
            table_offset_dwords,
        } => {
            word(out, 0);
            word(out, u32::from(slot));
            word(out, table_offset_dwords);
        }
        BufferBinding::RootDescriptor { slot } => {
            word(out, 1);
            word(out, u32::from(slot));
        }
    };
    let encode_scalar = |out: &mut Vec<u8>, sc: ScalarSource| match sc {
        ScalarSource::Const(v) => {
            word(out, 0);
            word(out, v);
        }
        ScalarSource::BufferWord {
            binding,
            byte_offset,
        } => {
            word(out, 1);
            encode_binding(out, binding);
            word(out, byte_offset);
        }
        ScalarSource::RootConstant { slot, dword } => {
            word(out, 2);
            word(out, u32::from(slot));
            word(out, dword);
        }
    };
    word(&mut out, heap_index_sources.len() as u32);
    for src in heap_index_sources {
        match *src {
            HeapIndexSource::CbvWord {
                binding,
                byte_offset,
                index_offset,
            } => {
                word(&mut out, 0);
                encode_binding(&mut out, binding);
                word(&mut out, byte_offset);
                word(&mut out, index_offset);
            }
            HeapIndexSource::StructuredLoopField {
                buffer,
                stride,
                field_byte_offset,
                start,
                end,
                end_is_count,
                inclusive_extra,
                index_offset,
            } => {
                word(&mut out, 1);
                encode_binding(&mut out, buffer);
                word(&mut out, stride.unwrap_or(0));
                word(&mut out, field_byte_offset);
                encode_scalar(&mut out, start);
                encode_scalar(&mut out, end);
                word(&mut out, u32::from(end_is_count));
                word(&mut out, inclusive_extra);
                word(&mut out, index_offset);
            }
        }
    }
    word(&mut out, half_views.len() as u32);
    for &(slot, dword) in half_views {
        word(&mut out, u32::from(slot));
        word(&mut out, dword);
    }
    out
}

fn decode(bytes: &[u8]) -> Option<Result<HostShader, String>> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    if let Some(reason) = bytes.strip_prefix(REFUSED) {
        return Some(Err(String::from_utf8(reason.to_vec()).ok()?));
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_srv_bytes = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_srv_bytes.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    let memory = r.word()?;
    let decode_binding = |r: &mut Reader<'_>| -> Option<BufferBinding> {
        match r.word()? {
            0 => Some(BufferBinding::Table {
                slot: u8::try_from(r.word()?).ok()?,
                table_offset_dwords: r.word()?,
            }),
            1 => Some(BufferBinding::RootDescriptor {
                slot: u8::try_from(r.word()?).ok()?,
            }),
            _ => None,
        }
    };
    let decode_scalar = |r: &mut Reader<'_>| -> Option<ScalarSource> {
        match r.word()? {
            0 => Some(ScalarSource::Const(r.word()?)),
            1 => Some(ScalarSource::BufferWord {
                binding: decode_binding(r)?,
                byte_offset: r.word()?,
            }),
            2 => Some(ScalarSource::RootConstant {
                slot: u8::try_from(r.word()?).ok()?,
                dword: r.word()?,
            }),
            _ => None,
        }
    };
    let n = r.word()? as usize;
    let mut heap_index_sources = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        let src = match r.word()? {
            0 => HeapIndexSource::CbvWord {
                binding: decode_binding(&mut r)?,
                byte_offset: r.word()?,
                index_offset: r.word()?,
            },
            1 => {
                let buffer = decode_binding(&mut r)?;
                let stride = match r.word()? {
                    0 => None,
                    s => Some(s),
                };
                let field_byte_offset = r.word()?;
                let start = decode_scalar(&mut r)?;
                let end = decode_scalar(&mut r)?;
                let end_is_count = match r.word()? {
                    0 => false,
                    1 => true,
                    _ => return None,
                };
                let inclusive_extra = r.word()?;
                let index_offset = r.word()?;
                HeapIndexSource::StructuredLoopField {
                    buffer,
                    stride,
                    field_byte_offset,
                    start,
                    end,
                    end_is_count,
                    inclusive_extra,
                    index_offset,
                }
            }
            _ => return None,
        };
        heap_index_sources.push(src);
    }
    let n = r.word()? as usize;
    let mut half_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        half_views.push((u8::try_from(r.word()?).ok()?, r.word()?));
    }
    r.0.is_empty().then_some(Ok(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_srv_bytes,
        memory: memory & 1 != 0,
        memory_writes: memory & 2 != 0,
        memory_stores: memory & 64 != 0,
        view_addresses: memory & 4 != 0,
        heap: memory & 8 != 0,
        heap_writes: memory & 16 != 0,
        heap_index_sources,
        view_marks: memory & 32 != 0,
        half_views,
    }))
}

#[cfg(test)]
mod tests {
    /// Probe, by hand: translates every container in
    /// `TARPON_PROBE_SHADERS` (a folder of `<hash>.bin` files from the
    /// cache's `shader-containers`) with the run's options and prints why
    /// each fails.
    #[test]
    #[ignore = "a probe over shaders copied by hand"]
    fn probe_translate_folder() {
        let Some(dir) = std::env::var_os("TARPON_PROBE_SHADERS") else {
            return;
        };
        let mut paths: Vec<_> = std::fs::read_dir(dir)
            .unwrap()
            .flatten()
            .map(|e| e.path())
            .collect();
        paths.sort();
        for p in paths {
            let bytes = std::fs::read(&p).unwrap();
            let name = p.file_name().unwrap().to_string_lossy()[..16].to_owned();
            match tarpon_shader::emit::translate_with(&bytes, runtime_options()) {
                Ok(_) => println!("probe {name}: translates"),
                Err(e) => println!("probe {name}: {e}"),
            }
        }
    }

    use super::*;

    /// A first-lane read refused in divergent code is tried again with the
    /// halves meeting, and so is a refusal of the whole-wave form it fell
    /// back to (which hides the halves form's reason); a lane mask or a
    /// reduction, where the meet form changes nothing, is not.
    #[test]
    fn only_a_refusal_a_first_lane_read_may_cause_is_translated_again() {
        assert!(first_lane_may_meet(
            "GFX10 code at 0x1388: a first-lane read of a value that may differ between 32-lane \
             halves (wave64 on a 32-lane host) is not supported"
        ));
        assert!(first_lane_may_meet(
            "GFX10 code at 0x0: a resource waterfall in literal wave64 halves is not supported"
        ));
        assert!(!first_lane_may_meet(
            "GFX10 code at 0x2c4c: a lane mask read as data (wave64 on a 32-lane host) is not \
             supported"
        ));
        assert!(!first_lane_may_meet(
            "GFX10 code at 0x808: a wave reduction over both 32-lane halves (wave64 on a 32-lane \
             host) is not supported"
        ));
    }

    /// The reasons the halves' translation gives, word for word.
    const FIRST_LANE: &str = "GFX10 code at 0x1358: a first-lane read of a value that may differ \
                              between 32-lane halves (wave64 on a 32-lane host) is not supported";
    const REDUCTION: &str = "GFX10 code at 0x808: a wave reduction over both 32-lane halves \
                             (wave64 on a 32-lane host) is not supported";
    const LANE_MASK: &str = "GFX10 code at 0x2c4c: a lane mask read as data (wave64 on a 32-lane \
                             host) is not supported";

    /// A run's options where wave64 programs run in halves, as under
    /// D3DMetal on an Apple GPU.
    fn in_halves() -> tarpon_shader::emit::Options {
        tarpon_shader::emit::Options {
            host_wave32: true,
            halves_rendezvous: true,
            ..Default::default()
        }
    }

    /// `in_halves` with first-lane reads, reductions and wide regions
    /// meeting: the fallback's second attempt.
    fn all_meets() -> tarpon_shader::emit::Options {
        tarpon_shader::emit::Options {
            halves_first_meet: true,
            halves_reduce_meet: true,
            halves_wide_meet: true,
            halves_exchange: 0,
            depth_bounds: false,
            ..in_halves()
        }
    }

    /// Only a reduction across the halves is a reason for reduction meets,
    /// and only a lane mask read as data one for wide meets.
    #[test]
    fn the_reasons_reduction_and_wide_meets_may_lift() {
        assert!(reduction_may_meet(REDUCTION));
        assert!(!reduction_may_meet(FIRST_LANE));
        assert!(!reduction_may_meet(LANE_MASK));
        assert!(lane_mask_may_meet(LANE_MASK));
        assert!(!lane_mask_may_meet(REDUCTION));
        assert!(!lane_mask_may_meet(FIRST_LANE));
        let lane_read = "GFX10 code at 0x348: a lane read that may cross 32-lane halves (wave64 \
                         on a 32-lane host) is not supported";
        assert!(!reduction_may_meet(lane_read) && !lane_mask_may_meet(lane_read));
    }

    /// GTA VI's `CS_ShadowUnifiedClearRaster` refuses for a reduction alone:
    /// it is tried again with its reductions, wide regions and first-lane
    /// reads meeting. Its classification resets the screen's sun-shadow
    /// tiles every frame, and dropped it leaves the outdoors without
    /// sunlight.
    #[test]
    fn a_program_refused_for_a_reduction_is_tried_again_with_reductions_meeting() {
        let next = meet_again(REDUCTION, in_halves(), true, true, true).expect("tried again");
        assert_eq!(next, all_meets(), "nothing else changes");
        assert_eq!(meet_again(REDUCTION, next, true, true, true), None);
        // Without first-lane meets (`TARPON_HALVES_FIRST_MEET=0`), the
        // reductions and wide regions alone.
        let alone = meet_again(REDUCTION, in_halves(), false, true, true).expect("tried again");
        assert!(alone.halves_reduce_meet && alone.halves_wide_meet && !alone.halves_first_meet);
        // `TARPON_HALVES_WIDE_MEET` set decides wide meets alone.
        let narrow = meet_again(REDUCTION, in_halves(), true, true, false).expect("tried again");
        assert!(narrow.halves_reduce_meet && !narrow.halves_wide_meet);
    }

    /// `CS_ShadowRenderTiledCascadesCBPPPC` refuses for a first-lane read,
    /// then, with first-lane meets, for a lane mask read as data past a
    /// loop: two attempts, the second with every meet; there is no third.
    #[test]
    fn a_first_lane_refusal_then_a_lane_mask_takes_every_meet_and_stops() {
        let once = meet_again(FIRST_LANE, in_halves(), true, true, true).expect("first lanes");
        assert!(once.halves_first_meet && !once.halves_reduce_meet && !once.halves_wide_meet);
        let twice = meet_again(LANE_MASK, once, true, true, true).expect("wide regions");
        assert_eq!(twice, all_meets());
        for why in [REDUCTION, FIRST_LANE, LANE_MASK] {
            assert_eq!(meet_again(why, twice, true, true, true), None, "{why}");
        }
        // A first-lane read left after the first attempt, or a reduction
        // next, takes the second attempt as well.
        assert_eq!(
            meet_again(FIRST_LANE, once, true, true, true),
            Some(all_meets())
        );
        assert_eq!(
            meet_again(REDUCTION, once, true, true, true),
            Some(all_meets())
        );
        // With `TARPON_HALVES_FIRST_MEET=1` the first attempt already
        // meets on first lanes: the second is the one thing left.
        let first_on = tarpon_shader::emit::Options {
            halves_first_meet: true,
            ..in_halves()
        };
        assert_eq!(
            meet_again(LANE_MASK, first_on, true, true, true),
            Some(all_meets())
        );
    }

    /// No second attempt where `TARPON_HALVES_REDUCE_MEET` and
    /// `TARPON_HALVES_WIDE_MEET` decide (their `0`, or a list of
    /// programs), where its meets are on from the start, for reasons they
    /// do not change, or where programs are not in halves.
    #[test]
    fn reduction_meets_are_not_tried_where_they_cannot_help_or_are_not_wanted() {
        assert_eq!(meet_again(REDUCTION, in_halves(), true, false, false), None);
        assert_eq!(meet_again(REDUCTION, all_meets(), true, true, true), None);
        // `TARPON_HALVES_FIRST_MEET=0`: a first-lane read is no reason.
        assert_eq!(meet_again(FIRST_LANE, in_halves(), false, true, true), None);
        let lane_read = "GFX10 code at 0x348: a lane read that may cross 32-lane halves (wave64 \
                         on a 32-lane host) is not supported";
        assert_eq!(meet_again(lane_read, in_halves(), true, true, true), None);
        let whole = tarpon_shader::emit::Options {
            host_wave32: false,
            ..in_halves()
        };
        assert_eq!(meet_again(REDUCTION, whole, true, true, true), None);
        let no_rendezvous = tarpon_shader::emit::Options {
            halves_rendezvous: false,
            ..in_halves()
        };
        assert_eq!(
            meet_again(FIRST_LANE, no_rendezvous, true, true, true),
            None
        );
    }

    /// A container that is not a shader refuses as without the fallback: no
    /// second translation, the same reason.
    #[test]
    fn a_container_that_is_not_a_shader_refuses_as_before() {
        let (first, _) = host_shader(b"not a shader container");
        let (meeting, _) = host_shader_meeting_first_lanes(b"not a shader container");
        assert!(first.is_err() && meeting.is_err());
        assert_eq!(format!("{:?}", first.err()), format!("{:?}", meeting.err()));
    }

    /// The rounds are on wherever the locks are, `TARPON_ATOMIC_LOCK_ROUNDS=0`
    /// turns them off, and without the locks there are none (#240).
    #[test]
    fn lock_rounds_are_on_with_the_locks_unless_turned_off() {
        assert!(rounds_on(true, None), "on by default with the locks");
        assert!(rounds_on(true, Some("1")), "the old opt-in still works");
        assert!(!rounds_on(true, Some("0")), "0 goes back to the turns");
        assert!(!rounds_on(false, None), "no rounds without the locks");
        assert!(!rounds_on(false, Some("1")), "nor when asked for");
    }

    #[test]
    fn the_size_query_switch_is_all_programs_or_a_list_of_hashes() {
        assert_eq!(uav_size(None), (false, vec![]));
        assert_eq!(uav_size(Some("")), (false, vec![]));
        assert_eq!(uav_size(Some("0")), (false, vec![]));
        assert_eq!(uav_size(Some("1")), (true, vec![]));
        assert_eq!(uav_size(Some("yes")), (false, vec![]));
        let two = vec!["07f451a14b13fecb".to_owned(), "11eeb27c2d15980d".to_owned()];
        assert_eq!(
            uav_size(Some("07F451A14B13FECB, 11eeb27c2d15980d")),
            (false, two)
        );
        // A list with a wrong entry is no list: nothing is turned on.
        assert_eq!(uav_size(Some("07f451a14b13fecb,1")), (false, vec![]));
    }

    /// Translations with the level-0 size query have cache entries of
    /// their own.
    #[test]
    fn the_size_query_switch_keys_the_cache() {
        let plain = tarpon_shader::emit::Options::default();
        let level0 = tarpon_shader::emit::Options {
            uav_size_level0: true,
            ..plain
        };
        assert_eq!(translation_build(plain), build());
        assert_ne!(translation_build(level0), build());
    }

    /// First-lane meets between the halves (`TARPON_HALVES_FIRST_MEET`)
    /// have cache entries of their own, also when no other workaround is on.
    #[test]
    fn the_first_meet_switch_keys_the_cache() {
        let plain = tarpon_shader::emit::Options {
            host_wave32: true,
            halves_rendezvous: true,
            ..Default::default()
        };
        let meet = tarpon_shader::emit::Options {
            halves_first_meet: true,
            ..plain
        };
        assert_eq!(translation_build(plain), build());
        assert_ne!(translation_build(meet), build());
    }

    /// `TARPON_SHADER_WAVE_KEEP` is a list of 16-digit program hashes.
    #[test]
    fn the_wave_keep_list_is_hashes() {
        assert!(wave_keep_list(None).is_empty());
        assert_eq!(
            wave_keep_list(Some("14264103296AA43A, 07f451a14b13fecb")),
            vec!["14264103296aa43a".to_owned(), "07f451a14b13fecb".to_owned()]
        );
        assert!(wave_keep_list(Some("14264103296aa43a,1")).is_empty());
    }

    /// The free-flow halves (`TARPON_SHADER_WAVE=meet`) have cache
    /// entries of their own, over every key the meets give, and per-shader
    /// keys move only for wave64 programs; the switch asks for them only
    /// on a host of 32-lane waves whose halves may meet.
    #[test]
    fn the_wave_switch_keys_the_cache_and_asks_for_free_flow() {
        let plain = tarpon_shader::emit::Options {
            host_wave32: true,
            halves_rendezvous: true,
            ..Default::default()
        };
        let free = free_flow_when(true, plain).expect("free flow on 32-lane halves");
        assert!(
            free.halves_free_flow
                && free.halves_first_meet
                && free.halves_reduce_meet
                && free.halves_wide_meet
        );
        let meets = tarpon_shader::emit::Options {
            halves_free_flow: false,
            ..free
        };
        assert_ne!(translation_build(free), translation_build(meets));
        assert_ne!(translation_build(free), build());
        assert_eq!(free_flow_when(false, plain), None);
        assert_eq!(free_flow_when(true, free), None);
        let apart = tarpon_shader::emit::Options {
            halves_rendezvous: false,
            ..plain
        };
        assert_eq!(free_flow_when(true, apart), None);
        let wide = tarpon_shader::emit::Options {
            host_wave32: false,
            ..plain
        };
        assert_eq!(free_flow_when(true, wide), None);
        assert_ne!(
            relevant_build(&free, Features::WAVE64),
            relevant_build(&meets, Features::WAVE64)
        );
        assert_eq!(
            relevant_build(&free, Features::EMPTY),
            relevant_build(&meets, Features::EMPTY)
        );
    }

    /// Reduction and wide meets between the halves
    /// (`TARPON_HALVES_REDUCE_MEET`, `TARPON_HALVES_WIDE_MEET`) have cache
    /// entries of their own, each, also when no other workaround is on.
    #[test]
    fn the_reduce_and_wide_meet_switches_key_the_cache() {
        let plain = tarpon_shader::emit::Options {
            host_wave32: true,
            halves_rendezvous: true,
            ..Default::default()
        };
        let reduce = tarpon_shader::emit::Options {
            halves_reduce_meet: true,
            ..plain
        };
        let wide = tarpon_shader::emit::Options {
            halves_wide_meet: true,
            halves_exchange: 0,
            depth_bounds: false,
            ..plain
        };
        let both = tarpon_shader::emit::Options {
            halves_reduce_meet: true,
            ..wide
        };
        let keys = [plain, reduce, wide, both].map(|o| *translation_build(o));
        for (i, a) in keys.iter().enumerate() {
            for b in &keys[i + 1..] {
                assert_ne!(a, b);
            }
        }
        assert_eq!(&keys[0], build());
    }

    /// Pairing the halves keys every entry, whatever features a program's
    /// earlier translations recorded: its answer is not the refusal cached
    /// without it.
    #[test]
    fn pairing_the_halves_keys_the_cache_with_or_without_features() {
        let plain = tarpon_shader::emit::Options {
            host_wave32: true,
            halves_rendezvous: true,
            ..Default::default()
        };
        let paired = tarpon_shader::emit::Options {
            halves_paired: true,
            ..plain
        };
        assert_ne!(translation_build(plain), translation_build(paired));
        for features in [Features::EMPTY, Features::WAVE64] {
            assert_ne!(
                relevant_build(&plain, features),
                relevant_build(&paired, features)
            );
        }
    }

    #[test]
    fn disabling_literal_halves_changes_the_translation_key() {
        let options = tarpon_shader::emit::Options {
            host_wave32: true,
            ..runtime_options()
        };
        let on = translation_build(tarpon_shader::emit::Options {
            disable_literal_halves: false,
            ..options
        });
        let off = translation_build(tarpon_shader::emit::Options {
            disable_literal_halves: true,
            ..options
        });
        assert_ne!(on, off);
    }

    #[test]
    fn the_alpha_exact_ray_query_translation_has_its_own_key() {
        let options = tarpon_shader::emit::Options {
            host_wave32: true,
            ..runtime_options()
        };
        let plain = translation_build(options);
        let query = translation_build(tarpon_shader::emit::Options {
            rt_query: true,
            ..options
        });
        let alpha = translation_build(tarpon_shader::emit::Options {
            rt_query: true,
            rt_alpha: true,
            ..options
        });
        assert_ne!(plain, query);
        assert_ne!(query, alpha);
        assert_ne!(plain, alpha);
        // Without the query, the alpha option changes nothing (it is only read with a walk to lower).
        assert_eq!(
            plain,
            translation_build(tarpon_shader::emit::Options {
                rt_alpha: true,
                ..options
            })
        );
    }

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![4],
            root_srv_bytes: vec![(1, 48), (5, 16384)],
            memory: true,
            memory_writes: true,
            memory_stores: true,
            view_addresses: true,
            heap: true,
            heap_writes: true,
            heap_index_sources: vec![
                HeapIndexSource::CbvWord {
                    binding: BufferBinding::Table {
                        slot: 1,
                        table_offset_dwords: 0,
                    },
                    byte_offset: 16,
                    index_offset: 0,
                },
                HeapIndexSource::StructuredLoopField {
                    buffer: BufferBinding::Table {
                        slot: 1,
                        table_offset_dwords: 8,
                    },
                    stride: Some(64),
                    field_byte_offset: 12,
                    start: ScalarSource::BufferWord {
                        binding: BufferBinding::Table {
                            slot: 1,
                            table_offset_dwords: 0,
                        },
                        byte_offset: 4,
                    },
                    end: ScalarSource::BufferWord {
                        binding: BufferBinding::Table {
                            slot: 1,
                            table_offset_dwords: 0,
                        },
                        byte_offset: 8,
                    },
                    end_is_count: false,
                    inclusive_extra: 1,
                    index_offset: 0,
                },
            ],
            view_marks: true,
            half_views: vec![(0, 8), (4, 0)],
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            (Ok(shader()), Features::EMPTY)
        };
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(
            cached(&cache, &[8; 32], container, translate).0,
            Ok(shader())
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(
            cached(&cache, &build, container, translate),
            (Ok(shader()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Refusals are stored with their reason, and not tried again.
        let fails = AtomicU64::new(0);
        let fail = |_: &[u8]| {
            fails.fetch_add(1, Ordering::Relaxed);
            (
                Err::<HostShader, _>("unsupported".to_owned()),
                Features::EMPTY,
            )
        };
        let refused = (Err("unsupported".to_owned()), false);
        assert_eq!(cached(&cache, &build, b"other", fail), refused);
        assert_eq!(cached(&cache, &build, b"other", fail), (refused.0, true));
        assert_eq!(fails.load(Ordering::Relaxed), 1);
    }

    /// The per-shader key ([`relevant_build`]): an option enters a
    /// container's key only where the container's features name it, so an
    /// option change re-keys only the programs the option touches.
    #[test]
    fn an_option_rekeys_only_the_programs_carrying_it() {
        use tarpon_shader::emit::Options;
        let plain = Options::default();
        let locks = Options {
            atomic_locks: true,
            ..plain
        };
        let narrow = Options {
            narrow_waves: true,
            ..plain
        };
        let bias = Options {
            bias_as_gradients: true,
            ..plain
        };
        let level0 = Options {
            uav_size_level0: true,
            ..plain
        };
        // Programs without them: the switches stay out of their keys.
        assert_eq!(
            relevant_build(&locks, Features::EMPTY),
            relevant_build(&plain, Features::EMPTY)
        );
        assert_eq!(
            relevant_build(&narrow, Features::EMPTY),
            relevant_build(&plain, Features::EMPTY)
        );
        assert_eq!(
            relevant_build(&bias, Features::EMPTY),
            relevant_build(&plain, Features::EMPTY)
        );
        assert_eq!(
            relevant_build(&level0, Features::EMPTY),
            relevant_build(&plain, Features::EMPTY)
        );
        // Programs carrying them: the switches are in their keys.
        assert_ne!(
            relevant_build(&locks, Features::ATOMICS),
            relevant_build(&plain, Features::ATOMICS)
        );
        assert_ne!(
            relevant_build(&narrow, Features::WAVE64),
            relevant_build(&plain, Features::WAVE64)
        );
        assert_ne!(
            relevant_build(&bias, Features::BIAS),
            relevant_build(&plain, Features::BIAS)
        );
        assert_ne!(
            relevant_build(&level0, Features::UAV_SIZE),
            relevant_build(&plain, Features::UAV_SIZE)
        );
        // And they do not cross over: the locks switch is not in a wave64
        // program's key either way.
        assert_eq!(
            relevant_build(&locks, Features::WAVE64),
            relevant_build(&plain, Features::WAVE64)
        );
    }

    /// The per-shader entries' keys ([`cached_per_shader`]): the core (what
    /// every translation of a run shares) and the container's relevant
    /// options together; either changing translates again, and the same key
    /// comes back from the cache.
    #[test]
    fn per_shader_entries_come_back_under_their_own_keys() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            (Ok(shader()), Features::EMPTY)
        };
        assert_eq!(
            cached_per_shader(&cache, &[7u8; 32], &[1u8; 32], container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(
            cached_per_shader(&cache, &[7u8; 32], &[1u8; 32], container, translate),
            (Ok(shader()), true)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");
        // An option the container does not carry: still that entry.
        assert!(cached_per_shader(&cache, &[7u8; 32], &[1u8; 32], container, translate).1);
        // An option it carries: another key, translated again.
        assert_eq!(
            cached_per_shader(&cache, &[7u8; 32], &[2u8; 32], container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 2);
        // The core is part of the key: a changed translator re-keys all.
        assert_eq!(
            cached_per_shader(&cache, &[8u8; 32], &[1u8; 32], container, translate),
            (Ok(shader()), false)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 3);
    }

    /// A container whose features are not known yet translates once, keeps
    /// the features its translation reported beside it, and comes back from
    /// the cache under the key they name ([`host_shader_per_shader`]).
    #[test]
    fn an_unknown_container_is_keyed_by_what_its_translation_reports() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let container = b"a console container".as_slice();
        // Not a shader container: it refuses, and the refusal is an entry
        // whose features name no option.
        let (first, _) = host_shader_per_shader(&cache, container, runtime_options());
        assert!(first.is_err(), "not a shader container");
        assert_eq!(read_features(&cache, container), Some(Features::EMPTY));
        let (second, hit) = host_shader_per_shader(&cache, container, runtime_options());
        assert!(hit, "the refusal came back from the cache");
        assert_eq!(format!("{:?}", second.err()), format!("{:?}", first.err()));
    }

    /// A translation whose entry cannot be written (the cache folder is
    /// a file now) is handed back as it was made, not made again.
    #[test]
    fn a_translation_is_made_once_when_its_entry_cannot_be_written() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("cache");
        let cache = Cache::open(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
        std::fs::write(&root, b"not a folder").unwrap();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            (Ok(shader()), Features::EMPTY)
        };
        assert_eq!(
            cached(&cache, &[7; 32], b"a container", translate),
            (Ok(shader()), false)
        );
        assert_eq!(runs.load(Ordering::Relaxed), 1);
    }

    /// The key's parts: the loop limit, the host's wave width and the vmem
    /// alignment vary it, so no entry written under another setting is read
    /// (the translator's sources and this file's encoding are constants of
    /// the build, in every key).
    #[test]
    fn the_key_covers_translator_encoding_and_settings() {
        let k = base_key(1 << 20, false, true);
        assert_eq!(k, base_key(1 << 20, false, true));
        assert_ne!(k, base_key((1 << 20) + 1, false, true));
        assert_ne!(k, base_key(1 << 20, true, true));
        assert_ne!(k, base_key(1 << 20, false, false));
        // The encoding part is this file as built.
        assert!(
            std::str::from_utf8(ENCODING)
                .unwrap()
                .contains("fn encode(translation: &Result<HostShader, String>)")
        );
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&Ok(shader()));
        assert_eq!(decode(&bytes), Some(Ok(shader())));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
        let refusal = Err("GFX10 code at 0x10: x is not supported".to_owned());
        assert_eq!(decode(&encode(&refusal)), Some(refusal));
        assert_eq!(decode(&[b"VSHE".as_slice(), &[0xff]].concat()), None);
    }

    /// The marks D2 step 3 decides from the two facts (item 3): nothing
    /// written needs no marks; a written unordered view keeps the marks
    /// while the views' state is unknown (no view recorded yet) or a host
    /// copy is somewhere, and drops them only while every current view is
    /// read in place.
    #[test]
    fn marks_for_the_two_facts() {
        use tarpon_shader::emit::WriteMarks;
        assert_eq!(marks_for(false, None), WriteMarks::None);
        assert_eq!(marks_for(false, Some(true)), WriteMarks::None);
        assert_eq!(marks_for(false, Some(false)), WriteMarks::None);
        assert_eq!(marks_for(true, None), WriteMarks::All);
        assert_eq!(marks_for(true, Some(true)), WriteMarks::All);
        assert_eq!(marks_for(true, Some(false)), WriteMarks::None);
    }

    /// A container that does not parse keeps today's marks: a tracking
    /// failure or a foreign container must not silently drop them.
    #[test]
    fn per_pipeline_write_marks_of_a_junk_container_is_all() {
        use tarpon_shader::emit::WriteMarks;
        assert_eq!(
            per_pipeline_write_marks(b"not a container at all"),
            WriteMarks::All
        );
    }
}
