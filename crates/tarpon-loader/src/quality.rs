//! `TARPON_QUALITY=ultra[,-name][,+name][,name=value]` (off by default): the
//! quality fields of the title's live settings raised to what the title's
//! own menu offers at most, before its apply function runs
//! ([`crate::settings_dump`] carries the words in).
//!
//! The console runs the title one tier below the top on many fields
//! (lighting, particles, trees, volumetrics, shadows, water... at 1 or 2 of
//! 0..3) and the keys of `settings.xml` do not carry them: they are plain
//! words of the settings struct the title's settings manager hands its
//! renderer. Their offsets are the layout of the title's settings block,
//! `+0x450` into it being the struct our apply hook sees (confirmed by the
//! run-time dump: the output size is at +0x204 here and +0x654 in the
//! block; the 13 texture distances sit at +0xd8..+0x108 here, +0x528..+0x558
//! in the block). The layout, the field names and the value ranges the title
//! accepts come from public notes of the LarpCity layer
//! (`crates/larp-game/src/settings.rs`: ideas only, the table below is typed
//! out from our own dump and static analysis, not copied); the dump of
//! 14 Dec 2026 gives the console's values.
//!
//! Rules:
//! - a field is only ever moved toward better (`Up`: higher; `Down`: lower),
//!   so a setting already as good is left as it is;
//! - the ray-tracing fields (`rt_*`, `bvh_quality`) and the two that may
//!   switch to ray-traced work (`global_illumination_quality`,
//!   `reflection_quality`) are not raised unless named with `+`: the layer's
//!   ray-tracing stand-ins (`TARPON_RAY_SKIP`, `TARPON_AMBIENT`) do not
//!   serve the traces they would turn on;
//! - `texture_distance_high_mat/medium_mat/low_mat` (+0xdc, +0xe0, +0xe4) are
//!   the world's LOD0/LOD1/LOD2 distance multipliers (the title squares them:
//!   `+0x4fd0680`, the vector block at +0x7453e20): `ultra` takes them to 1.0
//!   (the console runs 0.25 and 0.5), which puts each level's switch distance at
//!   the full detail distance;
//! - the draw-distance scale `object_detail_distance` and the other texture
//!   distance scales are not raised unless named (`+name`, or
//!   `name=value`), since a farther distance asks more of the title's
//!   streaming and draw lists than the other fields do;
//! - `name=value` writes exactly that value; `motion_blur=0` is the title's
//!   own motion-blur switch (`frame_settings_apply_motion_blur` reads it), so
//!   the three blur passes are not recorded at all, not stubbed.
//!
//! Plain std, so its tests run everywhere.

use crate::settings_dump::{Mode, Poke};

/// How a field is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Bool,
    I32,
    F32,
}

/// One field of the settings struct.
#[derive(Debug, Clone, Copy)]
pub struct Field {
    pub name: &'static str,
    pub offset: usize,
    pub kind: Kind,
    /// The value `ultra` moves it to (a float's value for `F32`).
    pub ultra: f32,
    /// Which way is better.
    pub mode: Mode,
    /// Whether `ultra` alone raises it.
    pub default_on: bool,
}

const fn f(name: &'static str, offset: usize, kind: Kind, ultra: f32, mode: Mode, default_on: bool) -> Field {
    Field { name, offset, kind, ultra, mode, default_on }
}

const fn tier(name: &'static str, offset: usize) -> Field {
    f(name, offset, Kind::I32, 3.0, Mode::Up, true)
}
const fn tier_off(name: &'static str, offset: usize) -> Field {
    f(name, offset, Kind::I32, 3.0, Mode::Up, false)
}
const fn on(name: &'static str, offset: usize) -> Field {
    f(name, offset, Kind::Bool, 1.0, Mode::Up, true)
}
const fn on_off(name: &'static str, offset: usize) -> Field {
    f(name, offset, Kind::Bool, 1.0, Mode::Up, false)
}

/// The fields, by offset into the settings struct the apply hook sees.
pub const FIELDS: &[Field] = &[
    tier("directional_shadow_quality", 0x50),
    tier_off("global_illumination_quality", 0x58),
    tier("lighting_quality", 0x64),
    tier("local_shadow_quality", 0x68),
    tier("mirror_quality", 0x6c),
    tier("particle_quality", 0x70),
    tier_off("reflection_quality", 0x74),
    tier("subsurface_scatter_quality", 0x78),
    tier("tessellation", 0x80),
    tier("texture_quality", 0x84),
    tier("volumetrics_quality", 0x88),
    tier("water_quality", 0x8c),
    tier("alpha_transmission", 0xa4),
    tier_off("bvh_quality", 0xa8),
    tier("decal_quality", 0xb0),
    tier("deepsurface_quality", 0xb8),
    f("directional_screen_space_shadow_quality", 0xbc, Kind::F32, 3.0, Mode::Up, true),
    tier("fur_display_quality", 0xc4),
    f("grass_lod", 0xc8, Kind::F32, 2.0, Mode::Up, true),
    tier("hair_gpu_memory_budget", 0xcc),
    tier("hair_simulation_quality", 0xd0),
    f("object_detail_distance", 0xd4, Kind::F32, 2.0, Mode::Up, false),
    f("texture_distance_all", 0xd8, Kind::F32, 2.0, Mode::Up, false),
    f("texture_distance_high_mat", 0xdc, Kind::F32, 1.0, Mode::Up, true),
    f("texture_distance_medium_mat", 0xe0, Kind::F32, 1.0, Mode::Up, true),
    f("texture_distance_low_mat", 0xe4, Kind::F32, 1.0, Mode::Up, true),
    f("texture_distance_buildings", 0xe8, Kind::F32, 2.0, Mode::Up, false),
    f("texture_distance_objects", 0xec, Kind::F32, 2.0, Mode::Up, false),
    f("texture_distance_hd_models", 0xf0, Kind::F32, 2.0, Mode::Up, false),
    f("texture_distance_lone_hd", 0xf4, Kind::F32, 2.0, Mode::Up, false),
    f("small_cull_threshold", 0x10c, Kind::F32, 0.5, Mode::Down, true),
    f("texture_upgrades_a_frame", 0x110, Kind::I32, 20.0, Mode::Up, true),
    tier("texture_streaming_quality", 0x114),
    f("lens_flares_screen_res_div_exponent", 0x118, Kind::I32, 0.0, Mode::Down, true),
    on_off("motion_blur", 0x11c),
    f("motion_blur_limit", 0x120, Kind::F32, 16.0, Mode::Up, false),
    f("motion_blur_scale", 0x124, Kind::F32, 1.0, Mode::Up, false),
    tier("people_texture_limit", 0x12c),
    tier("people_props_texture_limit", 0x130),
    tier("pom_quality", 0x134),
    tier_off("rt_directional_shadows", 0x138),
    tier_off("rt_local_shadows", 0x13c),
    on_off("rt_lod_light_shadows", 0x140),
    on_off("rt_dynamic_shadows", 0x141),
    tier("shadow_alpha_shadow_quality", 0x14c),
    on("shadow_alpha_tinted_shadows", 0x150),
    tier("shadow_grass_shadows", 0x154),
    on("shadow_long_shadows", 0x158),
    on("shadow_particle_shadows", 0x159),
    tier("shadow_soft_shadows", 0x15c),
    f("ssro_sample_count", 0x168, Kind::I32, 8.0, Mode::Up, true),
    tier("tree_quality", 0x178),
    on("tree_tessellation_enabled", 0x17c),
    tier("imposter_quality", 0x180),
    tier("vehicle_texture_limit", 0x188),
    f("vehicle_hd_count", 0x18c, Kind::I32, 8.0, Mode::Up, true),
    tier("volumetrics_lighting_quality", 0x190),
    on("volumetrics_raymarch_resolution_unclamped", 0x198),
    tier("water_lighting_quality", 0x19c),
    f("water_reflection_res_x", 0x1a0, Kind::I32, 2048.0, Mode::Up, true),
    f("water_reflection_res_y", 0x1a4, Kind::I32, 1024.0, Mode::Up, true),
    on("water_reflection_ssr", 0x1a8),
    tier("water_simulation_quality", 0x1b4),
    tier("water_surface_wave_sim_quality", 0x1b8),
    tier("water_tessellation_quality", 0x1bc),
    tier("weapon_texture_limit", 0x1c0),
    f("world_height_shadow_quality", 0x1c4, Kind::F32, 3.0, Mode::Up, true),
    on("map_msaa", 0x1c8),
    tier("timecycle_quality", 0x1cc),
    f("texture_level_bias", 0x1d0, Kind::F32, -0.5, Mode::Down, false),
];

fn field(name: &str) -> Option<&'static Field> {
    FIELDS.iter().find(|f| f.name == name)
}

fn poke_for(f: &Field, value: f32, mode: Mode) -> Poke {
    let (word, width, float) = match f.kind {
        Kind::Bool => (u32::from(value != 0.0), 1, false),
        Kind::I32 => (value as i32 as u32, 4, false),
        Kind::F32 => (value.to_bits(), 4, true),
    };
    Poke { offset: f.offset, value: word, expect: None, width, mode, float }
}

/// The pokes `spec` asks for; an unknown name or value is an error naming it.
pub fn plan(spec: &str) -> Result<Vec<Poke>, String> {
    let mut tokens = spec.split(',').map(str::trim).filter(|t| !t.is_empty());
    let mut want: Vec<(&'static Field, Option<(f32, Mode)>)> = Vec::new();
    let mut all = false;
    for t in &mut tokens {
        if t.eq_ignore_ascii_case("ultra") {
            all = true;
            for f in FIELDS.iter().filter(|f| f.default_on) {
                if !want.iter().any(|(w, _)| w.name == f.name) {
                    want.push((f, None));
                }
            }
        } else if let Some(name) = t.strip_prefix('-') {
            let f = field(name).ok_or_else(|| format!("{t}: no such field"))?;
            want.retain(|(w, _)| w.name != f.name);
        } else if let Some(name) = t.strip_prefix('+') {
            let f = field(name).ok_or_else(|| format!("{t}: no such field"))?;
            if !want.iter().any(|(w, _)| w.name == f.name) {
                want.push((f, None));
            }
        } else if let Some((name, v)) = t.split_once('=') {
            let f = field(name.trim()).ok_or_else(|| format!("{t}: no such field"))?;
            let v: f32 = v.trim().parse().map_err(|_| format!("{t}: bad value"))?;
            if !v.is_finite() {
                return Err(format!("{t}: bad value"));
            }
            want.retain(|(w, _)| w.name != f.name);
            want.push((f, Some((v, Mode::Set))));
        } else {
            return Err(format!("{t}: not `ultra`, `-name`, `+name` or `name=value`"));
        }
    }
    let _ = all;
    want.sort_by_key(|(f, _)| f.offset);
    Ok(want
        .into_iter()
        .map(|(f, v)| match v {
            Some((v, mode)) => poke_for(f, v, mode),
            None => poke_for(f, f.ultra, f.mode),
        })
        .collect())
}

/// Whether `settings` (the bytes of the struct) looks like the settings of
/// this build: a frame cap the menu offers and an output size a display
/// has, at the offsets the table is typed for. Nothing is written if not.
pub fn looks_right(settings: &[u8]) -> bool {
    let w = |at: usize| {
        settings
            .get(at..at + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .unwrap_or(0)
    };
    matches!(w(0x4c), 30 | 40 | 60)
        && (320..=16384).contains(&w(0x204))
        && (200..=16384).contains(&w(0x208))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_are_ascending_unique_and_in_the_struct() {
        let mut last = 0;
        for f in FIELDS {
            assert!(f.offset > last || f.offset == last + 1, "{} at {:#x}", f.name, f.offset);
            assert!(f.offset + 4 <= crate::settings_dump::STRUCT_BYTES);
            if f.kind != Kind::Bool {
                assert_eq!(f.offset % 4, 0, "{}", f.name);
            }
            last = f.offset;
        }
    }

    #[test]
    fn ultra_raises_the_safe_fields_and_leaves_ray_tracing_and_distances() {
        let p = plan("ultra").unwrap();
        let has = |off: usize| p.iter().any(|x| x.offset == off);
        assert!(has(0x50) && has(0x158) && has(0x17c) && has(0x168) && has(0xdc) && has(0xe0));
        for rt in [0x58, 0x74, 0xa8, 0x138, 0x13c, 0x140, 0x141, 0xd4, 0xd8] {
            assert!(!has(rt), "{rt:#x} must not be on by ultra");
        }
        let long = p.iter().find(|x| x.offset == 0x158).unwrap();
        assert_eq!((long.width, long.value, long.mode), (1, 1, Mode::Up));
        let cull = p.iter().find(|x| x.offset == 0x10c).unwrap();
        assert_eq!((cull.mode, cull.float), (Mode::Down, true));
    }

    #[test]
    fn names_switch_fields_on_and_off_and_set_exact_values() {
        let p = plan("ultra,-tree_tessellation_enabled,+object_detail_distance,ssro_sample_count=4").unwrap();
        assert!(!p.iter().any(|x| x.offset == 0x17c));
        assert!(p.iter().any(|x| x.offset == 0xd4));
        let s = p.iter().find(|x| x.offset == 0x168).unwrap();
        assert_eq!((s.value, s.mode), (4, Mode::Set));
        assert!(plan("ultra,-nonsense").is_err());
        assert!(plan("lighting_quality=x").is_err());
        assert!(plan("high").is_err());
        assert_eq!(plan("").unwrap(), vec![]);
    }

    #[test]
    fn the_struct_is_recognised_by_cap_and_size() {
        let mut b = vec![0u8; crate::settings_dump::STRUCT_BYTES];
        assert!(!looks_right(&b));
        b[0x4c..0x50].copy_from_slice(&30u32.to_le_bytes());
        b[0x204..0x208].copy_from_slice(&3840u32.to_le_bytes());
        b[0x208..0x20c].copy_from_slice(&2160u32.to_le_bytes());
        assert!(looks_right(&b));
    }
}
