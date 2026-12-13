//! The small, opt-in set of effect groups used by the app's far-layer filter.
//! Archive reading and runtime pipeline installation belong to the app crate.

use std::collections::{BTreeSet, HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Group {
    PropSlod,
    TerrainSlod,
    GrassImposters,
    DistantLights,
    PedSlod,
    WeaponSlod,
    RiverSlod,
}

pub const GROUPS: [Group; 7] = [
    Group::PropSlod,
    Group::TerrainSlod,
    Group::GrassImposters,
    Group::DistantLights,
    Group::PedSlod,
    Group::WeaponSlod,
    Group::RiverSlod,
];

impl Group {
    pub const fn flag(self) -> &'static str {
        match self {
            Self::PropSlod => "MANGROVE_SKIP_PROP_SLOD",
            Self::TerrainSlod => "MANGROVE_SKIP_TERRAIN_SLOD",
            Self::GrassImposters => "MANGROVE_SKIP_GRASS_IMPOSTERS",
            Self::DistantLights => "MANGROVE_SKIP_DISTANT_LIGHTS",
            Self::PedSlod => "MANGROVE_SKIP_PED_SLOD",
            Self::WeaponSlod => "MANGROVE_SKIP_WEAPON_SLOD",
            Self::RiverSlod => "MANGROVE_SKIP_RIVER_SLOD",
        }
    }

    pub const fn effects(self) -> &'static [&'static str] {
        match self {
            Self::PropSlod => &[
                "prop_batch_slod",
                "prop_batch_slod_regiontint",
                "prop_batch_slod_regiontint_cpv",
            ],
            Self::TerrainSlod => &["terrain_slod"],
            Self::GrassImposters => &["grass_imposter_slod"],
            Self::DistantLights => &["DistantObjects"],
            Self::PedSlod => &[
                "ped_slod_constant_tint",
                "ped_slod_tint",
                "ped_slod_vertex_color",
            ],
            Self::WeaponSlod => &["weapon_slod_tint"],
            Self::RiverSlod => &[
                "water_river_slod1",
                "water_river_slod2",
                "water_river_slod3",
            ],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Flags {
    pub enabled: BTreeSet<Group>,
    pub invalid: Vec<(String, String)>,
}

/// Parse flag values without reading process environment; only exact `1` and
/// `0` have meaning. An invalid per-group setting inherits the aggregate.
pub fn parse_flags_with(mut get: impl FnMut(&str) -> Option<String>) -> Flags {
    let mut invalid = Vec::new();
    let all = match get("MANGROVE_SKIP_FAR_LAYERS").as_deref() {
        Some("1") => true,
        Some("0") | None => false,
        Some(value) => {
            invalid.push(("MANGROVE_SKIP_FAR_LAYERS".into(), value.into()));
            false
        }
    };
    let mut enabled = BTreeSet::new();
    for group in GROUPS {
        let state = match get(group.flag()).as_deref() {
            Some("1") => true,
            Some("0") => false,
            Some(value) => {
                invalid.push((group.flag().into(), value.into()));
                all
            }
            None => all,
        };
        if state {
            enabled.insert(group);
        }
    }
    Flags { enabled, invalid }
}

/// Selected record offsets and labels, excluding any record or byte-identical
/// record referenced by an unselected effect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub offset: usize,
    pub digest: [u8; 32],
    pub groups: BTreeSet<Group>,
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Retained {
    pub candidates: Vec<Candidate>,
    pub shared_records: usize,
    pub byte_aliases: usize,
}

/// Pure closure and exact-byte alias filtering. `unselected` maps record
/// offsets to full BLAKE3 values after caller-side bounded decompression.
pub fn retain_candidates(
    selected: impl IntoIterator<Item = Candidate>,
    unselected_offsets: &HashSet<usize>,
    unselected: &HashMap<usize, [u8; 32]>,
) -> Retained {
    let unselected_hashes: HashSet<[u8; 32]> = unselected.values().copied().collect();
    let mut out = Retained::default();
    let mut by_hash: HashMap<[u8; 32], Candidate> = HashMap::new();
    for candidate in selected {
        if unselected_offsets.contains(&candidate.offset) {
            out.shared_records += 1;
        } else if unselected_hashes.contains(&candidate.digest) {
            out.byte_aliases += 1;
        } else {
            by_hash
                .entry(candidate.digest)
                .and_modify(|existing| existing.groups.extend(candidate.groups.iter().copied()))
                .or_insert(candidate);
        }
    }
    out.candidates = by_hash.into_values().collect();
    out.candidates.sort_by_key(|c| c.offset);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flags(values: &[(&str, &str)]) -> Flags {
        parse_flags_with(|key| {
            values
                .iter()
                .find_map(|(k, v)| (*k == key).then(|| (*v).to_owned()))
        })
    }

    #[test]
    fn flags_default_off_and_only_exact_values_count() {
        assert!(flags(&[]).enabled.is_empty());
        assert_eq!(
            flags(&[("MANGROVE_SKIP_PROP_SLOD", "1")]).enabled,
            [Group::PropSlod].into()
        );
        let parsed = flags(&[("MANGROVE_SKIP_PROP_SLOD", "true")]);
        assert!(parsed.enabled.is_empty());
        assert_eq!(
            parsed.invalid,
            [("MANGROVE_SKIP_PROP_SLOD".into(), "true".into())]
        );
    }

    #[test]
    fn aggregate_defaults_each_group_and_explicit_zero_overrides() {
        let all = flags(&[("MANGROVE_SKIP_FAR_LAYERS", "1")]);
        assert_eq!(all.enabled.len(), GROUPS.len());
        let partial = flags(&[
            ("MANGROVE_SKIP_FAR_LAYERS", "1"),
            ("MANGROVE_SKIP_PED_SLOD", "0"),
            ("MANGROVE_SKIP_WEAPON_SLOD", "0"),
            ("MANGROVE_SKIP_RIVER_SLOD", "1"),
        ]);
        assert!(!partial.enabled.contains(&Group::PedSlod));
        assert!(!partial.enabled.contains(&Group::WeaponSlod));
        assert!(partial.enabled.contains(&Group::RiverSlod));
        assert_eq!(partial.enabled.len(), 5);
    }

    #[test]
    fn invalid_group_inherits_aggregate_and_invalid_aggregate_defaults_off() {
        let inherited = flags(&[
            ("MANGROVE_SKIP_FAR_LAYERS", "1"),
            ("MANGROVE_SKIP_PROP_SLOD", "yes"),
        ]);
        assert!(inherited.enabled.contains(&Group::PropSlod));
        assert_eq!(inherited.invalid.len(), 1);
        let disabled = flags(&[
            ("MANGROVE_SKIP_FAR_LAYERS", "yes"),
            ("MANGROVE_SKIP_PROP_SLOD", "yes"),
        ]);
        assert!(disabled.enabled.is_empty());
        assert_eq!(disabled.invalid.len(), 2);
    }

    #[test]
    fn group_effect_mapping_is_exact_and_complete() {
        assert_eq!(Group::PropSlod.effects().len(), 3);
        assert_eq!(Group::DistantLights.effects(), &["DistantObjects"]);
        assert_eq!(Group::RiverSlod.effects().len(), 3);
        assert_eq!(GROUPS.len(), 7);
    }

    #[test]
    fn protects_shared_records_and_byte_identical_aliases() {
        let shared_hash = [1; 32];
        let alias_hash = [2; 32];
        let keep_hash = [3; 32];
        let selected = [
            Candidate {
                offset: 10,
                digest: shared_hash,
                groups: [Group::PropSlod].into(),
            },
            Candidate {
                offset: 20,
                digest: alias_hash,
                groups: [Group::TerrainSlod].into(),
            },
            Candidate {
                offset: 30,
                digest: keep_hash,
                groups: [Group::RiverSlod].into(),
            },
        ];
        let offsets = [10].into();
        let aliases = [(40, alias_hash), (50, shared_hash)].into();
        let result = retain_candidates(selected, &offsets, &aliases);
        assert_eq!(result.shared_records, 1);
        assert_eq!(result.byte_aliases, 1);
        assert_eq!(result.candidates.len(), 1);
        assert_eq!(result.candidates[0].digest, keep_hash);
    }

    #[test]
    fn deduplicates_hashes_and_merges_selected_group_labels() {
        let digest = [7; 32];
        let group = |offset, group| Candidate {
            offset,
            digest,
            groups: [group].into(),
        };
        let result = retain_candidates(
            [group(1, Group::PropSlod), group(2, Group::TerrainSlod)],
            &HashSet::new(),
            &HashMap::new(),
        );
        assert_eq!(result.candidates.len(), 1);
        assert_eq!(result.candidates[0].groups.len(), 2);
    }
}
