#![cfg_attr(not(windows), allow(dead_code))]

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use mangrove_game::far_layers::{self as policy, Candidate, Group};
use mangrove_game::sgd5::{self, Record};

const MAX_DECOMPRESSED: usize = 64 * 1024 * 1024;

#[derive(Debug, Default)]
pub struct InstallSummary {
    pub archive: Option<PathBuf>,
    pub selected_effects: usize,
    pub selected_records: usize,
    pub retained_records: usize,
    pub protected_shared_records: usize,
    pub protected_byte_aliases: usize,
    pub enabled: Vec<&'static str>,
}

fn flags_from_env() -> policy::Flags {
    policy::parse_flags_with(|key| std::env::var(key).ok())
}

/// Whether the effective configuration asks to filter any far-layer group.
/// This is safe to use in offline-command guards and performs no file I/O.
pub fn requested_from_env() -> bool {
    !flags_from_env().enabled.is_empty()
}

/// Offline tools do not have the title archive's effect graph and must not
/// silently proceed as if the requested filter were installed.
pub fn reject_offline(command: &str) -> Result<()> {
    if requested_from_env() {
        bail!(
            "far-layer flags require run with title shaders.rpf; {command} offline translation/replay does not apply them; unset flags for that command"
        );
    }
    Ok(())
}

/// Resolve selected effects against the title's shader database and install
/// only shader bytes that no unselected effect uses.
pub fn configure(title_dir: &Path) -> Result<InstallSummary> {
    let flags = flags_from_env();
    for (name, value) in &flags.invalid {
        eprintln!("far-layer filter: ignoring invalid {name}={value:?}");
    }
    if flags.enabled.is_empty() {
        return Ok(InstallSummary::default());
    }

    let archive = title_dir.join("shaders.rpf");
    let result = resolve_and_install(&archive, &flags.enabled)?;
    if let Some(path) = &result.archive {
        eprintln!(
            "far-layer filter: {} from {}",
            result.enabled.join(", "),
            path.display()
        );
    }
    eprintln!(
        "far-layer filter: {} effects, {} selected records, {} unique hashes installed; protected {} directly shared records and {} byte-identical aliases",
        result.selected_effects,
        result.selected_records,
        result.retained_records,
        result.protected_shared_records,
        result.protected_byte_aliases,
    );
    Ok(result)
}

fn resolve_and_install(archive: &Path, enabled: &BTreeSet<Group>) -> Result<InstallSummary> {
    let file = File::open(archive).with_context(|| {
        format!(
            "far-layer flags requested but cannot open {}",
            archive.display()
        )
    })?;
    // SAFETY: the mapping is read-only and is used only while `file` remains
    // open below. The title's shaders.rpf must stay unchanged during indexing.
    let mapped = unsafe { memmap2::MmapOptions::new().map(&file) }
        .with_context(|| format!("mapping {} for far-layer indexing", archive.display()))?;
    let mut databases = Vec::new();
    let mut cursor = 0usize;
    while let Some(relative) = memchr::memmem::find(&mapped[cursor..], sgd5::MAGIC) {
        let at = cursor + relative;
        let database = sgd5::database_at(&mapped, at).with_context(|| {
            format!(
                "{} has an unparseable SGD5 marker at {at:#x}; cannot prove far-layer shader ownership",
                archive.display()
            )
        })?;
        cursor = database.end;
        databases.push(database);
    }
    if databases.is_empty() {
        bail!(
            "{} contains no parseable SGD5 shader databases",
            archive.display()
        );
    }
    let mut wanted_names: HashMap<&str, Group> = HashMap::new();
    for &group in enabled {
        for &name in group.effects() {
            wanted_names.insert(name, group);
        }
    }
    let mut found_names = HashSet::new();
    let mut selected_by_offset: HashMap<usize, BTreeSet<Group>> = HashMap::new();
    let mut unselected_offsets = HashSet::new();
    let mut records: HashMap<usize, Record<'_>> = HashMap::new();
    let mut all_shader_offsets = HashSet::new();
    for database in &databases {
        for shader in database.shaders.iter().flatten() {
            let offset = shader.record.offset;
            records.insert(offset, shader.record);
            all_shader_offsets.insert(offset);
        }
    }
    let mut selected_effects = 0usize;

    for database in &databases {
        for effect in &database.effects {
            let group = wanted_names.get(effect.name).copied();
            if group.is_some() {
                found_names.insert(effect.name);
                selected_effects += 1;
            }
            for technique in &effect.techniques {
                for pass in &technique.passes {
                    for (stage, shader_index) in pass.shaders.iter().enumerate() {
                        let Some(shader_index) = shader_index else {
                            continue;
                        };
                        let shader = database.shaders[stage].get(*shader_index).with_context(|| {
                            format!("{} technique {} has invalid stage {stage} shader index {shader_index}", effect.name, technique.name)
                        })?;
                        let offset = shader.record.offset;
                        records.insert(offset, shader.record);
                        if let Some(group) = group {
                            selected_by_offset.entry(offset).or_default().insert(group);
                        } else {
                            unselected_offsets.insert(offset);
                        }
                    }
                }
            }
        }
    }

    // Table entries unused by any selected effect are still possible aliases
    // outside the candidate set, so include them in the unselected pool.
    for offset in all_shader_offsets {
        if !selected_by_offset.contains_key(&offset) {
            unselected_offsets.insert(offset);
        }
    }

    let mut missing: Vec<&str> = wanted_names
        .keys()
        .copied()
        .filter(|name| !found_names.contains(name))
        .collect();
    missing.sort_unstable();
    if !missing.is_empty() {
        bail!(
            "{} is missing expected selected effect(s): {}",
            archive.display(),
            missing.join(", ")
        );
    }

    let selected_record_count = selected_by_offset.len();
    let direct_shared = selected_by_offset
        .keys()
        .filter(|offset| unselected_offsets.contains(offset))
        .count();
    let selected_sizes: HashSet<usize> = selected_by_offset
        .iter()
        .filter(|(offset, _)| !unselected_offsets.contains(offset))
        .filter_map(|(offset, _)| records.get(offset).map(Record::unpacked_size))
        .collect();

    let mut total_unpacked = 0usize;
    let mut unselected_digests = HashMap::new();
    for &offset in &unselected_offsets {
        let record = records.get(&offset).expect("referenced record recorded");
        if !selected_sizes.contains(&record.unpacked_size()) {
            continue;
        }
        charge_unpacked(&mut total_unpacked, record.unpacked_size(), "alias check")?;
        let bytes = unpack_checked(record, offset)?;
        unselected_digests.insert(offset, *blake3::hash(&bytes).as_bytes());
    }

    let mut candidates = Vec::new();
    for (offset, groups) in selected_by_offset {
        if unselected_offsets.contains(&offset) {
            continue;
        }
        let record = records.get(&offset).expect("selected record recorded");
        charge_unpacked(
            &mut total_unpacked,
            record.unpacked_size(),
            "selected hashes",
        )?;
        let bytes = unpack_checked(record, offset)?;
        candidates.push(Candidate {
            offset,
            digest: *blake3::hash(&bytes).as_bytes(),
            groups,
        });
    }

    let retained = policy::retain_candidates(candidates, &unselected_offsets, &unselected_digests);
    let mut install_entries: HashMap<[u8; 32], BTreeSet<Group>> = HashMap::new();
    for candidate in &retained.candidates {
        install_entries
            .entry(candidate.digest)
            .or_default()
            .extend(candidate.groups.iter().copied());
    }
    let entries = install_entries
        .into_iter()
        .map(|(digest, groups)| {
            let labels = groups
                .into_iter()
                .map(Group::flag)
                .collect::<Vec<_>>()
                .join(",");
            (digest, labels)
        })
        .collect();
    mangrove_gpu::pipeline_filter::install(entries)
        .map_err(|error| anyhow::anyhow!("installing far-layer pipeline filter: {error}"))?;

    Ok(InstallSummary {
        archive: Some(archive.to_owned()),
        selected_effects,
        selected_records: selected_record_count,
        retained_records: retained.candidates.len(),
        protected_shared_records: direct_shared,
        protected_byte_aliases: retained.byte_aliases,
        enabled: enabled.iter().map(|group| group.flag()).collect(),
    })
}

fn unpack_checked(record: &Record<'_>, offset: usize) -> Result<Vec<u8>> {
    let bytes = record
        .unpack()
        .with_context(|| format!("cannot decompress SGD5 shader record at {offset:#x}"))?;
    validate_container(&bytes, offset)?;
    Ok(bytes)
}

fn validate_container(bytes: &[u8], offset: usize) -> Result<()> {
    if bytes.len() < 0x20 || &bytes[..4] != b"DXBC" {
        bail!("SGD5 shader record at {offset:#x} is not a valid DXBC container");
    }
    let declared = u32::from_le_bytes(bytes[0x18..0x1c].try_into().expect("four bytes")) as usize;
    if declared != bytes.len() {
        bail!(
            "SGD5 shader record at {offset:#x} unpacks to {} bytes but DXBC declares {declared}",
            bytes.len()
        );
    }
    Ok(())
}

fn charge_unpacked(total: &mut usize, size: usize, phase: &str) -> Result<()> {
    *total = total
        .checked_add(size)
        .filter(|n| *n <= MAX_DECOMPRESSED)
        .ok_or_else(|| anyhow::anyhow!("far-layer {phase} exceeds 64 MiB decompression limit"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dxbc_validation_requires_full_header_and_matching_size() {
        let mut bytes = vec![0; 0x20];
        bytes[..4].copy_from_slice(b"DXBC");
        let len = bytes.len() as u32;
        bytes[0x18..0x1c].copy_from_slice(&len.to_le_bytes());
        assert!(validate_container(&bytes, 0x10).is_ok());
        bytes[0x18..0x1c].copy_from_slice(&0x1cu32.to_le_bytes());
        assert!(validate_container(&bytes, 0x10).is_err());
        assert!(validate_container(&bytes[..0x1c], 0x10).is_err());
    }

    #[test]
    fn refuses_partial_archive_ownership_before_selecting_shaders() {
        // An empty database is valid, but the following truncated database
        // could contain an unselected effect sharing a selected shader.
        let mut bytes = vec![0; 48];
        bytes[..4].copy_from_slice(sgd5::MAGIC);
        assert_eq!(sgd5::database_at(&bytes, 0).unwrap().end, bytes.len());
        bytes.extend_from_slice(sgd5::MAGIC);
        let directory = tempfile::tempdir().unwrap();
        let archive = directory.path().join("shaders.rpf");
        std::fs::write(&archive, bytes).unwrap();
        let error = resolve_and_install(&archive, &[Group::PropSlod].into()).unwrap_err();
        assert!(error.to_string().contains("unparseable SGD5 marker"));
    }

    #[test]
    fn decompression_budget_is_charged_before_allocation_and_survives_refusal() {
        let mut charged = MAX_DECOMPRESSED - 8;
        charge_unpacked(&mut charged, 8, "test").unwrap();
        assert_eq!(charged, MAX_DECOMPRESSED);
        assert!(charge_unpacked(&mut charged, 1, "test").is_err());
        assert_eq!(charged, MAX_DECOMPRESSED);
        assert!(charge_unpacked(&mut charged, usize::MAX, "test").is_err());
        assert_eq!(charged, MAX_DECOMPRESSED);
    }
}
