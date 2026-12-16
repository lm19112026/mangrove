//! Census for a GPU-timeline texture staging idea (`TARPON_GPUSTAGE_CENSUS=1`,
//! off by default; it only counts, nothing changes).
//!
//! Per real frame it answers, for the textures a landing stages
//! ([`super::staging_behind::run`]): how they are stored (tracked host pages,
//! read in place, untracked other), their swizzle mode and element size,
//! whether the landing's refresh found changed bytes, and what writes meet
//! them (the [`WRITER_NAMES`] bits, from the flights' write footprint).
//! It also counts the land-firsts of the sites `InPlace` and `CpuRead`
//! by what the landing staged: nothing ran, queued textures ran but none
//! uploaded (false positives), or something uploaded; with their ms and
//! the writer bits of the textures involved.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::OnceLock;

use super::staging_behind::Late;

/// Writer tags (bit `1 << tag` of a texture's mask).
pub(crate) const TAG_DECLARED_COPY: u8 = 0;
pub(crate) const TAG_LANDING_KNOWN: u8 = 1;
pub(crate) const TAG_COPY_WHOLE: u8 = 2;
pub(crate) const TAG_INPLACE_MARKED: u8 = 3;
pub(crate) const TAG_INPLACE_DECLARED: u8 = 4;
pub(crate) const TAG_MARK_OWNER: u8 = 5;

const WRITER_NAMES: [&str; 6] = [
    "declared-host-copy",
    "landing-known(bop/readback)",
    "host-copy-whole(marked)",
    "in-place-marked-bound",
    "in-place-declared",
    "mark-owner-bound",
];

pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_GPUSTAGE_CENSUS");
        if on {
            tracing::info!(
                "TARPON_GPUSTAGE_CENSUS=1: staged textures counted by storage, swizzle, element size, change and \
                 writer; land-firsts (InPlace, CpuRead) counted by what the landing staged; nothing changes"
            );
        }
        on
    })
}

fn names(mask: u8) -> String {
    let parts: Vec<&str> = (0..6)
        .filter(|b| mask & (1 << b) != 0)
        .map(|b| WRITER_NAMES[b])
        .collect();
    if parts.is_empty() {
        "none".into()
    } else {
        parts.join("+")
    }
}

/// (storage 0 tracked / 1 untracked read in place / 2 untracked other, swizzle, element bytes, writer mask).
type TexKey = (u8, u32, u32, u8);
/// Textures staged at landings, and those whose refresh found changed bytes.
type TexVal = (u64, u64);
/// (site name, outcome, writer mask).
type LandKey = (&'static str, &'static str, u8);
/// (count, microseconds).
type LandVal = (u64, u64);

#[derive(Default)]
struct Totals {
    textures: HashMap<TexKey, TexVal>,
    lands: HashMap<LandKey, LandVal>,
    landings: u64,
    landings_nothing: u64,
}

static TOTALS: Mutex<Option<Totals>> = Mutex::new(None);

/// What the landings run on this thread staged since [`begin_land`].
#[derive(Clone, Copy, Default)]
struct Acc {
    runs: u64,
    uploads: u64,
    queued_mask: u8,
    uploaded_mask: u8,
}

thread_local! {
    static ACC: std::cell::Cell<Acc> = const { std::cell::Cell::new(Acc { runs: 0, uploads: 0, queued_mask: 0, uploaded_mask: 0 }) };
}

/// A landing's staging ran `late`, whose refresh gave `uploaded[i]`.
pub(super) fn landing(late: &[&Late], uploaded: &[bool]) {
    if !on() {
        return;
    }
    let mut acc = ACC.get();
    acc.runs += 1;
    let mut totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    let totals = totals.get_or_insert_with(Totals::default);
    totals.landings += 1;
    if !uploaded.iter().any(|&u| u) {
        totals.landings_nothing += 1;
    }
    for (l, &up) in late.iter().zip(uploaded) {
        let (storage, swizzle, elem) = l.staging.census_facts();
        let e = totals
            .textures
            .entry((storage, swizzle, elem, l.census))
            .or_default();
        e.0 += 1;
        e.1 += u64::from(up);
        acc.queued_mask |= l.census;
        if up {
            acc.uploads += 1;
            acc.uploaded_mask |= l.census;
        }
    }
    ACC.set(acc);
}

/// Before a `land_ahead` lands the flights on this thread.
pub(crate) fn begin_land() {
    if on() {
        ACC.set(Acc::default());
    }
}

/// After it, for `site` ("InPlace" or "CpuRead"), taking `us` microseconds.
pub(crate) fn end_land(site: &'static str, us: u64) {
    if !on() {
        return;
    }
    let acc = ACC.get();
    let (outcome, mask) = if acc.runs == 0 {
        ("no stage ran", 0)
    } else if acc.uploads == 0 {
        ("FALSE POSITIVE: stage ran, nothing uploaded", acc.queued_mask)
    } else {
        ("stage uploaded", acc.uploaded_mask)
    };
    let mut totals = TOTALS.lock().unwrap_or_else(|e| e.into_inner());
    let e = totals
        .get_or_insert_with(Totals::default)
        .lands
        .entry((site, outcome, mask))
        .or_default();
    e.0 += 1;
    e.1 += us;
}

/// The census line(s) of the frame report.
pub(super) fn log(frames: f64) {
    if !on() {
        return;
    }
    let Some(totals) = TOTALS.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return;
    };
    let frames = frames.max(f64::MIN_POSITIVE);
    let storage = |s: u8| ["tracked", "in-place", "untracked-other"][s as usize];
    let mut tex: Vec<_> = totals.textures.into_iter().collect();
    tex.sort_by_key(|&(k, (n, _))| (std::cmp::Reverse(n), k));
    let tex: Vec<String> = tex
        .iter()
        .take(16)
        .map(|&((s, sw, el, m), (n, up))| {
            format!(
                "{} swz {sw} elem {el}B writer [{}]: {:.1} staged, {:.2} uploaded",
                storage(s),
                names(m),
                n as f64 / frames,
                up as f64 / frames
            )
        })
        .collect();
    tracing::info!(
        "TARPON_GPUSTAGE_CENSUS per frame: landings that staged {:.2} (of them with nothing uploaded {:.2}); \
         textures: {}",
        totals.landings as f64 / frames,
        totals.landings_nothing as f64 / frames,
        tex.join("; ")
    );
    let mut lands: Vec<_> = totals.lands.into_iter().collect();
    lands.sort_by_key(|&(k, (_, us))| (std::cmp::Reverse(us), k));
    let lands: Vec<String> = lands
        .iter()
        .map(|&((site, outcome, mask), (n, us))| {
            format!(
                "{site} {outcome} writers [{}]: {:.2}x, {:.1} ms",
                names(mask),
                n as f64 / frames,
                us as f64 / 1000.0 / frames
            )
        })
        .collect();
    tracing::info!(
        "TARPON_GPUSTAGE_CENSUS land-firsts per frame (ms include the GPU wait): {}",
        lands.join("; ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writer_names_list_every_bit_set() {
        assert_eq!(names(0), "none");
        assert_eq!(
            names(1 << TAG_INPLACE_MARKED | 1 << TAG_MARK_OWNER),
            "in-place-marked-bound+mark-owner-bound"
        );
    }

    #[test]
    fn mask_collects_the_tags_of_meeting_spans_only() {
        let mut w = super::super::Writes::default();
        w.census.push((10, 20, TAG_DECLARED_COPY));
        w.census.push((100, 200, TAG_COPY_WHOLE));
        assert_eq!(w.census_mask(15, 30), 1 << TAG_DECLARED_COPY);
        assert_eq!(w.census_mask(0, 10), 0);
        assert_eq!(w.census_mask(0, 150), 1 << TAG_DECLARED_COPY | 1 << TAG_COPY_WHOLE);
    }
}
