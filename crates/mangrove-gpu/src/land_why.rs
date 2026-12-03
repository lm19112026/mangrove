//! Why each host flight was not quiet at landing (`MANGROVE_LAND_WHY=1`,
//! counting only). Without `MANGROVE_PREP_AHEAD`, the submit worker prepares
//! the next submission only once the one in the air has landed. With it, a
//! flight that is not quiet still lands first, and with `=ranges` only the
//! reasons whose writes are known before the flight runs (declared ranges,
//! write marks, bottom-of-pipe writes) let a preparation go ahead. This line
//! counts the reasons per landed flight, so the one blocker that alone holds
//! most flights shows: "with each reason (any, the only one)", and of the
//! reasons not known before a flight runs, the flights where it is the only
//! one (the rest ranges-known). The `MANGROVE_PREP_AHEAD` probe counts each
//! reason too, but only with that switch on, and not alone. Plain std, so
//! its tests run everywhere.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The reasons, in `host::flight::NotQuiet`'s bit order.
pub(crate) const REASONS: usize = 7;

const NAMES: [&str; REASONS] = [
    "declared ranges",
    "write marks",
    "work after",
    "bottom-of-pipe writes",
    "read-backs",
    "table textures",
    "uploads",
];

/// The reasons whose writes are not known before the flight runs, so
/// `MANGROVE_PREP_AHEAD=ranges` lands the flight first: work after it,
/// read-backs, table textures, uploads.
const UNKNOWN: u8 = (1 << 2) | (1 << 4) | (1 << 5) | (1 << 6);

/// Whether the reasons are counted (`MANGROVE_LAND_WHY=1`).
#[cfg(windows)]
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("MANGROVE_LAND_WHY");
        if on {
            tracing::info!("counting why each host flight lands before the next is prepared (MANGROVE_LAND_WHY=1)");
        }
        on
    })
}

/// Counts since the last frame report.
pub(crate) struct Counts {
    landed: AtomicU64,
    quiet: AtomicU64,
    /// Not quiet, only for reasons known before it ran.
    known_only: AtomicU64,
    any: [AtomicU64; REASONS],
    only: [AtomicU64; REASONS],
    /// The flight's one reason not known before it ran (any known ones aside).
    unknown_only: [AtomicU64; REASONS],
}

impl Counts {
    pub(crate) const fn new() -> Self {
        Self {
            landed: AtomicU64::new(0),
            quiet: AtomicU64::new(0),
            known_only: AtomicU64::new(0),
            any: [const { AtomicU64::new(0) }; REASONS],
            only: [const { AtomicU64::new(0) }; REASONS],
            unknown_only: [const { AtomicU64::new(0) }; REASONS],
        }
    }

    /// A flight landed, not quiet for `reasons` (`NotQuiet` bits).
    pub(crate) fn landed(&self, reasons: u8) {
        self.landed.fetch_add(1, Relaxed);
        if reasons == 0 {
            self.quiet.fetch_add(1, Relaxed);
            return;
        }
        let unknown = reasons & UNKNOWN;
        if unknown == 0 {
            self.known_only.fetch_add(1, Relaxed);
        }
        let each = self.any.iter().zip(&self.only).zip(&self.unknown_only);
        for (r, ((any, only), unknown_only)) in each.enumerate() {
            let bit = 1u8 << r;
            if reasons & bit != 0 {
                any.fetch_add(1, Relaxed);
            }
            if reasons == bit {
                only.fetch_add(1, Relaxed);
            }
            if unknown == bit {
                unknown_only.fetch_add(1, Relaxed);
            }
        }
    }

    /// The report's line over `frames` frames, the counts reset; `None` if
    /// no flight landed.
    pub(crate) fn line(&self, frames: f64) -> Option<String> {
        let take = |a: &AtomicU64| a.swap(0, Relaxed);
        let landed = take(&self.landed);
        let quiet = take(&self.quiet);
        let known_only = take(&self.known_only);
        let any = self.any.each_ref().map(take);
        let only = self.only.each_ref().map(take);
        let unknown_only = self.unknown_only.each_ref().map(take);
        if landed == 0 || frames <= 0.0 {
            return None;
        }
        let per = |n: u64| n as f64 / frames;
        let each = (0..REASONS)
            .map(|r| format!("{} {:.1}/{:.1}", NAMES[r], per(any[r]), per(only[r])))
            .collect::<Vec<_>>()
            .join(", ");
        let unknown = (0..REASONS)
            .filter(|&r| UNKNOWN & (1 << r) != 0)
            .map(|r| format!("{} {:.1}", NAMES[r], per(unknown_only[r])))
            .collect::<Vec<_>>()
            .join(", ");
        Some(format!(
            "why host flights landed before the next was prepared, per frame: landed {:.1}, quiet {:.1}; \
             with each reason (any/the only one): {each}; only for reasons known before they run (declared \
             ranges, write marks, bottom-of-pipe writes) {:.1}; the one reason not known before it runs, the \
             rest known: {unknown} (MANGROVE_LAND_WHY=1)",
            per(landed),
            per(quiet),
            per(known_only),
        ))
    }
}

/// The landings' counts.
#[cfg(windows)]
pub(crate) static COUNTS: Counts = Counts::new();

#[cfg(test)]
mod tests {
    use super::*;

    const DECLARED: u8 = 1 << 0;
    const MARKS: u8 = 1 << 1;
    const AFTER: u8 = 1 << 2;
    const BOP: u8 = 1 << 3;
    const TEXTURES: u8 = 1 << 5;

    #[test]
    fn each_reason_counts_any_and_alone_and_the_one_not_known_before() {
        let c = Counts::new();
        c.landed(0); // quiet
        c.landed(MARKS); // marks alone, known only
        c.landed(MARKS | BOP | TEXTURES); // textures the one unknown
        c.landed(AFTER | TEXTURES | MARKS); // two unknown: no "one unknown"
        c.landed(AFTER); // after alone
        let line = c.line(1.0).expect("flights landed");
        assert!(line.contains("landed 5.0, quiet 1.0"), "{line}");
        assert!(line.contains("write marks 3.0/1.0"), "{line}");
        assert!(line.contains("work after 2.0/1.0"), "{line}");
        assert!(line.contains("table textures 2.0/0.0"), "{line}");
        assert!(line.contains("bottom-of-pipe writes 1.0/0.0"), "{line}");
        assert!(line.contains("declared ranges 0.0/0.0"), "{line}");
        assert!(
            line.contains("bottom-of-pipe writes) 1.0;"),
            "known only: {line}"
        );
        assert!(
            line.contains(
                "rest known: work after 1.0, read-backs 0.0, table textures 1.0, uploads 0.0"
            ),
            "{line}"
        );
    }

    #[test]
    fn per_frame_and_reset_after_the_line() {
        let c = Counts::new();
        for _ in 0..4 {
            c.landed(DECLARED);
        }
        let line = c.line(2.0).expect("flights landed");
        assert!(line.contains("landed 2.0, quiet 0.0"), "{line}");
        assert!(line.contains("declared ranges 2.0/2.0"), "{line}");
        assert_eq!(c.line(2.0), None, "the counts start again");
    }
}
