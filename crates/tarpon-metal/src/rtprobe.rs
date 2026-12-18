//! `TARPON_RT_PREENCODE_PROBE=1`: the counting half of the question "would an
//! early encode of a piece of ray-tracing work have read what the encode in
//! place reads?". No command buffer is made early and nothing here touches
//! state: a piece's exact inputs are written down at an ask point and again
//! right before it is encoded in place on the launch path, and the two are
//! compared.
//!
//! This module holds no GPU object and no title state. It is the record
//! format, the comparison and the counters, so that they run as plain unit
//! tests on a Mac without a GPU. What a record contains (the selected Metal
//! buffers and GPU addresses of every address range a piece touches, its heap
//! entry lists and its flags) is gathered by `tarpon-hle`'s `rt_metal_build`.
//!
//! A record is a list of sections `kind, length, words...`, stored in full
//! (never as a hash), so that the first field that differs can be named.

use std::fmt::Write as _;

/// Where a piece's inputs are written down ahead of its launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Point {
    /// When the flight's launch job is made (`submit_launch`), before the landing it may wait for.
    Submit,
    /// When the job is let go to the launch worker, right after that landing (`release`).
    Release,
}

impl Point {
    pub const COUNT: usize = 2;
    pub const NAMES: [&'static str; 2] = ["submit", "release"];
}

/// What kind of input a section holds (and so what differs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum Field {
    /// Switches, state flags and the structure of the piece's items.
    Flags = 1,
    /// The selected `(title address, length, GPU address)` triples.
    Segments = 2,
    /// The selected Metal buffer handles.
    Arena = 3,
    /// A heap entry list (`rt_slots`, `rt_leaf_slots`).
    Slots = 4,
    /// Whether the title memory source (`rt_memory`) was there at all.
    NoMemory = 5,
}

impl Field {
    pub const COUNT: usize = 5;
    pub const NAMES: [&'static str; 5] = ["flags", "segments", "arena", "slots", "no memory"];

    fn from_word(w: u64) -> Option<Field> {
        Some(match w {
            1 => Field::Flags,
            2 => Field::Segments,
            3 => Field::Arena,
            4 => Field::Slots,
            5 => Field::NoMemory,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        Self::NAMES[self as usize - 1]
    }
}

/// One piece's inputs, as sections in the order the piece reads them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Inputs(Vec<u64>);

impl Inputs {
    pub fn new() -> Self {
        Self(Vec::new())
    }

    /// Wraps words made by [`Inputs::words`] (the form they cross the DLL boundary in).
    pub fn from_words(words: Vec<u64>) -> Self {
        Self(words)
    }

    pub fn words(&self) -> &[u64] {
        &self.0
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Appends a section.
    pub fn push(&mut self, field: Field, words: &[u64]) {
        self.0.push(field as u64);
        self.0.push(words.len() as u64);
        self.0.extend_from_slice(words);
    }

    /// The sections, in order; `None` for a field word this version does not know, or a cut section.
    fn sections(&self) -> Vec<(Option<Field>, &[u64])> {
        let mut out = Vec::new();
        let mut at = 0;
        while at + 2 <= self.0.len() {
            let len = self.0[at + 1] as usize;
            let end = (at + 2).saturating_add(len).min(self.0.len());
            out.push((Field::from_word(self.0[at]), &self.0[at + 2..end]));
            at = end;
        }
        out
    }

    /// The first field in which `self` and `other` differ, or `None` if they are the same. Sections are
    /// compared pairwise in order; where one record has more sections than the other, the first extra
    /// section's field is the difference (its piece reads something the other does not).
    pub fn first_difference(&self, other: &Inputs) -> Option<Field> {
        if self.0 == other.0 {
            return None;
        }
        let (a, b) = (self.sections(), other.sections());
        for k in 0..a.len().max(b.len()) {
            match (a.get(k), b.get(k)) {
                (Some(x), Some(y)) if x == y => {}
                (Some((f, _)), Some((g, _))) => {
                    // The same section kind with other words: that kind. A different kind: a missing memory
                    // source if either is that, else the structure of the piece's items.
                    return Some(if f == g {
                        f.unwrap_or(Field::Flags)
                    } else if *f == Some(Field::NoMemory) || *g == Some(Field::NoMemory) {
                        Field::NoMemory
                    } else {
                        Field::Flags
                    });
                }
                (Some((f, _)), None) | (None, Some((f, _))) => return Some(f.unwrap_or(Field::Flags)),
                (None, None) => {}
            }
        }
        Some(Field::Flags)
    }
}

/// What one comparison found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    /// The inputs are the same.
    Equal,
    /// The inputs differ; the first field that does.
    Differ(Field),
}

/// What was written down at an ask point: the inputs and the global guard value of `TARPON_RT_PREENCODE`
/// at that moment (so that "the guard moved but the inputs are equal" can be counted).
#[derive(Clone, Debug, Default)]
pub struct Asked {
    pub inputs: Inputs,
    pub guard: u64,
}

/// Counters of the comparisons, per ask point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Tally {
    /// Pieces encoded in place with the ask point written down.
    pub compared: [u64; Point::COUNT],
    pub equal: [u64; Point::COUNT],
    /// Differences by their first field.
    pub differ: [[u64; Field::COUNT]; Point::COUNT],
    /// Pieces encoded in place with nothing written down at this point (a cut flight, the second lane's).
    pub not_asked: [u64; Point::COUNT],
    /// The global guard moved between the ask point and the encode, yet the inputs are equal: what
    /// a narrower guard would have saved.
    pub guard_moved_equal: [u64; Point::COUNT],
    /// The global guard did not move, yet the inputs differ (the global guard would have missed it).
    pub guard_still_differ: [u64; Point::COUNT],
    /// Pieces encoded in place on the launch path.
    pub pieces: u64,
}

impl Tally {
    pub const fn new() -> Self {
        Self {
            compared: [0; Point::COUNT],
            equal: [0; Point::COUNT],
            differ: [[0; Field::COUNT]; Point::COUNT],
            not_asked: [0; Point::COUNT],
            guard_moved_equal: [0; Point::COUNT],
            guard_still_differ: [0; Point::COUNT],
            pieces: 0,
        }
    }

    /// Compares the inputs `now` (about to be encoded in place, global guard value `guard_now`) with what was
    /// asked at `point`.
    pub fn note(&mut self, point: Point, asked: Option<&Asked>, now: &Inputs, guard_now: u64) -> Option<Verdict> {
        let p = point as usize;
        let Some(asked) = asked else {
            self.not_asked[p] += 1;
            return None;
        };
        self.compared[p] += 1;
        let verdict = match asked.inputs.first_difference(now) {
            None => {
                self.equal[p] += 1;
                if asked.guard != guard_now {
                    self.guard_moved_equal[p] += 1;
                }
                Verdict::Equal
            }
            Some(f) => {
                self.differ[p][f as usize - 1] += 1;
                if asked.guard == guard_now {
                    self.guard_still_differ[p] += 1;
                }
                Verdict::Differ(f)
            }
        };
        Some(verdict)
    }

    pub fn differing(&self, p: usize) -> u64 {
        self.differ[p].iter().sum()
    }

    /// Adds `other` (the since-the-start totals).
    pub fn add(&mut self, o: &Tally) {
        for p in 0..Point::COUNT {
            self.compared[p] += o.compared[p];
            self.equal[p] += o.equal[p];
            self.not_asked[p] += o.not_asked[p];
            self.guard_moved_equal[p] += o.guard_moved_equal[p];
            self.guard_still_differ[p] += o.guard_still_differ[p];
            for f in 0..Field::COUNT {
                self.differ[p][f] += o.differ[p][f];
            }
        }
        self.pieces += o.pieces;
    }

    /// The field with the most differences at `p`, or `None` if none.
    pub fn top_field(&self, p: usize) -> Option<Field> {
        let (i, n) = self.differ[p].iter().enumerate().max_by_key(|&(i, &n)| (n, std::cmp::Reverse(i)))?;
        (*n > 0).then(|| Field::from_word(i as u64 + 1)).flatten()
    }

    /// Share of the compared pieces whose inputs were equal at `p`, in percent (100 when none was compared).
    pub fn equal_percent(&self, p: usize) -> f64 {
        if self.compared[p] == 0 { 100.0 } else { 100.0 * self.equal[p] as f64 / self.compared[p] as f64 }
    }
}

/// The step-2 pass criterion of `rtpre-fix-2026-12-16.md`: equal for at least this share, in percent.
pub const PASS_EQUAL_PERCENT: f64 = 99.5;
/// An abort (a piece whose inputs differ makes every outstanding early encode be redone in place) no more
/// often than once per this many real frames.
pub const PASS_FRAMES_PER_ABORT: f64 = 5.0;

/// The log line for the counters of one interval over `presents` presents (`tally`) and since the start
/// (`total`). The abort rate is given per 10 presents, which is about 5 real frames where a real frame is
/// 2 presents (rtpre-group: 2.0 to 2.1), so the criterion reads as "at most 1.0".
pub fn line(tally: &Tally, total: &Tally, presents: f64) -> String {
    let per = presents.max(1.0);
    let mut s = format!(
        "TARPON_RT_PREENCODE_PROBE per present: {:.1} pieces encoded in place",
        tally.pieces as f64 / per
    );
    for p in 0..Point::COUNT {
        let d = tally.differ[p];
        let _ = write!(
            s,
            "; at {}: equal {:.1}, differ {:.1} (segments {:.1}, arena {:.1}, slots {:.1}, flags {:.1}, no memory {:.1}), not asked {:.1}; \
             first differing field {}; global guard moved but inputs equal {:.1}, guard unmoved but inputs differ {:.1}; \
             aborts per 10 presents {:.2} (limit {:.1} per 5 real frames); equal {:.2} % in all ({} of {})",
            Point::NAMES[p],
            tally.equal[p] as f64 / per,
            tally.differing(p) as f64 / per,
            d[Field::Segments as usize - 1] as f64 / per,
            d[Field::Arena as usize - 1] as f64 / per,
            d[Field::Slots as usize - 1] as f64 / per,
            d[Field::Flags as usize - 1] as f64 / per,
            d[Field::NoMemory as usize - 1] as f64 / per,
            tally.not_asked[p] as f64 / per,
            tally.top_field(p).map_or("none", Field::name),
            tally.guard_moved_equal[p] as f64 / per,
            tally.guard_still_differ[p] as f64 / per,
            tally.differing(p) as f64 * 10.0 / per,
            1.0,
            total.equal_percent(p),
            total.equal[p],
            total.compared[p],
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(flags: u64, segs: &[u64], arena: &[u64], slots: &[u64]) -> Inputs {
        let mut i = Inputs::new();
        i.push(Field::Flags, &[flags]);
        i.push(Field::Segments, segs);
        i.push(Field::Arena, arena);
        i.push(Field::Slots, slots);
        i
    }

    #[test]
    fn the_same_inputs_are_equal() {
        let a = rec(7, &[0x1000, 0x100, 0x9000], &[11], &[5, 6]);
        assert_eq!(a.first_difference(&a.clone()), None);
        assert_eq!(Inputs::new().first_difference(&Inputs::new()), None);
    }

    #[test]
    fn the_first_differing_field_is_named() {
        let a = rec(7, &[0x1000, 0x100, 0x9000], &[11], &[5, 6]);
        assert_eq!(a.first_difference(&rec(6, &[0x1000, 0x100, 0x9000], &[11], &[5, 6])), Some(Field::Flags));
        // A moved mapping: the GPU address changed.
        assert_eq!(a.first_difference(&rec(7, &[0x1000, 0x100, 0xA000], &[11], &[5, 6])), Some(Field::Segments));
        // A longer selection.
        assert_eq!(
            a.first_difference(&rec(7, &[0x1000, 0x100, 0x9000, 0x2000, 0x100, 0xB000], &[11], &[5, 6])),
            Some(Field::Segments)
        );
        assert_eq!(a.first_difference(&rec(7, &[0x1000, 0x100, 0x9000], &[12], &[5, 6])), Some(Field::Arena));
        assert_eq!(a.first_difference(&rec(7, &[0x1000, 0x100, 0x9000], &[11], &[5, 7])), Some(Field::Slots));
        assert_eq!(a.first_difference(&rec(7, &[0x1000, 0x100, 0x9000], &[11], &[5])), Some(Field::Slots));
        // Several differ: the first in reading order.
        assert_eq!(a.first_difference(&rec(7, &[0x1000, 0x100, 0xA000], &[12], &[9])), Some(Field::Segments));
    }

    #[test]
    fn a_section_boundary_is_not_confused_with_content() {
        // Words moving from one section to the next do not make the records equal.
        let mut a = Inputs::new();
        a.push(Field::Segments, &[1, 2]);
        a.push(Field::Arena, &[3]);
        let mut b = Inputs::new();
        b.push(Field::Segments, &[1]);
        b.push(Field::Arena, &[2, 3]);
        assert_ne!(a, b);
        assert_eq!(a.first_difference(&b), Some(Field::Segments));
    }

    #[test]
    fn a_missing_memory_source_is_told_from_a_changed_structure() {
        let a = rec(7, &[1, 2, 3], &[4], &[5]);
        let mut b = Inputs::new();
        b.push(Field::Flags, &[7]);
        b.push(Field::NoMemory, &[1]);
        assert_eq!(a.first_difference(&b), Some(Field::NoMemory));
        let mut c = Inputs::new();
        c.push(Field::Flags, &[7]);
        c.push(Field::Slots, &[1]);
        assert_eq!(a.first_difference(&c), Some(Field::Flags));
    }

    #[test]
    fn extra_or_missing_sections_name_the_extra_field() {
        let mut a = rec(7, &[1, 2, 3], &[4], &[5]);
        let b = a.clone();
        a.push(Field::NoMemory, &[1]);
        assert_eq!(a.first_difference(&b), Some(Field::NoMemory));
        assert_eq!(b.first_difference(&a), Some(Field::NoMemory));
    }

    #[test]
    fn the_tally_counts_by_ask_point_and_by_guard() {
        let mut t = Tally::default();
        let base = rec(7, &[1, 2, 3], &[4], &[5]);
        let moved = rec(7, &[1, 2, 9], &[4], &[5]);
        let asked = Asked { inputs: base.clone(), guard: 10 };
        // Equal, guard moved: the narrow guard would have kept it.
        assert_eq!(t.note(Point::Submit, Some(&asked), &base, 11), Some(Verdict::Equal));
        // Equal, guard unmoved.
        assert_eq!(t.note(Point::Submit, Some(&asked), &base, 10), Some(Verdict::Equal));
        // Different, guard unmoved: the global guard would have missed it.
        assert_eq!(t.note(Point::Release, Some(&asked), &moved, 10), Some(Verdict::Differ(Field::Segments)));
        // Different, guard moved.
        assert_eq!(t.note(Point::Release, Some(&asked), &moved, 12), Some(Verdict::Differ(Field::Segments)));
        // Nothing asked at the release point.
        assert_eq!(t.note(Point::Release, None, &base, 10), None);
        assert_eq!(t.compared, [2, 2]);
        assert_eq!(t.equal, [2, 0]);
        assert_eq!(t.differing(0), 0);
        assert_eq!(t.differing(1), 2);
        assert_eq!(t.differ[1][Field::Segments as usize - 1], 2);
        assert_eq!(t.not_asked, [0, 1]);
        assert_eq!(t.guard_moved_equal, [1, 0]);
        assert_eq!(t.guard_still_differ, [0, 1]);
        assert_eq!(t.top_field(1), Some(Field::Segments));
        assert_eq!(t.top_field(0), None);
        assert!((t.equal_percent(0) - 100.0).abs() < 1e-9);
        assert!(t.equal_percent(1).abs() < 1e-9);
    }

    #[test]
    fn totals_add_up_and_the_line_reports_the_rates() {
        let mut a = Tally::default();
        let base = rec(7, &[1, 2, 3], &[4], &[5]);
        let other = rec(7, &[1, 2, 3], &[4], &[6]);
        let asked = Asked { inputs: base.clone(), guard: 1 };
        for _ in 0..9 {
            a.note(Point::Submit, Some(&asked), &base, 1);
        }
        a.note(Point::Submit, Some(&asked), &other, 1);
        a.pieces = 10;
        let mut total = Tally::default();
        total.add(&a);
        total.add(&a);
        assert_eq!(total.compared[0], 20);
        assert_eq!(total.differ[0][Field::Slots as usize - 1], 2);
        assert!((total.equal_percent(0) - 90.0).abs() < 1e-9);
        let l = line(&a, &total, 5.0);
        assert!(l.starts_with("TARPON_RT_PREENCODE_PROBE per present: 2.0 pieces"), "{l}");
        assert!(l.contains("at submit: equal 1.8, differ 0.2 (segments 0.0, arena 0.0, slots 0.2"), "{l}");
        assert!(l.contains("first differing field slots"), "{l}");
        assert!(l.contains("aborts per 10 presents 2.00"), "{l}");
        assert!(l.contains("equal 90.00 % in all (18 of 20)"), "{l}");
        assert!(l.contains("at release: equal 0.0, differ 0.0"), "{l}");
        assert!(l.contains("first differing field none"), "{l}");
    }
}
