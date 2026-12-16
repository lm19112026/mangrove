//! Why a preparation (or a page mapping) lands the flights in the air first, with the memory it is about
//! (`TARPON_LANDFIRST_WHY=1`, diagnostics only, off by default; nothing changes in what is landed or when).
//!
//! Every land-first (`host::flight::land_ahead`, the page mappings of the submit worker) is aggregated per frame
//! by: the call site and the [`Early`](crate::host::flight::Early) reason, who reads on the CPU and why (the
//! reader noted just before the call), what the flights in the air write (their footprint, by the kind of
//! write that put it there), and what that memory is (the ray-tracing path's own destinations, host copies,
//! zero-copy regions, trackers). The frame report lists them ranked by the milliseconds the thread spent landing.
//!
//! The ray-tracing path says where it writes title memory ([`note_rt`]) so that a range can be named "RT
//! bottom-level destination" and not only by its address; the title's own writes are named by the footprint tags
//! ([`TAG_NAMES`]). The plain parts (the registry, the aggregation, the report) are plain std and run in tests
//! everywhere; the classification of an address range needs the host's tables and is Windows only.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

/// Whether the census is on (`TARPON_LANDFIRST_WHY=1`).
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = TEST_ON.with(std::cell::Cell::get) {
        return on;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_LANDFIRST_WHY");
        if on {
            tracing::info!(
                "TARPON_LANDFIRST_WHY=1: every land-first is counted by site, reader, writer and memory; the report ranks them by ms"
            );
        }
        on
    })
}

#[cfg(test)]
thread_local! {
    /// Tests: [`on`] on this thread.
    pub(crate) static TEST_ON: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

// ---------------------------------------------------------------- footprint tags

/// What put a span into a flight's footprint ([`crate::host::flight::Writes::tag`]), as `tags` bytes.
pub(crate) mod tag {
    pub(crate) const BOP_VALUE: u8 = 0;
    pub(crate) const BOP_IN_PLACE: u8 = 1;
    pub(crate) const FOOTPRINT_BACK: u8 = 2;
    pub(crate) const TEXTURE_BACK: u8 = 3;
    pub(crate) const DECLARED: u8 = 4;
    pub(crate) const MARKED_COPY: u8 = 5;
    pub(crate) const COPY_BACK_WHOLE: u8 = 6;
}

/// The names of [`tag`]'s values.
pub(crate) const TAG_NAMES: [&str; 7] = [
    "bottom-of-pipe write (CPU at landing)",
    "bottom-of-pipe write into memory read in place",
    "read-back footprint",
    "texture read-back into a buffer",
    "declared shader write (title dispatch)",
    "shader-marked copy (title dispatch)",
    "title-memory program copy-back (whole copy)",
];

// ---------------------------------------------------------------- RT registry

struct RtRegion {
    end: u64,
    kind: &'static str,
}

/// The title ranges the ray-tracing path writes or reads on the GPU, by start.
static RT: Mutex<BTreeMap<u64, RtRegion>> = Mutex::new(BTreeMap::new());

/// The most regions kept (the registry restarts when it is full).
const RT_MAX: usize = 1 << 16;

/// The ray-tracing path writes or reads `[addr, addr + len)` of title memory on the GPU, as `kind` ("RT BLAS
/// destination" ...). A later note over the same bytes replaces the earlier one. Nothing with the census off.
pub fn note_rt(kind: &'static str, addr: u64, len: u64) {
    if len == 0 || !on() {
        return;
    }
    let end = addr.saturating_add(len);
    let mut map = RT.lock().unwrap_or_else(|e| e.into_inner());
    if map.len() >= RT_MAX {
        map.clear();
    }
    // Regions that start inside the new one go; one that starts before it and reaches into it is cut.
    let inside: Vec<u64> = map.range(addr..end).map(|(&k, _)| k).collect();
    for k in inside {
        map.remove(&k);
    }
    if let Some((&k, r)) = map.range_mut(..addr).next_back()
        && r.end > addr
    {
        let _ = k;
        r.end = addr;
    }
    map.insert(addr, RtRegion { end, kind });
}

/// The first registered region meeting `[from, to)`: its kind, start and end.
pub(crate) fn rt_kind_in(from: usize, to: usize) -> Option<(&'static str, u64, u64)> {
    let (from, to) = (from as u64, to as u64);
    let map = RT.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((&s, r)) = map.range(..=from).next_back()
        && r.end > from
    {
        return Some((r.kind, s, r.end));
    }
    map.range(from..to).next().map(|(&s, r)| (r.kind, s, r.end))
}

// ---------------------------------------------------------------- reader notes

/// Who is about to read title memory on the CPU (or needs the flights landed) and why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Reader {
    pub kind: &'static str,
    pub detail: String,
    /// The title memory it reads, when it is one range.
    pub range: Option<(usize, usize)>,
}

thread_local! {
    static READER: std::cell::RefCell<Option<Reader>> = const { std::cell::RefCell::new(None) };
}

/// Notes the reader of the land-first this thread is about to make (the closure runs with the census on only).
pub(crate) fn set_reader(
    kind: &'static str,
    range: Option<(usize, usize)>,
    detail: impl FnOnce() -> String,
) {
    if !on() {
        return;
    }
    let detail = detail();
    READER.with(|r| *r.borrow_mut() = Some(Reader { kind, detail, range }));
}

/// The reader noted since the last land-first of this thread, taken.
pub(crate) fn take_reader() -> Option<Reader> {
    READER.with(|r| r.borrow_mut().take())
}

/// The reader noted now, kept.
#[allow(dead_code)]
pub(crate) fn peek_reader() -> Option<Reader> {
    READER.with(|r| r.borrow().clone())
}

// ---------------------------------------------------------------- the table

/// One line of the report: where, who reads, what is written, what memory.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub site: String,
    pub reader: String,
    pub writer: String,
    pub region: String,
}

static TABLE: Mutex<Option<HashMap<Key, (u64, u64)>>> = Mutex::new(None);

/// The most distinct lines kept between two reports.
const TABLE_MAX: usize = 4096;

/// A land-first that took `us` microseconds.
pub(crate) fn record(key: Key, us: u64) {
    let mut guard = TABLE.lock().unwrap_or_else(|e| e.into_inner());
    let table = guard.get_or_insert_with(HashMap::new);
    let key = if table.len() >= TABLE_MAX && !table.contains_key(&key) {
        Key {
            site: key.site,
            reader: "(table full)".into(),
            writer: String::new(),
            region: String::new(),
        }
    } else {
        key
    };
    let e = table.entry(key).or_insert((0, 0));
    e.0 += 1;
    e.1 += us;
}

/// The ranked report lines of the last `frames` frames; the table starts again. Empty with nothing recorded.
pub(crate) fn report(frames: f64) -> Vec<String> {
    let table = TABLE.lock().unwrap_or_else(|e| e.into_inner()).take();
    let Some(table) = table.filter(|t| !t.is_empty()) else {
        return Vec::new();
    };
    let f = frames.max(f64::MIN_POSITIVE);
    let mut rows: Vec<(Key, u64, u64)> = table.into_iter().map(|(k, (n, us))| (k, n, us)).collect();
    rows.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.site.cmp(&b.0.site)));
    let total_us: u64 = rows.iter().map(|r| r.2).sum();
    let total_n: u64 = rows.iter().map(|r| r.1).sum();
    let mut out = vec![format!(
        "TARPON_LANDFIRST_WHY per frame: {:.2} land-firsts, {:.2} ms in all (the wait for the GPU included), {} \
         distinct lines; ranked by ms",
        total_n as f64 / f,
        total_us as f64 / 1e3 / f,
        rows.len()
    )];
    for (i, (k, n, us)) in rows.iter().take(24).enumerate() {
        out.push(format!(
            "TARPON_LANDFIRST_WHY #{} {:.2} ms/frame ({:.2}x, {:.1} ms each) {} | read by: {} | written by: {} | memory: {}",
            i + 1,
            *us as f64 / 1e3 / f,
            *n as f64 / f,
            *us as f64 / 1e3 / (*n).max(1) as f64,
            k.site,
            k.reader,
            if k.writer.is_empty() { "-" } else { &k.writer },
            if k.region.is_empty() { "-" } else { &k.region },
        ));
    }
    out
}

/// `bytes` as a short size.
pub(crate) fn size(bytes: u64) -> String {
    if bytes >= 1 << 20 {
        format!("{:.1} MB", bytes as f64 / (1 << 20) as f64)
    } else if bytes >= 1 << 10 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

/// A footprint's tags by kind: how many spans and bytes each (`tags`: `(from, to, tag)`), in [`TAG_NAMES`]' order.
/// With `meeting`, the spans that meet it come first, marked.
pub(crate) fn tags_summary(tags: &[(usize, usize, u8)], meeting: Option<(usize, usize)>) -> String {
    let mut n = [0u64; TAG_NAMES.len()];
    let mut bytes = [0u64; TAG_NAMES.len()];
    let mut hit = [0u64; TAG_NAMES.len()];
    for &(from, to, t) in tags {
        let t = usize::from(t).min(TAG_NAMES.len() - 1);
        n[t] += 1;
        bytes[t] += (to - from) as u64;
        if meeting.is_some_and(|(a, b)| from < b && a < to) {
            hit[t] += 1;
        }
    }
    let mut parts = Vec::new();
    for t in 0..TAG_NAMES.len() {
        if n[t] == 0 {
            continue;
        }
        let met = if meeting.is_some() {
            format!(", {} meet the read", hit[t])
        } else {
            String::new()
        };
        parts.push(format!("{}: {} spans {}{met}", TAG_NAMES[t], n[t], size(bytes[t])));
    }
    parts.join("; ")
}

// ---------------------------------------------------------------- classification (the host's tables)

/// What title memory `[from, to)` is: the ray-tracing path's destination, host copies over it, zero-copy
/// regions, trackers, and the kind of allocation. Short, and stable between frames (copy starts, not the range).
#[cfg(windows)]
pub(crate) fn classify(from: usize, to: usize) -> String {
    let to = to.max(from + 1);
    let len = to - from;
    let mut parts: Vec<String> = Vec::new();
    if let Some((kind, s, e)) = rt_kind_in(from, to) {
        parts.push(format!("{kind} {s:#x}+{:#x}", e - s));
    }
    let copies = crate::shadow::over(from, to);
    for c in copies.iter().take(3) {
        let (start, size) = c.range();
        parts.push(format!(
            "host copy {start:#x}+{} ({}{})",
            self::size(size),
            if c.dirty_bit().is_some() { "tracked" } else { "untracked" },
            if c.is_aliased() { ", read in place" } else { "" }
        ));
    }
    if copies.len() > 3 {
        parts.push(format!("and {} more copies", copies.len() - 3));
    }
    if let Some(c) = crate::shadow::find_aliased_covering(from as u64, to as u64) {
        let (start, size) = c.range();
        parts.push(format!("zero-copy region {start:#x}+{}", self::size(size)));
    } else if crate::shadow::has_aliased_overlap(from as u64, to as u64) {
        parts.push("zero-copy region (not one)".into());
    }
    if crate::watch::aliased(from, len) {
        parts.push("shown at another address".into());
    }
    if crate::watch::tracked_by_heaps(from, len) {
        parts.push("texture/heap tracker".into());
    }
    parts.push(
        if crate::direct::covers(from, len) {
            "direct title memory"
        } else {
            "not direct"
        }
        .into(),
    );
    parts.push(crate::shadow::memory_kind(from));
    parts.join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn census() -> impl Drop {
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                TEST_ON.with(|c| c.set(None));
            }
        }
        TEST_ON.with(|c| c.set(Some(true)));
        Guard
    }

    #[test]
    fn the_registry_names_the_region_a_range_meets() {
        let _on = census();
        note_rt("RT bottom-level destination", 0x1000_0000, 0x4000);
        note_rt("RT instance descriptions", 0x2000_0000, 0x400);
        let hit = rt_kind_in(0x1000_1000, 0x1000_1010).expect("inside the first");
        assert_eq!(hit.0, "RT bottom-level destination");
        assert_eq!((hit.1, hit.2), (0x1000_0000, 0x1000_4000));
        assert!(rt_kind_in(0x1000_4000, 0x1000_5000).is_none(), "past its end");
        assert_eq!(
            rt_kind_in(0x1fff_ff00, 0x2000_0010).map(|h| h.0),
            Some("RT instance descriptions"),
            "a range that starts before a region and reaches into it"
        );
    }

    #[test]
    fn a_later_note_over_the_same_bytes_replaces_the_earlier() {
        let _on = census();
        note_rt("old", 0x5000_0000, 0x1000);
        note_rt("new", 0x5000_0800, 0x1000);
        assert_eq!(rt_kind_in(0x5000_0000, 0x5000_0001).map(|h| h.0), Some("old"));
        assert_eq!(rt_kind_in(0x5000_0900, 0x5000_0901).map(|h| h.0), Some("new"));
        assert_eq!(
            rt_kind_in(0x5000_0000, 0x5000_0001).map(|h| h.2),
            Some(0x5000_0800),
            "the old one is cut where the new one starts"
        );
    }

    #[test]
    fn nothing_is_noted_with_the_census_off() {
        TEST_ON.with(|c| c.set(Some(false)));
        note_rt("never", 0x6000_0000, 0x1000);
        assert!(rt_kind_in(0x6000_0000, 0x6000_0010).is_none());
        set_reader("x", None, || panic!("the detail is made with the census on only"));
        assert!(take_reader().is_none());
        TEST_ON.with(|c| c.set(None));
    }

    #[test]
    fn the_reader_is_taken_once() {
        let _on = census();
        set_reader("texture upload", Some((16, 32)), || "3 textures".into());
        let r = take_reader().expect("noted");
        assert_eq!(r.kind, "texture upload");
        assert_eq!(r.range, Some((16, 32)));
        assert_eq!(r.detail, "3 textures");
        assert!(take_reader().is_none());
    }

    fn key(site: &str, reader: &str) -> Key {
        Key {
            site: site.into(),
            reader: reader.into(),
            writer: "w".into(),
            region: "m".into(),
        }
    }

    #[test]
    fn the_report_ranks_by_milliseconds_and_starts_again() {
        let _on = census();
        report(1.0);
        record(key("flight.rs:1 (CpuRead)", "small"), 1_000);
        record(key("flight.rs:2 (InPlace)", "big"), 30_000);
        record(key("flight.rs:2 (InPlace)", "big"), 20_000);
        let lines = report(2.0);
        assert!(lines[0].contains("1.50 land-firsts"), "{}", lines[0]);
        assert!(lines[0].contains("25.50 ms"), "{}", lines[0]);
        assert!(lines[1].contains("#1 25.00 ms/frame (1.00x, 25.0 ms each) flight.rs:2 (InPlace)"));
        assert!(lines[1].contains("read by: big"));
        assert!(lines[2].contains("#2 0.50 ms/frame"));
        assert!(report(1.0).is_empty(), "the table starts again");
    }

    #[test]
    fn the_tags_are_counted_by_kind_and_those_meeting_the_read_are_said() {
        let tags = [
            (0x100, 0x108, tag::BOP_VALUE),
            (0x200, 0x208, tag::BOP_VALUE),
            (0x4000, 0x6000, tag::DECLARED),
        ];
        let all = tags_summary(&tags, None);
        assert!(all.contains("bottom-of-pipe write (CPU at landing): 2 spans 16 B"), "{all}");
        assert!(all.contains("declared shader write (title dispatch): 1 spans 8.0 KB"), "{all}");
        let met = tags_summary(&tags, Some((0x5000, 0x5010)));
        assert!(met.contains("declared shader write (title dispatch): 1 spans 8.0 KB, 1 meet the read"));
        assert!(met.contains("2 spans 16 B, 0 meet the read"));
    }
}
