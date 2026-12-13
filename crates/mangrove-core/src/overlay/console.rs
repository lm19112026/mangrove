//! The log console: a tracing layer that keeps the last lines of the log for
//! the overlay to show.
//!
//! While capture is off the layer costs one atomic load per event: nothing is
//! formatted and nothing is allocated. While it is on, an event is kept when
//! it passes the console's filter: errors and warnings (up to the level
//! setting), and `info` lines of the selected target when the level is
//! `info`. Only events the log filter (`MANGROVE_LOG`) lets through reach the
//! layer; `debug` and `trace` are never kept.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::Layer;
use tracing_subscriber::layer::Context;

use super::registry::Id;
use super::screen::{Screen, color, wrap};

/// Lines the ring keeps.
pub const CAPACITY: usize = 200;

/// The target choices: the menu's name and the prefix of the tracing targets
/// it selects (`all` selects every target).
pub const TARGETS: [(&str, &str); 6] = [
    ("all", ""),
    ("mm", "mm"),
    ("gpu", "mangrove_gpu"),
    ("d3d12", "mangrove_d3d12"),
    ("hle", "mangrove_hle"),
    ("loader", "mangrove_loader"),
];

/// 0 error, 1 warn, 2 info.
fn rank(level: &Level) -> Option<u8> {
    match *level {
        Level::ERROR => Some(0),
        Level::WARN => Some(1),
        Level::INFO => Some(2),
        _ => None,
    }
}

fn tag(rank: u8) -> &'static str {
    ["ERROR", "WARN ", "INFO "][usize::from(rank.min(2))]
}

/// Whether `target` is one the choice `index` of [`TARGETS`] selects.
pub fn target_matches(index: usize, target: &str) -> bool {
    let prefix = TARGETS.get(index).map_or("", |t| t.1);
    prefix.is_empty()
        || target == prefix
        || target
            .strip_prefix(prefix)
            .is_some_and(|r| r.starts_with("::"))
}

/// Whether a line of `rank` from `target` is kept with the level setting
/// `max_rank` and target choice `index`: errors and warnings (as far as the
/// level allows) always, `info` only from the selected target.
pub fn accepts(rank: u8, target: &str, max_rank: u8, index: usize) -> bool {
    rank <= max_rank && (rank <= 1 || target_matches(index, target))
}

/// One kept line.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    pub rank: u8,
    /// Seconds since the first event the layer saw.
    pub secs: f32,
    pub target: String,
    pub text: String,
}

impl Line {
    /// How the line reads: `  123.4 WARN  gpu: text`.
    pub fn render(&self) -> String {
        let target = self
            .target
            .strip_prefix("mangrove_")
            .unwrap_or(&self.target);
        format!(
            "{:7.1} {} {}: {}",
            self.secs,
            tag(self.rank),
            target,
            self.text
        )
    }
}

/// The last [`CAPACITY`] lines.
#[derive(Debug, Default)]
pub struct Ring {
    lines: VecDeque<Line>,
}

impl Ring {
    pub const fn new() -> Self {
        Self {
            lines: VecDeque::new(),
        }
    }

    /// Adds a line, dropping the oldest at capacity; returns whether one was
    /// dropped.
    pub fn push(&mut self, line: Line) -> bool {
        let full = self.lines.len() >= CAPACITY;
        if full {
            self.lines.pop_front();
        }
        self.lines.push_back(line);
        full
    }

    pub fn len(&self) -> usize {
        self.lines.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    pub fn lines(&self) -> impl Iterator<Item = &Line> {
        self.lines.iter()
    }

    pub fn clear(&mut self) {
        self.lines.clear();
    }
}

static CAPTURE: AtomicBool = AtomicBool::new(false);
static PAUSED: AtomicBool = AtomicBool::new(false);
/// The level setting (0 error, 1 warn, 2 info) and the target choice.
static LEVEL: AtomicU8 = AtomicU8::new(1);
static TARGET: AtomicU8 = AtomicU8::new(0);
/// Rows scrolled back from the newest line.
static SCROLL: AtomicUsize = AtomicUsize::new(0);
static RING: Mutex<Ring> = Mutex::new(Ring::new());
static SAVED: Mutex<Option<String>> = Mutex::new(None);
static START: OnceLock<Instant> = OnceLock::new();

fn ring() -> MutexGuard<'static, Ring> {
    RING.lock().unwrap_or_else(|e| e.into_inner())
}

/// Reads the console's settings from the registry into the layer's atomics.
/// Call after the settings are final (the app does, after the saved menu
/// switches are applied) and after each change.
pub fn sync() {
    let r = super::registry();
    CAPTURE.store(
        r.get_bool(Id::ConsoleCapture) || r.get_bool(Id::ConsoleShow),
        Ordering::Relaxed,
    );
    PAUSED.store(r.get_bool(Id::ConsolePause), Ordering::Relaxed);
    LEVEL.store(r.get(Id::ConsoleLevel) as u8, Ordering::Relaxed);
    TARGET.store(r.get(Id::ConsoleTarget) as u8, Ordering::Relaxed);
}

/// Scrolls the view by `rows` (positive: toward older lines).
pub fn scroll(rows: i32) {
    let now = SCROLL.load(Ordering::Relaxed) as i64 + i64::from(rows);
    SCROLL.store(now.max(0) as usize, Ordering::Relaxed);
}

/// What the last save said.
pub fn last_save() -> Option<String> {
    SAVED.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The tracing layer.
pub struct ConsoleLayer;

struct Text<'a>(&'a mut String);

impl Visit for Text<'_> {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            let _ = write!(self.0, "{value:?}");
        } else {
            if !self.0.is_empty() {
                self.0.push(' ');
            }
            let _ = write!(self.0, "{}={value:?}", field.name());
        }
    }
}

impl<S: Subscriber> Layer<S> for ConsoleLayer {
    fn on_event(&self, event: &Event<'_>, _: Context<'_, S>) {
        if !CAPTURE.load(Ordering::Relaxed) || PAUSED.load(Ordering::Relaxed) {
            return;
        }
        let meta = event.metadata();
        let Some(rank) = rank(meta.level()) else {
            return;
        };
        if !accepts(
            rank,
            meta.target(),
            LEVEL.load(Ordering::Relaxed),
            usize::from(TARGET.load(Ordering::Relaxed)),
        ) {
            return;
        }
        let mut text = String::new();
        event.record(&mut Text(&mut text));
        let secs = START.get_or_init(Instant::now).elapsed().as_secs_f32();
        let line = Line {
            rank,
            secs,
            target: meta.target().to_owned(),
            text,
        };
        ring().push(line);
        // Keep a scrolled-back view on the same lines.
        if SCROLL.load(Ordering::Relaxed) > 0 {
            SCROLL.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The console as a screen of `cols` by `rows` cells: a header row, then the
/// newest lines at the bottom, wrapped to the width, `scroll` rows back.
pub fn layout(lines: &[Line], cols: u16, rows: u16, scroll: usize, header: &str) -> Screen {
    let mut screen = Screen::new(cols.max(1), rows.max(1));
    screen.put(0, 0, header, color::WHITE, 0);
    let body = usize::from(rows.saturating_sub(1));
    // Every display row, oldest first.
    let mut flat: Vec<(String, u8)> = Vec::new();
    for line in lines {
        let c = match line.rank {
            0 => color::RED,
            1 => color::YELLOW,
            _ => color::GRAY,
        };
        for (i, part) in wrap(&line.render(), usize::from(cols))
            .into_iter()
            .enumerate()
        {
            flat.push((if i == 0 { part } else { format!("  {part}") }, c));
        }
    }
    let back = scroll.min(flat.len().saturating_sub(body));
    let end = flat.len() - back;
    let start = end.saturating_sub(body);
    let shown = &flat[start..end];
    // Newest at the bottom: the block sits against the last row.
    let first = 1 + body - shown.len();
    for (i, (text, c)) in shown.iter().enumerate() {
        screen.put(0, (first + i) as u16, text, *c, 0);
    }
    screen
}

/// The console for the present pass: `cols` by `rows` cells.
pub fn screen(cols: u16, rows: u16) -> Screen {
    let r = super::registry();
    let lines: Vec<Line> = ring().lines().cloned().collect();
    let level = ["error", "warn", "info"][r.get(Id::ConsoleLevel).clamp(0, 2) as usize];
    let target = TARGETS[(r.get(Id::ConsoleTarget).max(0) as usize).min(TARGETS.len() - 1)].0;
    let scroll = SCROLL.load(Ordering::Relaxed);
    let header = format!(
        "LOG CONSOLE {}/{} lines  level {level}  info from {target}{}{}  (F8 hides, PgUp/PgDn scroll)",
        lines.len(),
        CAPACITY,
        if PAUSED.load(Ordering::Relaxed) {
            "  PAUSED"
        } else {
            ""
        },
        if scroll > 0 {
            format!("  back {scroll}")
        } else {
            String::new()
        },
    );
    layout(&lines, cols, rows, scroll, &header)
}

/// `YYYYMMDD-HHMMSS` (UTC) for `secs` since the Unix epoch.
pub fn time_label(secs: u64) -> String {
    let (days, rem) = (secs / 86_400, secs % 86_400);
    // Days since 1970-01-01 to a civil date (Howard Hinnant's algorithm).
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}{m:02}{d:02}-{:02}{:02}{:02}",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

/// The folder for saved consoles: `~/Library/Logs` of the Mac user (under
/// Wine the Mac's root is drive Z), else the home folder or the current one.
fn logs_dir() -> PathBuf {
    let mut bases: Vec<PathBuf> = Vec::new();
    if let Some(home) = std::env::var_os("HOME") {
        bases.push(PathBuf::from(home));
    }
    if let Some(user) = std::env::var_os("USERNAME").or_else(|| std::env::var_os("USER")) {
        bases.push(Path::new("Z:\\Users").join(user));
    }
    if let Some(profile) = std::env::var_os("USERPROFILE") {
        bases.push(PathBuf::from(profile));
    }
    bases
        .into_iter()
        .map(|b| b.join("Library").join("Logs"))
        .find(|d| d.parent().is_some_and(Path::is_dir))
        .unwrap_or_default()
}

/// Writes `lines` to `<dir>/mangrove-console-<label>.txt`; returns the path.
pub fn save_to(dir: &Path, label: &str, lines: &[Line]) -> std::io::Result<PathBuf> {
    if !dir.as_os_str().is_empty() {
        std::fs::create_dir_all(dir)?;
    }
    let path = dir.join(format!("mangrove-console-{label}.txt"));
    let mut text = String::new();
    for line in lines {
        text.push_str(&line.render());
        text.push('\n');
    }
    std::fs::write(&path, text)?;
    Ok(path)
}

/// The "copy to file" action: the whole buffer, to `~/Library/Logs`.
pub fn save() {
    let lines: Vec<Line> = ring().lines().cloned().collect();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let message = match save_to(&logs_dir(), &time_label(now), &lines) {
        Ok(p) => format!("saved {} lines to {}", lines.len(), p.display()),
        Err(e) => format!("not saved: {e}"),
    };
    *SAVED.lock().unwrap_or_else(|e| e.into_inner()) = Some(message);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::sync::Mutex as StdMutex;
    use tracing_subscriber::layer::SubscriberExt;

    thread_local! {
        static ALLOCS: Cell<usize> = const { Cell::new(0) };
    }

    struct Counting;
    // SAFETY: forwards to the system allocator, counting per thread.
    unsafe impl std::alloc::GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
            ALLOCS.with(|a| a.set(a.get() + 1));
            // SAFETY: as the caller's.
            unsafe { std::alloc::System.alloc(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
            // SAFETY: as the caller's.
            unsafe { std::alloc::System.dealloc(p, l) }
        }
    }
    #[global_allocator]
    static A: Counting = Counting;

    /// The layer's state is process-wide: tests that use it take turns.
    static TURN: StdMutex<()> = StdMutex::new(());

    fn line(rank: u8, text: &str) -> Line {
        Line {
            rank,
            secs: 1.5,
            target: "mangrove_gpu::x".to_owned(),
            text: text.to_owned(),
        }
    }

    #[test]
    fn the_ring_keeps_the_last_lines_in_order() {
        let mut r = Ring::new();
        for i in 0..CAPACITY + 5 {
            let dropped = r.push(line(1, &i.to_string()));
            assert_eq!(dropped, i >= CAPACITY);
        }
        assert_eq!(r.len(), CAPACITY);
        assert_eq!(r.lines().next().unwrap().text, "5");
        assert_eq!(r.lines().last().unwrap().text, (CAPACITY + 4).to_string());
        r.clear();
        assert!(r.is_empty());
    }

    #[test]
    fn the_filter_keeps_warnings_and_the_selected_targets_info() {
        // Level warn (1), all targets.
        assert!(accepts(0, "x", 1, 0) && accepts(1, "x", 1, 0));
        assert!(!accepts(2, "x", 1, 0), "info needs the info level");
        // Level info: info only from the selected target; warnings from all.
        assert!(accepts(2, "anything", 2, 0));
        assert!(accepts(2, "mm", 2, 1));
        assert!(!accepts(2, "mangrove_gpu", 2, 1));
        assert!(accepts(1, "mangrove_gpu", 2, 1), "warnings pass any target");
        assert!(accepts(2, "mangrove_gpu::frame", 2, 2));
        assert!(!accepts(2, "mangrove_gpu_other", 2, 2));
        assert!(accepts(2, "mangrove_d3d12", 2, 3));
        assert!(accepts(2, "mangrove_hle::modules::mp", 2, 4));
        // Level error drops warnings.
        assert!(accepts(0, "x", 0, 0) && !accepts(1, "x", 0, 0));
    }

    #[test]
    fn the_target_choices_match_the_registry_names() {
        let def = &super::super::registry::DEFS[Id::ConsoleTarget as usize];
        let super::super::registry::Kind::Choice { names, .. } = def.kind else {
            panic!("a choice");
        };
        assert_eq!(names.len(), TARGETS.len());
        for (n, t) in names.iter().zip(TARGETS) {
            assert_eq!(*n, t.0);
        }
    }

    fn emit() {
        tracing::warn!(target: "mangrove_gpu", n = 3, "hello {}", 1);
    }

    #[test]
    fn a_layer_that_is_off_allocates_nothing_and_keeps_nothing() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        CAPTURE.store(false, Ordering::Relaxed);
        ring().clear();
        let subscriber = tracing_subscriber::registry().with(ConsoleLayer);
        tracing::subscriber::with_default(subscriber, || {
            emit(); // registers the callsite
            let before = ALLOCS.with(Cell::get);
            for _ in 0..100 {
                emit();
            }
            assert_eq!(ALLOCS.with(Cell::get), before, "no allocation while off");
        });
        assert!(ring().is_empty());
    }

    #[test]
    fn a_layer_that_is_on_keeps_what_passes_and_formats_fields() {
        let _turn = TURN.lock().unwrap_or_else(|e| e.into_inner());
        ring().clear();
        SCROLL.store(0, Ordering::Relaxed);
        PAUSED.store(false, Ordering::Relaxed);
        LEVEL.store(1, Ordering::Relaxed);
        TARGET.store(0, Ordering::Relaxed);
        CAPTURE.store(true, Ordering::Relaxed);
        let subscriber = tracing_subscriber::registry().with(ConsoleLayer);
        tracing::subscriber::with_default(subscriber, || {
            emit();
            tracing::info!(target: "mm", "dropped at the warn level");
            tracing::debug!("never kept");
            tracing::error!(target: "mm", "bad");
            PAUSED.store(true, Ordering::Relaxed);
            tracing::error!("while paused");
            PAUSED.store(false, Ordering::Relaxed);
            LEVEL.store(2, Ordering::Relaxed);
            TARGET.store(1, Ordering::Relaxed);
            tracing::info!(target: "mm", "info from mm");
            tracing::info!(target: "mangrove_gpu", "info from gpu");
        });
        CAPTURE.store(false, Ordering::Relaxed);
        LEVEL.store(1, Ordering::Relaxed);
        TARGET.store(0, Ordering::Relaxed);
        let kept: Vec<String> = ring().lines().map(|l| l.text.clone()).collect();
        assert_eq!(kept, ["hello 1 n=3", "bad", "info from mm"]);
        let l = ring().lines().next().unwrap().clone();
        assert!(
            l.render().contains("WARN  gpu: hello 1 n=3"),
            "{}",
            l.render()
        );
        ring().clear();
    }

    #[test]
    fn the_layout_puts_the_newest_at_the_bottom_and_wraps() {
        let lines: Vec<Line> = (0..6).map(|i| line(i % 3, &format!("msg{i}"))).collect();
        let s = layout(&lines, 40, 5, 0, "HEAD");
        let t = s.text();
        assert_eq!(t[0], "HEAD");
        assert!(t[4].ends_with("msg5"), "{t:?}");
        assert!(t[1].ends_with("msg2"), "{t:?}");
        // Colors by level: msg5 is rank 2 (info), msg4 rank 1 (warn).
        let fg = |row: usize| s.cells[row * 40] >> 8 & 15;
        assert_eq!(fg(4), u32::from(color::GRAY));
        assert_eq!(fg(3), u32::from(color::YELLOW));
        // Scrolled back by two rows: the window ends at msg3.
        let s = layout(&lines, 40, 5, 2, "HEAD");
        assert!(s.text()[4].ends_with("msg3"));
        // Scrolling past the start stops at the oldest.
        let s = layout(&lines, 40, 5, 99, "HEAD");
        assert!(s.text()[1].ends_with("msg0") && s.text()[4].ends_with("msg3"));
        // Fewer lines than rows: they sit against the bottom.
        let s = layout(&lines[..2], 40, 5, 0, "HEAD");
        assert!(
            s.text()[1].is_empty()
                && s.text()[3].ends_with("msg0")
                && s.text()[4].ends_with("msg1")
        );
        // A long line wraps onto indented continuation rows.
        let long = [line(0, &"word ".repeat(20))];
        let s = layout(&long, 30, 6, 0, "H");
        let t = s.text();
        assert!(
            t.iter().filter(|r| r.starts_with("  ")).count() >= 2,
            "{t:?}"
        );
        assert!(t.iter().all(|r| r.chars().count() <= 30));
    }

    #[test]
    fn the_time_label_is_utc_and_sortable() {
        assert_eq!(time_label(0), "19700101-000000");
        assert_eq!(time_label(1_000_000_000), "20010909-014640");
        assert_eq!(time_label(951_782_400 + 86_399), "20000229-235959");
    }

    #[test]
    fn saving_writes_every_line() {
        let dir = tempfile::tempdir().unwrap();
        let lines = [line(0, "first"), line(2, "second")];
        let path = save_to(&dir.path().join("Library/Logs"), "20261207-120000", &lines).unwrap();
        assert!(path.ends_with("mangrove-console-20261207-120000.txt"));
        let text = std::fs::read_to_string(path).unwrap();
        assert_eq!(text.lines().count(), 2);
        assert!(text.lines().next().unwrap().contains("ERROR gpu::x: first"));
    }
}
