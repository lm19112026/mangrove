//! Keyboard and mouse play (`TARPON_KBM`) in the input hub: turns the held
//! keys into one virtual pad each poll and merges it into the first connected
//! pad, or makes it the stand-in pad's reading. All logic is in
//! `tarpon_core::kbm`; this file is the glue and the settings file.
//!
//! Off (`TARPON_KBM` unset or 0) the hub never builds this: not one code path
//! differs from before.

use std::path::PathBuf;
use std::time::{Duration, SystemTime};

use tarpon_core::kbm::bindings::Settings;
use tarpon_core::kbm::engine::{Engine, Frame};
use tarpon_core::kbm::keys::Key;
use tarpon_core::kbm::pad::{PadOut, button};
use tarpon_core::kbm::{self, Mode};

use super::{KbmHost, KeyState, PadState};

// The core's button bits are ours.
const _: () = {
    assert!(button::MENU == super::MENU && button::VIEW == super::VIEW);
    assert!(button::A == super::A && button::B == super::B);
    assert!(button::X == super::X && button::Y == super::Y);
    assert!(button::UP == super::UP && button::DOWN == super::DOWN);
    assert!(button::LEFT == super::LEFT && button::RIGHT == super::RIGHT);
    assert!(button::LEFT_SHOULDER == super::LEFT_SHOULDER);
    assert!(button::RIGHT_SHOULDER == super::RIGHT_SHOULDER);
    assert!(button::LEFT_STICK == super::LEFT_STICK);
    assert!(button::RIGHT_STICK == super::RIGHT_STICK);
};

/// How often the settings file is looked at.
const RELOAD_EVERY: Duration = Duration::from_secs(1);
/// The report period.
const REPORT_US: u64 = 5_000_000;
/// Lines a reload may log.
const MAX_NOTES: usize = 20;

pub(super) fn to_pad(p: PadOut) -> PadState {
    PadState {
        buttons: p.buttons,
        left_trigger: p.left_trigger,
        right_trigger: p.right_trigger,
        left_x: p.left_x,
        left_y: p.left_y,
        right_x: p.right_x,
        right_y: p.right_y,
    }
}

pub(super) fn from_pad(p: PadState) -> PadOut {
    PadOut {
        buttons: p.buttons,
        left_trigger: p.left_trigger,
        right_trigger: p.right_trigger,
        left_x: p.left_x,
        left_y: p.left_y,
        right_x: p.right_x,
        right_y: p.right_y,
    }
}

/// The physical keys of a poll's key states.
pub(super) fn physical(keys: &[KeyState]) -> Vec<Key> {
    let mut out: Vec<Key> = keys
        .iter()
        .filter_map(|k| Key::from_host(k.scan_code, k.virtual_key))
        .collect();
    out.sort();
    out.dedup();
    out
}

/// The controls file's watcher: looked at once a second, from the poll
/// thread, with no lock held (a title thread waits for the state lock to read
/// the pad, and a file read can stall).
pub(super) struct KbmFile {
    path: Option<PathBuf>,
    stamp: Option<(SystemTime, u64)>,
    next_check: Option<std::time::Instant>,
}

impl KbmFile {
    pub(super) fn new(path: Option<PathBuf>) -> KbmFile {
        KbmFile {
            path,
            stamp: None,
            next_check: None,
        }
    }

    fn write_template_once(&self) {
        let Some(path) = &self.path else { return };
        if path.exists() {
            return;
        }
        if let Err(e) = std::fs::write(path, Settings::template()) {
            tracing::info!(file = ?path, "controls file not written: {e}");
        }
    }

    /// The settings, when the file changed since the last look and a second
    /// has passed; a broken file logs and gives the defaults.
    pub(super) fn check(&mut self) -> Option<Settings> {
        let due = self
            .next_check
            .is_none_or(|t| std::time::Instant::now() >= t);
        if !due {
            return None;
        }
        self.next_check = Some(std::time::Instant::now() + RELOAD_EVERY);
        self.load()
    }

    fn load(&mut self) -> Option<Settings> {
        let path = self.path.as_ref()?;
        let stamp = std::fs::metadata(path)
            .ok()
            .and_then(|m| Some((m.modified().ok()?, m.len())));
        if stamp == self.stamp {
            return None;
        }
        self.stamp = stamp;
        let text = match std::fs::read(path) {
            Ok(b) if b.len() <= kbm::bindings::MAX_FILE => String::from_utf8_lossy(&b).into_owned(),
            Ok(_) => {
                tracing::warn!(file = ?path, "controls file is too big; defaults used");
                String::new()
            }
            Err(_) => String::new(),
        };
        let (settings, notes) = Settings::parse(&text);
        for note in notes.iter().take(MAX_NOTES) {
            tracing::warn!(file = ?path, "controls: {note}");
        }
        Some(settings)
    }
}

/// The 5-second line, built under the state lock and logged after it.
pub(super) struct Report {
    received: u64,
    applied: u64,
    dropped: u64,
    unaccounted: u64,
    presses: u64,
    captured: bool,
    layout: &'static str,
    forced: bool,
}

impl Report {
    pub(super) fn log(&self) {
        tracing::info!(
            received = self.received,
            applied = self.applied,
            dropped = self.dropped,
            unaccounted = self.unaccounted,
            presses = self.presses,
            captured = self.captured,
            layout = self.layout,
            forced = self.forced,
            "keyboard and mouse"
        );
    }
}

pub(super) struct Kbm {
    engine: Engine,
    /// When the 5-second report is due (µs).
    next_report: u64,
    report: Option<Report>,
    /// Button presses the virtual pad made, and its last buttons.
    presses: u64,
    last_buttons: u32,
}

impl Kbm {
    /// The engine for this process and the file watcher, or `None` with the
    /// switch off.
    pub(super) fn from_env() -> Option<(Kbm, KbmFile)> {
        let mode = kbm::mode();
        if mode == Mode::Off {
            return None;
        }
        let path = tarpon_core::settings::config_path()
            .parent()
            .map(|d| d.join("controls.ini"));
        let mut file = KbmFile::new(path);
        file.write_template_once();
        let mut me = Kbm::new(mode);
        if let Some(settings) = file.check() {
            me.set_settings(&settings);
        }
        tracing::info!(
            ?mode,
            file = ?file.path,
            "keyboard and mouse play is on (TARPON_KBM); F6 cycles the layout, F10 opens the menu"
        );
        Some((me, file))
    }

    pub(super) fn new(mode: Mode) -> Kbm {
        Kbm {
            engine: Engine::new(mode, &Settings::default()),
            next_report: 0,
            report: None,
            presses: 0,
            last_buttons: 0,
        }
    }

    pub(super) fn set_settings(&mut self, settings: &Settings) {
        self.engine.set_settings(settings);
    }

    /// The engine is live (focused, no menu).
    pub(super) fn active(&self) -> bool {
        self.engine.active()
    }

    /// The report that fell due in the last poll, once.
    pub(super) fn take_report(&mut self) -> Option<Report> {
        self.report.take()
    }

    /// One poll: the virtual pad, and whether the cursor is to be grabbed
    /// (`Some(true)`) or freed (`Some(false)`) now.
    pub(super) fn poll(
        &mut self,
        now_us: u64,
        keys: &[KeyState],
        host: KbmHost,
        overlay_open: bool,
    ) -> (PadState, Option<bool>) {
        let keys = physical(keys);
        let out = self.engine.poll(&Frame {
            now_us,
            keys: &keys,
            focused: host.focused,
            overlay_open,
            buttons: host.buttons,
            wheel: host.wheel,
            dx: host.dx,
            dy: host.dy,
            cursor_inside: host.cursor_inside,
        });
        if now_us >= self.next_report {
            self.next_report = now_us + REPORT_US;
            self.report = Some(self.build_report());
        }
        self.presses += u64::from((out.pad.buttons & !self.last_buttons).count_ones());
        self.last_buttons = out.pad.buttons;
        (to_pad(out.pad), out.capture)
    }

    /// The line every 5 s while on: counts received and applied (their
    /// difference outside dropped bursts is zero), button presses,
    /// the state and the override.
    fn build_report(&self) -> Report {
        let m = tarpon_core::kbm::mouse::mouse();
        let (rx, applied, dropped) = m.totals();
        let sum = |v: (i64, i64)| v.0.unsigned_abs() + v.1.unsigned_abs();
        let lost = m.unaccounted();
        Report {
            received: sum(rx),
            applied: sum(applied),
            dropped: sum(dropped),
            unaccounted: lost.0.unsigned_abs() + lost.1.unsigned_abs(),
            presses: self.presses,
            captured: self.engine.captured(),
            layout: self.engine.ctx().section(),
            forced: self.engine.forced(),
        }
    }

    pub(super) fn grab_failed(&mut self) {
        self.engine.grab_failed();
    }

    pub(super) fn handed(&mut self) {
        self.engine.handed();
    }
}
