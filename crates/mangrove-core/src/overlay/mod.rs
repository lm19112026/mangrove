//! The in-game overlay: a HUD with frame statistics and a settings menu,
//! drawn by the present pass at the output's resolution.
//!
//! * [`font`]: the embedded bitmap font.
//! * [`screen`]: what is drawn (a grid of cells and a bar graph), and the
//!   same drawing on the CPU.
//! * [`stats`]: the frame statistics.
//! * [`console`]: the log console: a tracing layer and its ring of lines.
//! * [`hud`]: the HUD's lines.
//! * [`registry`]: the settings the menu changes, as atomics read from the
//!   environment.
//! * [`menu`]: the menu's state machine and the input that drives it.
//!
//! This file holds the one process-wide overlay and the functions the rest of
//! Mangrove calls. Nothing runs, and nothing is drawn, while [`visible`] is
//! false.
//!
//! Other modules put a line of text in the HUD with [`set_line`].

pub mod console;
pub mod font;
pub mod hud;
pub mod menu;
pub mod registry;
pub mod screen;
pub mod stats;

use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

pub use menu::Held;
pub use registry::{Applied, Id, Registry};

use hud::{Detail, FrameGen};
use menu::{Effect, Event, Menu, Nav};
use screen::Screen;
use stats::{Counters, FrameStats, Rates};

/// Seconds the averages and the 1 % low look back.
pub const WINDOW_SECS: f64 = 10.0;

/// What the HUD asks of the host each rendered frame.
#[derive(Debug, Clone, Copy)]
pub struct FrameFacts {
    /// In-between pictures frame generation has presented so far.
    pub generated: u64,
    /// Microseconds the host spent preparing submissions so far.
    pub prepare_us: u64,
    /// Microseconds submissions took from their preparing's end to their
    /// fence so far.
    pub gpu_us: u64,
    /// `MVFG`, `MetalFX` or `off`: what generates the extra pictures now.
    pub fg_mode: &'static str,
    /// Pictures it generates to each rendered frame.
    pub fg_per_frame: u32,
}

struct Inner {
    menu: Menu,
    nav: Nav,
    stats: FrameStats,
    /// The counters at the start of the current rate window.
    window: Option<Counters>,
    last_frame: Option<f64>,
    rates: Option<Rates>,
    rendered: u64,
    upscaler: Option<String>,
    lines: Vec<(String, String)>,
    switches: Option<Vec<String>>,
    frame_gen: FrameGen,
    /// The last screen built.
    screen: Option<Screen>,
    /// Whether the HUD was drawn on the last frame (its statistics stop
    /// when it is off, and start clean when it is on again).
    was_visible: bool,
}

pub struct Overlay {
    registry: Registry,
    menu_open: AtomicBool,
    /// Packed width and height of the title's render size and of the shown size.
    render: AtomicU64,
    output: AtomicU64,
    start: Instant,
    inner: Mutex<Inner>,
}

static OVERLAY: OnceLock<Overlay> = OnceLock::new();

fn overlay() -> &'static Overlay {
    OVERLAY.get_or_init(|| Overlay {
        registry: Registry::from_env(),
        menu_open: AtomicBool::new(false),
        render: AtomicU64::new(0),
        output: AtomicU64::new(0),
        start: Instant::now(),
        inner: Mutex::new(Inner {
            menu: Menu::default(),
            nav: Nav::default(),
            stats: FrameStats::new(WINDOW_SECS),
            window: None,
            last_frame: None,
            rates: None,
            rendered: 0,
            upscaler: None,
            lines: Vec::new(),
            switches: None,
            frame_gen: FrameGen {
                mode: "off",
                per_frame: 0,
            },
            screen: None,
            was_visible: false,
        }),
    })
}

fn lock(o: &Overlay) -> MutexGuard<'_, Inner> {
    o.inner.lock().unwrap_or_else(|e| e.into_inner())
}

/// The settings registry.
pub fn registry() -> &'static Registry {
    &overlay().registry
}

/// The native HUD (`MANGROVE_HUD=native`) is a macOS panel over the window,
/// not part of the frame: the host tells here whether it is up. Until it is
/// known the in-frame HUD stays away (no flash of the old one at the start).
pub const NATIVE_PENDING: u8 = 0;
/// The native panel is up: the in-frame HUD draws nothing.
pub const NATIVE_UP: u8 = 1;
/// The native panel cannot be (an older Mac side, no window, the call
/// failed): `native` falls back to the full in-frame HUD.
pub const NATIVE_UNAVAILABLE: u8 = 2;

static NATIVE_STATE: AtomicU8 = AtomicU8::new(NATIVE_PENDING);

/// Tells the overlay what became of the native panel
/// ([`NATIVE_PENDING`], [`NATIVE_UP`], [`NATIVE_UNAVAILABLE`]).
pub fn set_native_state(state: u8) {
    NATIVE_STATE.store(state, Ordering::Relaxed);
}

/// What the host last said of the native panel.
pub fn native_state() -> u8 {
    NATIVE_STATE.load(Ordering::Relaxed)
}

/// Whether the native HUD is the one asked for: the host then feeds it.
pub fn native_wanted() -> bool {
    overlay().registry.get(Id::Hud) == 3
}

/// Whether the in-frame HUD is the one that shows: `compact`, `full`, or
/// `native` where the native panel cannot be.
fn in_frame_hud() -> bool {
    match overlay().registry.get(Id::Hud) {
        1 | 2 => true,
        3 => native_state() == NATIVE_UNAVAILABLE,
        _ => false,
    }
}

/// Whether the in-frame HUD is on or the menu open: whether the present pass
/// draws anything. A few atomic loads; everything else in this module waits
/// on it. (The native HUD draws nothing in the frame.)
pub fn visible() -> bool {
    let o = overlay();
    o.menu_open.load(Ordering::Relaxed) || in_frame_hud() || o.registry.get(Id::ConsoleShow) != 0
}

/// Whether the menu is open.
pub fn menu_open() -> bool {
    overlay().menu_open.load(Ordering::Relaxed)
}

fn detail(o: &Overlay) -> Option<Detail> {
    match o.registry.get(Id::Hud) {
        1 => Some(Detail::Compact),
        2 => Some(Detail::Full),
        3 if native_state() == NATIVE_UNAVAILABLE => Some(Detail::Full),
        _ => None,
    }
}

fn pack((w, h): (u32, u32)) -> u64 {
    u64::from(w) << 32 | u64::from(h)
}

fn unpack(v: u64) -> Option<(u32, u32)> {
    (v != 0).then_some(((v >> 32) as u32, v as u32))
}

/// The size the title renders at and the size it is upscaled to, when an
/// upscaler dispatch knows them. Cheap: two stores.
pub fn note_resolution(render: (u32, u32), output: (u32, u32)) {
    let o = overlay();
    o.render.store(pack(render), Ordering::Relaxed);
    o.output.store(pack(output), Ordering::Relaxed);
}

/// Names the upscaler in use (`MetalFX temporal`, `FidelityFX`, ...).
pub fn set_upscaler(name: &str) {
    let o = overlay();
    lock(o).upscaler = Some(name.to_owned());
}

/// Puts a line of text in the HUD (below its own lines, in both detail
/// levels) until it is replaced or removed.
///
/// `source` names the module and replaces its earlier line; empty `text`
/// removes the line. Long lines wrap. At most eight sources show. Safe to
/// call from any thread, at any rate; nothing is drawn while the HUD is off.
///
/// ```
/// mangrove_core::overlay::set_line("mp", "3 players, 41 ms");
/// mangrove_core::overlay::set_line("mp", "");
/// ```
pub fn set_line(source: &str, text: &str) {
    let o = overlay();
    let mut s = lock(o);
    s.lines.retain(|(k, _)| k != source);
    let text = text.trim();
    if !text.is_empty() {
        s.lines.push((source.to_owned(), text.to_owned()));
        s.lines.sort();
        // A source that never clears must not grow the screen without end.
        s.lines.truncate(8);
    }
    if visible() {
        rebuild(o, &mut s);
    }
}

/// The Mangrove switches that are set in the environment, as `NAME=value`,
/// without the prefix and without the ones that are paths.
fn env_switches() -> Vec<String> {
    const SKIP: [&str; 7] = [
        "GAME_DIR",
        "CACHE_DIR",
        "DATA_DIR",
        "FIDELITYFX_DIR",
        "TEST_TITLES",
        "CONFIG",
        "LOG",
    ];
    let mut v: Vec<String> = std::env::vars()
        .filter_map(|(k, val)| {
            let name = k.strip_prefix("MANGROVE_")?;
            if SKIP.contains(&name) || val.is_empty() {
                return None;
            }
            let val: String = val.chars().take(24).collect();
            Some(format!("{name}={val}"))
        })
        .collect();
    v.sort();
    v
}

/// A rendered frame was presented: counts it, and rebuilds the HUD. Call
/// once per frame the title rendered, and only while [`visible`].
pub fn note_frame(facts: &FrameFacts) {
    let o = overlay();
    let now = o.start.elapsed().as_secs_f64();
    let mut s = lock(o);
    if !s.was_visible {
        s.stats.clear();
        s.window = None;
        s.last_frame = None;
        s.rates = None;
        s.was_visible = true;
    }
    s.rendered += 1;
    if let Some(last) = s.last_frame {
        let ms = ((now - last) * 1000.0) as f32;
        s.stats.push(now * 1000.0, ms);
    }
    s.last_frame = Some(now);
    s.frame_gen = FrameGen {
        mode: facts.fg_mode,
        per_frame: facts.fg_per_frame,
    };
    let counters = Counters {
        seconds: now,
        rendered: s.rendered,
        generated: facts.generated,
        prepare_us: facts.prepare_us,
        gpu_us: facts.gpu_us,
    };
    match s.window {
        None => s.window = Some(counters),
        Some(start) if now - start.seconds >= 0.5 => {
            if let Some(r) = Rates::between(&start, &counters) {
                s.rates = Some(r);
            }
            s.window = Some(counters);
        }
        Some(_) => {}
    }
    rebuild(o, &mut s);
}

fn rebuild(o: &Overlay, s: &mut Inner) {
    if o.menu_open.load(Ordering::Relaxed) {
        s.screen = Some(s.menu.screen(&o.registry));
        return;
    }
    let Some(detail) = detail(o) else {
        s.screen = None;
        s.was_visible = false;
        return;
    };
    if s.switches.is_none() {
        s.switches = Some(env_switches());
    }
    let graph: Vec<f32> = s.stats.graph().collect();
    let screen = hud::build(&hud::Input {
        detail,
        rates: s.rates,
        summary: s.stats.summary(),
        window_secs: WINDOW_SECS,
        graph: &graph,
        frame_gen: s.frame_gen.clone(),
        render: unpack(o.render.load(Ordering::Relaxed)),
        output: unpack(o.output.load(Ordering::Relaxed)),
        upscaler: s.upscaler.as_deref(),
        switches: s.switches.as_deref().unwrap_or(&[]),
        lines: &s.lines,
    });
    s.screen = Some(screen);
}

/// What the present pass draws.
pub struct Drawing {
    /// The shader's words (see [`Screen::words`]).
    pub words: Vec<u32>,
    /// Pixels the panel covers, padding included.
    pub panel: (u32, u32),
}

/// The current drawing for an output of `width` by `height`, `None` when
/// nothing is to be drawn. The panel sits at a margin from the top left.
pub fn drawing(width: u32, height: u32) -> Option<Drawing> {
    let o = overlay();
    if !visible() {
        return None;
    }
    let mut s = lock(o);
    if s.screen.is_none() {
        rebuild(o, &mut s);
    }
    let console_on = o.registry.get(Id::ConsoleShow) != 0;
    let base = s.screen.as_ref();
    let mut scale = screen::scale_for(height, o.registry.get(Id::HudScale));
    // Never wider than the output: shrink the scale until it fits.
    while scale > 1 && base.map_or(0, |b| b.panel_size(scale).0) + 8 * scale > width {
        scale -= 1;
    }
    let margin = 8 * scale;
    let combined;
    let screen = if console_on {
        // The console takes up to half the output, below what is above it.
        let cell = (font::CELL_W * scale, font::CELL_H * scale);
        let cols = ((width / 2).saturating_sub(2 * margin) / cell.0).clamp(24, 110) as u16;
        let fits = (height.saturating_sub(2 * margin) / cell.1).saturating_sub(2);
        let above = base.map_or(0, |b| u32::from(b.rows));
        let rows = ((height / 2 / cell.1).min(fits.saturating_sub(above))).max(3) as u16;
        let console = console::screen(cols, rows);
        combined = match base {
            Some(b) => b.stack_below(&console),
            None => console,
        };
        &combined
    } else {
        base?
    };
    Some(Drawing {
        words: screen.words((margin, margin), scale),
        panel: screen.panel_size(scale),
    })
}

/// A copy of the current screen (for tests and logs).
pub fn current_screen() -> Option<Screen> {
    lock(overlay()).screen.clone()
}

/// The input of one poll of the pads and keyboard. Returns whether the game
/// must see no input (the menu is open, or its closing press is still held).
pub fn input(held: &Held) -> bool {
    let o = overlay();
    let now_ms = o.start.elapsed().as_millis() as u64;
    let mut s = lock(o);
    let open = s.menu.open;
    s.nav.refresh_shield(held);
    let (events, mut hide) = s.nav.update(now_ms, held, open);
    let mut changed = !events.is_empty();
    for event in events {
        match event {
            Event::ToggleMenu => {
                if s.menu.open {
                    s.menu.open = false;
                    s.nav.set_shield(held);
                    finish_menu(o);
                } else {
                    s.menu.open();
                    o.menu_open.store(true, Ordering::Relaxed);
                }
                hide = true;
            }
            Event::CycleHud => {
                o.registry.step(Id::Hud, 1);
            }
            Event::ToggleConsole => {
                o.registry.step(Id::ConsoleShow, 1);
            }
            Event::Scroll(rows) => console::scroll(rows),
            Event::Press(key) => match s.menu.press(&o.registry, key) {
                Effect::Closed => {
                    s.nav.set_shield(held);
                    finish_menu(o);
                    hide = true;
                }
                Effect::Scroll(rows) => console::scroll(rows),
                Effect::SaveConsole => console::save(),
                Effect::Changed(..) | Effect::Nothing => {}
            },
        }
    }
    changed |= s.menu.open;
    if changed {
        console::sync();
        rebuild(o, &mut s);
    }
    hide
}

/// The menu closed: stop drawing it and keep what it changed.
fn finish_menu(o: &Overlay) {
    o.menu_open.store(false, Ordering::Relaxed);
    let changes = o.registry.changes();
    // The tests of this crate must not write a config file.
    if !changes.is_empty() && !cfg!(test) {
        crate::settings::save(&changes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The process-wide overlay is shared by the tests of this module, so one
    // test walks through it.
    #[test]
    fn lines_the_drawing_and_the_menu_work_through_the_global_overlay() {
        set_line("mp", "3 players");
        set_line("a-module", "hello");
        assert_eq!(lock(overlay()).lines.len(), 2);
        set_line("mp", "4 players");
        assert!(
            lock(overlay())
                .lines
                .contains(&("mp".to_owned(), "4 players".to_owned()))
        );
        set_line("mp", "  ");
        set_line("a-module", "");
        assert!(lock(overlay()).lines.is_empty());
        for i in 0..20 {
            set_line(&format!("s{i}"), "x");
        }
        assert_eq!(lock(overlay()).lines.len(), 8);
        for i in 0..20 {
            set_line(&format!("s{i}"), "");
        }

        // With the HUD off and the menu shut, nothing is drawn.
        overlay().registry.set(Id::Hud, 0);
        assert!(!visible());
        assert!(drawing(3840, 2160).is_none());

        // Frames while the HUD is on make a drawing at 4K scale 3.
        overlay().registry.set(Id::Hud, 2);
        assert!(visible());
        for _ in 0..3 {
            note_frame(&FrameFacts {
                generated: 0,
                prepare_us: 0,
                gpu_us: 0,
                fg_mode: "off",
                fg_per_frame: 0,
            });
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let d = drawing(3840, 2160).expect("a drawing");
        assert_eq!(d.words[2], 3);
        assert_eq!(d.words[0], 24);
        assert_eq!(d.panel, current_screen().unwrap().panel_size(3));
        // A narrow output shrinks the scale.
        let narrow = drawing(400, 2160).unwrap();
        assert!(narrow.words[2] < 3 && narrow.words[2] >= 1);

        // The chord opens the menu and hides the pad; B closes it.
        let chord = Held {
            chord: true,
            any: true,
            ..Held::default()
        };
        assert!(input(&chord));
        assert!(menu_open());
        assert!(current_screen().unwrap().text()[0].starts_with("MANGROVE MENU"));
        assert!(
            input(&Held {
                any: true,
                ..Held::default()
            }),
            "open: hidden"
        );
        let back = Held {
            b: true,
            any: true,
            ..Held::default()
        };
        assert!(input(&back));
        assert!(!menu_open());
        // B is still down: still hidden; released: shown.
        assert!(input(&back));
        assert!(!input(&Held::default()));

        // The native HUD: nothing in the frame while it is pending or up, the
        // full in-frame HUD where it cannot be.
        overlay().registry.set(Id::Hud, 3);
        assert!(native_wanted());
        set_native_state(NATIVE_PENDING);
        assert!(!visible());
        set_native_state(NATIVE_UP);
        assert!(!visible());
        assert!(detail(overlay()).is_none());
        set_native_state(NATIVE_UNAVAILABLE);
        assert!(visible());
        assert_eq!(detail(overlay()), Some(Detail::Full));
        set_native_state(NATIVE_PENDING);
        overlay().registry.set(Id::Hud, 0);
    }
}
