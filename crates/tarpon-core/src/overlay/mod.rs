//! The in-game overlay's remains in the frame: the settings menu (F10) and
//! the log console (F8), drawn by the present pass at the output's
//! resolution while one of them is open, and the settings registry.
//!
//! The HUD is not part of this any more: it is the native macOS panel
//! (`TARPON_HUD=native`, fed by `tarpon-d3d12`'s `hud` and shown by
//! `tarponmsc`), and nothing of it is drawn into the game's frame.
//!
//! * [`font`]: the embedded bitmap font.
//! * [`screen`]: what is drawn (a grid of cells), and the same drawing on the
//!   CPU.
//! * [`console`]: the log console: a tracing layer and its ring of lines.
//! * [`registry`]: the settings the menu changes, as atomics read from the
//!   environment.
//! * [`menu`]: the menu's state machine and the input that drives it.
//!
//! This file holds the one process-wide overlay and the functions the rest of
//! Tarpon calls. Nothing runs, and nothing is drawn, while [`visible`] is
//! false (the menu shut and the console hidden), so the present path is the
//! one it always was then.

pub mod console;
pub mod font;
pub mod menu;
pub mod registry;
pub mod screen;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::Instant;

pub use menu::Held;
pub use registry::{Applied, Id, Registry};

use menu::{Effect, Event, Menu, Nav};
use screen::Screen;

struct Inner {
    menu: Menu,
    nav: Nav,
    upscaler: Option<String>,
    lines: Vec<(String, String)>,
    /// The last screen built (the menu's, while it is open).
    screen: Option<Screen>,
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
            upscaler: None,
            lines: Vec::new(),
            screen: None,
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

/// Whether the native HUD is the one asked for (`TARPON_HUD=native`, the
/// default; the menu's `off` turns it off): the host then feeds it.
pub fn native_wanted() -> bool {
    overlay().registry.get(Id::Hud) == 1
}

/// What `TARPON_HUD` said when it named the removed in-frame HUD
/// (`compact`, `full`, `1`, `on`, ...), which now means `native`.
pub fn legacy_hud() -> Option<&'static str> {
    overlay().registry.legacy_hud()
}

/// The native panel's corner (0 top left, 1 top right, 2 bottom left, 3
/// bottom right) and whether it shows the minimal view, as the registry
/// (the environment and the menu) has them.
pub fn native_options() -> (u32, bool) {
    let r = &overlay().registry;
    (r.get(Id::HudCorner) as u32, r.get(Id::HudDetail) != 0)
}

/// Whether the menu is open or the log console shown: whether the present
/// pass draws anything. A few atomic loads. The HUD does not count: it is
/// the native panel and draws nothing in the frame.
pub fn visible() -> bool {
    let o = overlay();
    o.menu_open.load(Ordering::Relaxed) || o.registry.get(Id::ConsoleShow) != 0
}

/// Whether the menu is open.
pub fn menu_open() -> bool {
    overlay().menu_open.load(Ordering::Relaxed)
}

fn pack((w, h): (u32, u32)) -> u64 {
    u64::from(w) << 32 | u64::from(h)
}

/// The size the title renders at and the size it is upscaled to, when an
/// upscaler dispatch knows them. Cheap: two stores.
pub fn note_resolution(render: (u32, u32), output: (u32, u32)) {
    let o = overlay();
    o.render.store(pack(render), Ordering::Relaxed);
    o.output.store(pack(output), Ordering::Relaxed);
}

/// The size the title renders at and the size it is upscaled to, as the
/// last upscaler dispatch noted them (`None` before one ran).
#[allow(clippy::type_complexity)]
pub fn resolution() -> (Option<(u32, u32)>, Option<(u32, u32)>) {
    let o = overlay();
    let unpack = |v: u64| (v != 0).then_some(((v >> 32) as u32, v as u32));
    (
        unpack(o.render.load(Ordering::Relaxed)),
        unpack(o.output.load(Ordering::Relaxed)),
    )
}

/// The upscaler named by [`set_upscaler`], if one was.
pub fn upscaler() -> Option<String> {
    lock(overlay()).upscaler.clone()
}

/// Names the upscaler in use (`MetalFX temporal`, `FidelityFX`, ...).
pub fn set_upscaler(name: &str) {
    let o = overlay();
    lock(o).upscaler = Some(name.to_owned());
}

/// Keeps a line of text from a module until it is replaced or removed.
///
/// The in-frame HUD showed these lines; the native HUD has no place for them
/// yet, so they are kept (and shown nowhere) for a later step.
///
/// `source` names the module and replaces its earlier line; empty `text`
/// removes the line. At most eight sources are kept. Safe to call from any
/// thread, at any rate.
///
/// ```
/// tarpon_core::overlay::set_line("mp", "3 players, 41 ms");
/// tarpon_core::overlay::set_line("mp", "");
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
}

fn rebuild(o: &Overlay, s: &mut Inner) {
    s.screen = o
        .menu_open
        .load(Ordering::Relaxed)
        .then(|| s.menu.screen(&o.registry));
}

/// What the present pass draws.
pub struct Drawing {
    /// The shader's words (see [`Screen::words`]).
    pub words: Vec<u32>,
    /// Pixels the panel covers, padding included.
    pub panel: (u32, u32),
}

/// The current drawing for an output of `width` by `height`, `None` when
/// nothing is to be drawn (the menu shut and the console hidden). The panel sits at a margin from the top left.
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
    let mut scale = screen::scale_for(height);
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
                // F9: full, minimal, off, full ...
                let on = o.registry.get(Id::Hud) != 0;
                let full = o.registry.get(Id::HudDetail) == 0;
                let (on, full) = crate::hud_facts::cycle_view(on, full);
                o.registry.set(Id::Hud, i64::from(on));
                if on {
                    o.registry.set(Id::HudDetail, i64::from(!full));
                }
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

        // The native HUD draws nothing in the frame, on or off: with the menu
        // shut and the console hidden, nothing is visible or drawn, and so
        // the present pass has no reason to run.
        for hud in [0, 1] {
            overlay().registry.set(Id::Hud, hud);
            assert_eq!(native_wanted(), hud == 1);
            assert!(!visible(), "HUD {hud}");
            assert!(drawing(3840, 2160).is_none(), "HUD {hud}");
        }
        overlay().registry.set(Id::HudCorner, 3);
        overlay().registry.set(Id::HudDetail, 1);
        assert_eq!(native_options(), (3, true));
        overlay().registry.set(Id::HudCorner, 0);
        overlay().registry.set(Id::HudDetail, 0);

        // The chord opens the menu and hides the pad; B closes it.
        let chord = Held {
            chord: true,
            any: true,
            ..Held::default()
        };
        assert!(input(&chord));
        assert!(menu_open());
        assert!(current_screen().unwrap().text()[0].starts_with("TARPON MENU"));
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

        // The menu draws at 4K scale 3 and, with it open, the panel is
        // visible; shut again, nothing is.
        assert!(input(&chord));
        assert!(visible());
        let d = drawing(3840, 2160).expect("the menu's drawing");
        assert_eq!(d.words[2], 3);
        assert_eq!(d.words[0], 24);
        assert_eq!(d.panel, current_screen().unwrap().panel_size(3));
        // A narrow output shrinks the scale.
        let narrow = drawing(400, 2160).unwrap();
        assert!(narrow.words[2] < 3 && narrow.words[2] >= 1);
        assert!(input(&back));
        assert!(!visible());
        assert!(drawing(3840, 2160).is_none());
        assert!(!input(&Held::default()));

        // The console is the other thing that is drawn, and only while shown.
        overlay().registry.set(Id::ConsoleShow, 1);
        assert!(visible());
        assert!(drawing(3840, 2160).is_some());
        overlay().registry.set(Id::ConsoleShow, 0);
        assert!(!visible());
        overlay().registry.set(Id::Hud, 1);
    }
}
