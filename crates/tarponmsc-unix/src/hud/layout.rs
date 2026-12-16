//! Where each part of the native HUD sits in its panel, in points at HUD
//! scale 1 (multiply by the scale). Pure geometry, tested without a window;
//! the view's y axis points down.

use super::model::{Id, LINES};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    const fn new(x: f64, y: f64, w: f64, h: f64) -> Rect {
        Rect { x, y, w, h }
    }

    pub fn contains(&self, x: f64, y: f64) -> bool {
        x >= self.x && x <= self.x + self.w && y >= self.y && y <= self.y + self.h
    }

    fn scaled(self, s: f64) -> Rect {
        Rect::new(self.x * s, self.y * s, self.w * s, self.h * s)
    }
}

/// The panel's width at scale 1.
pub const WIDTH: f64 = 400.0;
/// The corner radius at scale 1.
pub const RADIUS: f64 = 8.0;
/// The gap between the panel and the window's edge at scale 1.
pub const MARGIN: f64 = 12.0;

const PAD: f64 = 12.0;

#[derive(Clone, Debug, Default)]
pub struct Geometry {
    pub size: (f64, f64),
    pub title: Rect,
    pub button_mode: Rect,
    pub button_corner: Rect,
    pub accent: Rect,
    pub big_left: Rect,
    pub big_right: Rect,
    /// The frame-time graph; the minimal view has none.
    pub graph: Option<Rect>,
    pub lines: Vec<(Id, Rect)>,
}

fn line_height(id: Id) -> f64 {
    match id {
        Id::Slowest => 28.0,
        // The picture rows may take two lines.
        Id::Picture | Id::Present | Id::Hdr | Id::Edr | Id::Rt | Id::Rays | Id::Light => 28.0,
        Id::Machine => 12.0,
        _ => 14.0,
    }
}

/// The geometry of the full or the minimal view at `scale`.
pub fn geometry(full: bool, scale: f64) -> Geometry {
    let inner = WIDTH - 2.0 * PAD;
    let mut y = 10.0;
    let title = Rect::new(PAD, y, 160.0, 14.0);
    let button_mode = Rect::new(WIDTH - PAD - 22.0, y, 22.0, 14.0);
    let button_corner = Rect::new(WIDTH - PAD - 22.0 - 4.0 - 22.0, y, 22.0, 14.0);
    y += 14.0 + 5.0;
    let accent = Rect::new(PAD, y, inner, 1.5);
    y += 1.5 + 8.0;
    let big_left = Rect::new(PAD, y, 190.0, 44.0);
    let big_right = Rect::new(WIDTH - PAD - 110.0, y, 110.0, 44.0);
    y += 44.0 + 6.0;
    let graph = full.then(|| {
        let r = Rect::new(PAD, y, inner, 40.0);
        y += 40.0 + 6.0;
        r
    });
    let mut lines = Vec::new();
    for &(id, only_full) in &LINES {
        if only_full && !full {
            continue;
        }
        let h = line_height(id);
        lines.push((id, Rect::new(PAD, y, inner, h).scaled(scale)));
        y += h + 2.0;
    }
    let height = y - 2.0 + PAD;
    Geometry {
        size: (WIDTH * scale, height * scale),
        title: title.scaled(scale),
        button_mode: button_mode.scaled(scale),
        button_corner: button_corner.scaled(scale),
        accent: accent.scaled(scale),
        big_left: big_left.scaled(scale),
        big_right: big_right.scaled(scale),
        graph: graph.map(|g| g.scaled(scale)),
        lines,
    }
}

/// Where the panel's origin goes in a parent of `parent` size, for corner
/// 0 top-left, 1 top-right, 2 bottom-left, 3 bottom-right, in a view whose
/// y axis points down (`flipped`) or up.
pub fn origin(
    corner: u32,
    parent: (f64, f64),
    panel: (f64, f64),
    margin: f64,
    flipped: bool,
) -> (f64, f64) {
    let x = if corner & 1 == 0 {
        margin
    } else {
        parent.0 - panel.0 - margin
    };
    let top = corner < 2;
    let y = match (top, flipped) {
        (true, true) | (false, false) => margin,
        (true, false) | (false, true) => parent.1 - panel.1 - margin,
    };
    (x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_buttons_are_apart_and_inside_the_panel() {
        let g = geometry(true, 1.0);
        assert!(g.button_mode.x >= g.button_corner.x + g.button_corner.w);
        assert!(g.button_mode.x + g.button_mode.w <= WIDTH);
        assert!(!g.button_mode.contains(g.button_corner.x, g.button_corner.y));
    }

    #[test]
    fn the_minimal_view_is_shorter_and_has_no_graph() {
        let (full, min) = (geometry(true, 1.0), geometry(false, 1.0));
        assert!(min.graph.is_none() && full.graph.is_some());
        assert!(min.size.1 < full.size.1);
        assert!(min.lines.len() < full.lines.len());
    }

    #[test]
    fn lines_stack_without_overlap_and_scale_with_it() {
        for scale in [1.0, 2.0] {
            let g = geometry(true, scale);
            let mut bottom = g.graph.unwrap().y + g.graph.unwrap().h;
            for (_, r) in &g.lines {
                assert!(r.y >= bottom, "{r:?} over {bottom}");
                bottom = r.y + r.h;
            }
            assert!(bottom <= g.size.1);
        }
        assert_eq!(geometry(true, 2.0).size.0, 2.0 * WIDTH);
    }

    #[test]
    fn corners_put_the_panel_at_the_chosen_edges() {
        let (parent, panel) = ((1000.0, 800.0), (100.0, 50.0));
        assert_eq!(origin(0, parent, panel, 10.0, true), (10.0, 10.0));
        assert_eq!(origin(1, parent, panel, 10.0, true), (890.0, 10.0));
        assert_eq!(origin(2, parent, panel, 10.0, true), (10.0, 740.0));
        assert_eq!(origin(3, parent, panel, 10.0, false), (890.0, 10.0));
        assert_eq!(origin(0, parent, panel, 10.0, false), (10.0, 740.0));
    }
}
