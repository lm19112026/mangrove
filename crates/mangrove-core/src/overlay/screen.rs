//! What the overlay draws: a grid of character cells, an optional bar graph
//! over a block of cells, and the words the present pass reads.
//!
//! The present pass draws the grid at the output's resolution after the
//! picture is final, scaled by a whole factor. [`Screen::render`] is the same
//! drawing on the CPU, which the tests (and the shader's test) compare
//! against.

use super::font::{self, CELL_H, CELL_W};
use super::stats::TARGET_MS;

/// Colors: 0 is the panel's own; 1 to 8 are text colors; 9 on is for cell
/// backgrounds.
pub const PALETTE: [[u8; 3]; 16] = [
    [8, 10, 14],
    [236, 238, 240],
    [150, 156, 166],
    [96, 214, 120],
    [240, 208, 88],
    [240, 96, 88],
    [96, 208, 232],
    [244, 156, 72],
    [150, 150, 255],
    [52, 84, 150],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
];

pub mod color {
    pub const PANEL: u8 = 0;
    pub const WHITE: u8 = 1;
    pub const GRAY: u8 = 2;
    pub const GREEN: u8 = 3;
    pub const YELLOW: u8 = 4;
    pub const RED: u8 = 5;
    pub const CYAN: u8 = 6;
    pub const ORANGE: u8 = 7;
    pub const BLUE: u8 = 8;
    /// Background of the menu's selected row.
    pub const SELECT: u8 = 9;
}

/// The panel's opacity, out of 255.
pub const PANEL_ALPHA: u32 = 170;

/// Words before the colors: see [`Screen::words`].
pub const HEADER_WORDS: usize = 16;
/// Where the font's words start.
pub const FONT_AT: usize = HEADER_WORDS + 16;
/// Where the cells start.
pub const CELLS_AT: usize = FONT_AT + font::COUNT * 2;

/// A block of cells drawn as a frame-time bar graph.
#[derive(Debug, Clone, PartialEq)]
pub struct Graph {
    pub col: u16,
    pub row: u16,
    pub cols: u16,
    pub rows: u16,
    /// Frame times in tenths of a millisecond, oldest first.
    pub values: Vec<u16>,
    /// The time the graph's top stands for, in tenths of a millisecond.
    pub top: u16,
}

/// One cell: the character and its colors, packed for the shader.
pub fn cell(ch: char, fg: u8, bg: u8) -> u32 {
    let code = u8::try_from(ch)
        .ok()
        .filter(|c| (font::FIRST..=font::LAST).contains(c));
    u32::from(code.unwrap_or(b'?')) | u32::from(fg & 15) << 8 | u32::from(bg & 15) << 12
}

#[derive(Debug, Clone, PartialEq)]
pub struct Screen {
    pub cols: u16,
    pub rows: u16,
    /// Row by row; 0 is an empty cell.
    pub cells: Vec<u32>,
    pub graph: Option<Graph>,
}

impl Screen {
    pub fn new(cols: u16, rows: u16) -> Self {
        Self {
            cols,
            rows,
            cells: vec![0; usize::from(cols) * usize::from(rows)],
            graph: None,
        }
    }

    /// Writes `text` at (`col`, `row`), cut at the right edge; returns the
    /// characters written.
    pub fn put(&mut self, col: u16, row: u16, text: &str, fg: u8, bg: u8) -> usize {
        if row >= self.rows {
            return 0;
        }
        let mut n = 0;
        for (i, ch) in text.chars().enumerate() {
            let c = col as usize + i;
            if c >= usize::from(self.cols) {
                break;
            }
            self.cells[usize::from(row) * usize::from(self.cols) + c] = cell(ch, fg, bg);
            n += 1;
        }
        n
    }

    /// Fills a row's cells with `bg` (spaces) so the color shows behind text
    /// written after.
    pub fn fill_row(&mut self, row: u16, bg: u8) {
        if row < self.rows {
            let at = usize::from(row) * usize::from(self.cols);
            self.cells[at..at + usize::from(self.cols)].fill(cell(' ', 0, bg));
        }
    }

    /// Pixels the panel takes at `scale`, its padding included.
    pub fn panel_size(&self, scale: u32) -> (u32, u32) {
        (
            u32::from(self.cols) * CELL_W * scale + 2 * padding(scale),
            u32::from(self.rows) * CELL_H * scale + 2 * padding(scale),
        )
    }

    /// The shader's input: [`HEADER_WORDS`] header words, the 16 colors, the
    /// font ([`font::shader_words`]), the cells, then the graph's values two to
    /// a word.
    ///
    /// Header: 0 and 1 the panel's top left in pixels, 2 the scale, 3 and 4
    /// columns and rows, 5 to 8 the graph's column, row, columns and rows (0
    /// columns: no graph), 9 its value count, 10 its top, 11 the target line's
    /// height in the same unit, 12 the panel's opacity, 13 where the cells
    /// start in the words and 14 where the graph's values do.
    pub fn words(&self, origin: (u32, u32), scale: u32) -> Vec<u32> {
        let mut w = vec![0u32; HEADER_WORDS];
        w[0] = origin.0;
        w[1] = origin.1;
        w[2] = scale;
        w[3] = u32::from(self.cols);
        w[4] = u32::from(self.rows);
        if let Some(g) = &self.graph {
            w[5] = u32::from(g.col);
            w[6] = u32::from(g.row);
            w[7] = u32::from(g.cols);
            w[8] = u32::from(g.rows);
            w[9] = g.values.len() as u32;
            w[10] = u32::from(g.top);
            w[11] = (TARGET_MS * 10.0).round() as u32;
        }
        w[12] = PANEL_ALPHA;
        w[13] = CELLS_AT as u32;
        w[14] = (CELLS_AT + self.cells.len()) as u32;
        w.extend(
            PALETTE
                .iter()
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], 0])),
        );
        w.extend(font::shader_words());
        w.extend_from_slice(&self.cells);
        if let Some(g) = &self.graph {
            w.extend(
                g.values
                    .chunks(2)
                    .map(|p| u32::from(p[0]) | u32::from(p.get(1).copied().unwrap_or(0)) << 16),
            );
        }
        w
    }

    /// Draws the panel over `base` (RGB, row by row, `width` wide) with its
    /// top left at `origin`, as the present pass does: the CPU reference.
    pub fn render(&self, base: &mut [[u8; 3]], width: u32, origin: (u32, u32), scale: u32) {
        let (pw, ph) = self.panel_size(scale);
        let height = base.len() as u32 / width;
        for y in origin.1..(origin.1 + ph).min(height) {
            for x in origin.0..(origin.0 + pw).min(width) {
                let px = &mut base[(y * width + x) as usize];
                *px = self.shade((x - origin.0, y - origin.1), scale, *px);
            }
        }
    }

    /// The color of panel pixel `at` over `under`: the shader's function.
    pub fn shade(&self, at: (u32, u32), scale: u32, under: [u8; 3]) -> [u8; 3] {
        let pad = padding(scale);
        let mix = |a: u8, b: u8, alpha: u32| {
            ((u32::from(a) * (255 - alpha) + u32::from(b) * alpha + 127) / 255) as u8
        };
        let blend = |top: [u8; 3], alpha: u32, base: [u8; 3]| {
            [0, 1, 2].map(|i| mix(base[i], top[i], alpha))
        };
        let panel = blend(PALETTE[0], PANEL_ALPHA, under);
        if at.0 < pad || at.1 < pad {
            return panel;
        }
        let (qx, qy) = (at.0 - pad, at.1 - pad);
        if qx >= u32::from(self.cols) * CELL_W * scale
            || qy >= u32::from(self.rows) * CELL_H * scale
        {
            return panel;
        }
        let (col, row) = (qx / (CELL_W * scale), qy / (CELL_H * scale));
        let (ix, iy) = (qx % (CELL_W * scale) / scale, qy % (CELL_H * scale) / scale);
        if let Some(g) = &self.graph
            && (u32::from(g.col)..u32::from(g.col + g.cols)).contains(&col)
            && (u32::from(g.row)..u32::from(g.row + g.rows)).contains(&row)
        {
            return self.graph_pixel(g, (qx, qy), scale, panel);
        }
        let v = self.cells[(row * u32::from(self.cols) + col) as usize];
        let (code, fg, bg) = (v & 255, (v >> 8 & 15) as usize, (v >> 12 & 15) as usize);
        let mut out = if bg != 0 {
            blend(PALETTE[bg], 235, under)
        } else {
            panel
        };
        if code >= u32::from(font::FIRST) && font::pixel(char::from(code as u8), ix, iy) {
            out = PALETTE[fg];
        }
        out
    }

    fn graph_pixel(&self, g: &Graph, (qx, qy): (u32, u32), scale: u32, panel: [u8; 3]) -> [u8; 3] {
        let x0 = u32::from(g.col) * CELL_W * scale;
        let y0 = u32::from(g.row) * CELL_H * scale;
        let height = u32::from(g.rows) * CELL_H * scale;
        let (x, y) = (qx - x0, qy - y0);
        // The graph is as wide as its values need: one value to `scale`
        // pixels, newest at the right edge.
        let width = u32::from(g.cols) * CELL_W * scale;
        let count = g.values.len() as u32;
        let from_right = (width - 1 - x) / scale;
        // The target line, one pixel of the scale thick.
        let above = height - 1 - y;
        let line = u32::from(TARGET_MS_X10) * height / u32::from(g.top.max(1));
        if above / scale == line / scale && line < height {
            return PALETTE[usize::from(color::CYAN)];
        }
        if from_right < count {
            let ms = u32::from(g.values[(count - 1 - from_right) as usize]);
            let bar = (ms.min(u32::from(g.top)) * height / u32::from(g.top.max(1))).max(scale);
            if above < bar {
                let c = if ms <= u32::from(TARGET_MS_X10) {
                    color::GREEN
                } else if ms <= 2 * u32::from(TARGET_MS_X10) {
                    color::YELLOW
                } else {
                    color::RED
                };
                return PALETTE[usize::from(c)];
            }
        }
        panel
    }
}

/// The target line's height in tenths of a millisecond.
const TARGET_MS_X10: u16 = 333;

/// The panel's padding around its cells.
pub fn padding(scale: u32) -> u32 {
    2 * scale
}

/// The whole factor to draw at for an output `height` pixels tall: one at
/// 720 and below the next step, 3 at 4K. `choice` 0 is automatic; 1 to 4 fix
/// it.
pub fn scale_for(height: u32, choice: i64) -> u32 {
    if (1..=4).contains(&choice) {
        return choice as u32;
    }
    (height / 720).clamp(1, 4)
}

/// `text` broken into lines of at most `width` characters at spaces; a word
/// longer than a line is cut. No line is empty unless `text` is.
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let width = width.max(1);
    let mut lines = Vec::new();
    let mut line = String::new();
    for word in text.split_whitespace() {
        let mut word = word;
        loop {
            let used = line.chars().count();
            let w = word.chars().count();
            if used == 0 && w <= width {
                line.push_str(word);
                break;
            } else if used > 0 && used + 1 + w <= width {
                line.push(' ');
                line.push_str(word);
                break;
            } else if used > 0 {
                lines.push(std::mem::take(&mut line));
            } else {
                let cut: String = word.chars().take(width).collect();
                lines.push(cut.clone());
                word = &word[cut.len()..];
            }
        }
    }
    if !line.is_empty() || lines.is_empty() {
        lines.push(line);
    }
    lines
}

impl Screen {
    /// This screen with `other` below it, as one panel: as wide as the wider,
    /// the graph (if any) staying where it is.
    pub fn stack_below(&self, other: &Screen) -> Screen {
        let cols = self.cols.max(other.cols);
        let mut out = Screen::new(cols, self.rows + other.rows);
        for (screen, top) in [(self, 0), (other, self.rows)] {
            for r in 0..screen.rows {
                let from = usize::from(r) * usize::from(screen.cols);
                let to = usize::from(top + r) * usize::from(cols);
                out.cells[to..to + usize::from(screen.cols)]
                    .copy_from_slice(&screen.cells[from..from + usize::from(screen.cols)]);
            }
        }
        out.graph = self.graph.clone();
        out
    }

    /// The characters of `row`, empty cells as spaces (for tests and logs).
    pub fn row_text(&self, row: u16) -> String {
        let at = usize::from(row) * usize::from(self.cols);
        self.cells[at..at + usize::from(self.cols)]
            .iter()
            .map(|&c| match (c & 255) as u8 {
                0 => ' ',
                code => char::from(code),
            })
            .collect()
    }

    /// Every row's text, trailing spaces cut.
    pub fn text(&self) -> Vec<String> {
        (0..self.rows)
            .map(|r| self.row_text(r).trim_end().to_owned())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrapping_breaks_at_spaces_and_cuts_long_words() {
        assert_eq!(wrap("aaa bbb ccc", 7), ["aaa bbb", "ccc"]);
        assert_eq!(wrap("aaa bbb ccc", 8), ["aaa bbb", "ccc"]);
        assert_eq!(wrap("aaa bbb ccc", 11), ["aaa bbb ccc"]);
        assert_eq!(wrap("abcdefghij kl", 4), ["abcd", "efgh", "ij", "kl"]);
        assert_eq!(wrap("  a   b  ", 10), ["a b"]);
        assert_eq!(wrap("", 5), [""]);
        assert_eq!(wrap("x", 0), ["x"]);
        assert!(
            wrap("a b c d e f g h", 5)
                .iter()
                .all(|l| l.chars().count() <= 5)
        );
    }

    #[test]
    fn putting_text_stops_at_the_right_edge() {
        let mut s = Screen::new(5, 2);
        assert_eq!(s.put(3, 0, "abcdef", color::WHITE, 0), 2);
        assert_eq!(s.cells[3], cell('a', 1, 0));
        assert_eq!(s.cells[4], cell('b', 1, 0));
        assert_eq!(s.put(0, 2, "x", 1, 0), 0, "past the last row");
        assert_eq!(s.cells[5..].iter().filter(|&&c| c != 0).count(), 0);
    }

    #[test]
    fn a_cell_packs_the_code_and_the_colors() {
        let c = cell('A', 3, 9);
        assert_eq!(c & 255, 0x41);
        assert_eq!(c >> 8 & 15, 3);
        assert_eq!(c >> 12 & 15, 9);
        assert_eq!(cell('\u{e9}', 0, 0) & 255, u32::from(b'?'));
    }

    #[test]
    fn the_scale_follows_the_output_height() {
        assert_eq!(scale_for(720, 0), 1);
        assert_eq!(scale_for(1080, 0), 1);
        assert_eq!(scale_for(1440, 0), 2);
        assert_eq!(scale_for(2160, 0), 3);
        assert_eq!(scale_for(4320, 0), 4);
        assert_eq!(scale_for(2160, 2), 2);
        assert_eq!(scale_for(100, 0), 1);
    }

    #[test]
    fn stacking_puts_one_screen_under_the_other_at_the_wider_width() {
        let mut a = Screen::new(3, 1);
        a.put(0, 0, "abc", color::WHITE, 0);
        a.graph = Some(Graph {
            col: 0,
            row: 0,
            cols: 3,
            rows: 1,
            values: vec![1],
            top: 10,
        });
        let mut b = Screen::new(5, 2);
        b.put(0, 0, "12345", color::GRAY, 0);
        b.put(0, 1, "xy", color::GRAY, 0);
        let s = a.stack_below(&b);
        assert_eq!((s.cols, s.rows), (5, 3));
        assert_eq!(s.text(), ["abc", "12345", "xy"]);
        assert_eq!(s.graph, a.graph);
    }

    #[test]
    fn the_panel_size_counts_cells_scale_and_padding() {
        let s = Screen::new(10, 4);
        assert_eq!(s.panel_size(1), (60 + 4, 36 + 4));
        assert_eq!(s.panel_size(3), (180 + 12, 108 + 12));
    }

    fn base(w: u32, h: u32, c: [u8; 3]) -> Vec<[u8; 3]> {
        vec![c; (w * h) as usize]
    }

    #[test]
    fn rendered_text_has_the_glyph_scaled_by_a_whole_factor() {
        let mut s = Screen::new(1, 1);
        s.put(0, 0, "A", color::WHITE, 0);
        for scale in [1, 3] {
            let (pw, ph) = s.panel_size(scale);
            let mut img = base(pw + 4, ph + 4, [100, 100, 100]);
            s.render(&mut img, pw + 4, (2, 2), scale);
            let at = |x: u32, y: u32| img[((y + 2) * (pw + 4) + x + 2) as usize];
            let pad = padding(scale);
            for gy in 0..8u32 {
                for gx in 0..5u32 {
                    for (dx, dy) in [(0, 0), (scale - 1, scale - 1)] {
                        let p = at(pad + gx * scale + dx, pad + gy * scale + dy);
                        let want = if font::pixel('A', gx, gy) {
                            PALETTE[1]
                        } else {
                            blend_panel([100; 3])
                        };
                        assert_eq!(p, want, "scale {scale} glyph pixel {gx},{gy}");
                    }
                }
            }
            // Outside the panel nothing changed.
            assert_eq!(img[0], [100, 100, 100]);
        }
    }

    fn blend_panel(under: [u8; 3]) -> [u8; 3] {
        [0, 1, 2].map(|i| {
            ((u32::from(under[i]) * (255 - PANEL_ALPHA)
                + u32::from(PALETTE[0][i]) * PANEL_ALPHA
                + 127)
                / 255) as u8
        })
    }

    #[test]
    fn the_panel_is_translucent_over_the_picture() {
        let s = Screen::new(2, 1);
        let dark = s.shade((0, 0), 1, [0, 0, 0]);
        let bright = s.shade((0, 0), 1, [255, 255, 255]);
        assert!(bright[0] > dark[0] + 50, "the picture shows through");
        assert!(bright[0] < 255 && dark[0] > 0 || PALETTE[0][0] == 0);
    }

    #[test]
    fn a_cell_background_covers_the_picture_behind_it() {
        let mut s = Screen::new(2, 1);
        s.fill_row(0, color::SELECT);
        let p = s.shade((padding(1) + 5, padding(1) + 8), 1, [255, 255, 255]);
        let q = s.shade((padding(1) + 5, padding(1) + 8), 1, [0, 0, 0]);
        assert!(p[0].abs_diff(q[0]) < 25, "nearly opaque: {p:?} {q:?}");
    }

    #[test]
    fn words_lay_out_header_palette_cells_and_graph() {
        let mut s = Screen::new(3, 2);
        s.put(0, 0, "hi", color::GREEN, 0);
        s.graph = Some(Graph {
            col: 0,
            row: 1,
            cols: 3,
            rows: 1,
            values: vec![100, 200, 300],
            top: 500,
        });
        let w = s.words((16, 24), 3);
        assert_eq!(&w[..5], [16, 24, 3, 3, 2]);
        assert_eq!(&w[5..10], [0, 1, 3, 1, 3]);
        assert_eq!(w[10], 500);
        assert_eq!(w[11], 333);
        let cells = CELLS_AT;
        assert_eq!((w[13] as usize, w[14] as usize), (cells, cells + 6));
        assert_eq!(w[cells], cell('h', color::GREEN, 0));
        assert_eq!(w.len(), cells + 6 + 2);
        assert_eq!(w[cells + 6], 100 | 200 << 16);
        assert_eq!(w[cells + 7], 300);
        assert_eq!(&w[FONT_AT..CELLS_AT], font::shader_words());
        assert_eq!(w[HEADER_WORDS + 3], u32::from_le_bytes([96, 214, 120, 0]));
    }

    #[test]
    fn the_graph_draws_bars_in_the_frame_time_colors_and_a_target_line() {
        // 4 cells wide at scale 1: 24 px for 3 values: the right three px
        // pairs? one px per value, newest at the right edge.
        let mut s = Screen::new(4, 2);
        let values = vec![100, 333, 500, 900];
        s.graph = Some(Graph {
            col: 0,
            row: 0,
            cols: 4,
            rows: 2,
            values,
            top: 1000,
        });
        let pad = padding(1);
        let (w, h) = (24u32, 18u32);
        let px = |x: u32, y: u32| s.shade((pad + x, pad + y), 1, [0, 0, 0]);
        // Newest (900 ms-tenths: 90 ms) is the rightmost pixel column: red,
        // 90% of the height.
        assert_eq!(px(w - 1, h - 1), PALETTE[5]);
        assert_eq!(px(w - 1, 0), blend_panel([0; 3]), "above the bar");
        // Third from the right (333, at the target): green.
        assert_eq!(px(w - 3, h - 1), PALETTE[3]);
        // The oldest of four: 10 ms, green and short.
        assert_eq!(px(w - 4, h - 1), PALETTE[3]);
        assert_eq!(px(w - 4, h - 12), blend_panel([0; 3]));
        // Beyond the values (older than the oldest): empty.
        assert_eq!(px(0, h - 1), blend_panel([0; 3]));
        // The target line: 33.3 of 100 ms: 6 of 18 px above the floor.
        assert_eq!(px(0, h - 1 - 5), PALETTE[6]);
    }
}
