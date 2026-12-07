//! The HUD's contents: [`build`] lays what the overlay knows out as a
//! [`Screen`].

use super::screen::{Graph, Screen, color, wrap};
use super::stats::{Rates, Summary, TARGET_MS};

/// How much the HUD shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Detail {
    /// One line.
    Compact,
    Full,
}

/// Columns of the full HUD; the graph takes 40 of them (one pixel to a
/// frame at scale 1).
pub const FULL_COLS: u16 = 46;
pub const GRAPH_COLS: u16 = 40;
pub const GRAPH_ROWS: u16 = 6;
/// The graph's top, in tenths of a millisecond.
pub const GRAPH_TOP: u16 = 1000;

/// What frame generation does.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameGen {
    /// `MVFG`, `MetalFX` or `off`.
    pub mode: &'static str,
    /// Pictures generated to each rendered frame the mode is set to.
    pub per_frame: u32,
}

/// Everything the HUD shows.
#[derive(Debug, Clone)]
pub struct Input<'a> {
    pub detail: Detail,
    pub rates: Option<Rates>,
    pub summary: Option<Summary>,
    pub window_secs: f64,
    /// Frame times in milliseconds, oldest first.
    pub graph: &'a [f32],
    pub frame_gen: FrameGen,
    /// The size the title renders at and the size shown, when known.
    pub render: Option<(u32, u32)>,
    pub output: Option<(u32, u32)>,
    pub upscaler: Option<&'a str>,
    /// The Mangrove switches set, as `NAME=value`.
    pub switches: &'a [String],
    /// Lines other modules put up: (source, text).
    pub lines: &'a [(String, String)],
}

/// The color a frame time earns: green within the 30 fps target.
fn ms_color(ms: f64) -> u8 {
    if ms <= f64::from(TARGET_MS) + 0.1 {
        color::GREEN
    } else if ms <= 2.0 * f64::from(TARGET_MS) {
        color::YELLOW
    } else {
        color::RED
    }
}

/// The lines the HUD puts as text, before the graph and after it, with their
/// colors. (Kept apart from the cells so the content is easy to test.)
/// A line and its color.
type Line = (String, u8);

fn lines(input: &Input<'_>, width: usize) -> (Vec<Line>, Vec<Line>) {
    let mut top = Vec::new();
    let mut bottom = Vec::new();
    let fg = &input.frame_gen;
    match &input.rates {
        Some(r) => {
            top.push((
                format!("Rendered {:6.1} fps {:6.1} ms", r.rendered_fps, r.frame_ms),
                ms_color(r.frame_ms),
            ));
            top.push((format!("Shown    {:6.1} fps", r.shown_fps), color::WHITE));
        }
        None => top.push(("Rendered waiting for frames".to_owned(), color::GRAY)),
    }
    let fg_text = if fg.mode == "off" {
        "FG       off".to_owned()
    } else {
        match &input.rates {
            Some(r) => format!(
                "FG       {} x{} set, {:.2} generated per frame",
                fg.mode,
                fg.per_frame + 1,
                r.generated_per_frame
            ),
            None => format!("FG       {} x{} set", fg.mode, fg.per_frame + 1),
        }
    };
    top.push((fg_text, color::CYAN));
    if let Some(s) = &input.summary {
        top.push((
            format!(
                "Avg {:.1} fps  1% low {:.1} fps  worst {:.0} ms",
                s.average_fps, s.low_fps, s.worst_ms
            ),
            color::WHITE,
        ));
        top.push((
            format!(
                "         over {} frames, last {:.0} s",
                s.frames, input.window_secs
            ),
            color::GRAY,
        ));
    }
    if let Some(r) = &input.rates {
        top.push((
            format!(
                "Prep {:.1} ms  GPU {:.1} ms  Rest {:.1} ms",
                r.prepare_ms, r.gpu_ms, r.rest_ms
            ),
            color::WHITE,
        ));
        for l in wrap(
            "Prep: host work before a submission. GPU: submission to its fence. Rest: the frame minus both, not measured.",
            width,
        ) {
            top.push((l, color::GRAY));
        }
    }
    bottom.push((
        format!(
            "Last {} frames, top 100 ms, line 33.3 ms",
            input.graph.len()
        ),
        color::GRAY,
    ));
    let size = |s: Option<(u32, u32)>| s.map_or("?".to_owned(), |(w, h)| format!("{w}x{h}"));
    let scale = match (input.render, input.output) {
        (Some((rw, _)), Some((ow, _))) if rw > 0 => {
            format!(" ({:.2}x)", f64::from(ow) / f64::from(rw))
        }
        _ => String::new(),
    };
    for l in wrap(
        &format!(
            "Render {} -> output {}{}  upscaler: {}",
            size(input.render),
            size(input.output),
            scale,
            input.upscaler.unwrap_or("none seen")
        ),
        width,
    ) {
        bottom.push((l, color::WHITE));
    }
    if !input.switches.is_empty() {
        for l in wrap(&format!("Switches: {}", input.switches.join(" ")), width) {
            bottom.push((l, color::GRAY));
        }
    }
    (top, bottom)
}

fn external(input: &Input<'_>, width: usize) -> Vec<Line> {
    input
        .lines
        .iter()
        .flat_map(|(source, text)| wrap(&format!("{source}: {text}"), width))
        .map(|l| (l, color::ORANGE))
        .collect()
}

/// The screen for `input`.
pub fn build(input: &Input<'_>) -> Screen {
    match input.detail {
        Detail::Compact => compact(input),
        Detail::Full => full(input),
    }
}

fn compact(input: &Input<'_>) -> Screen {
    let mut line = match &input.rates {
        Some(r) => {
            let mut l = format!(
                "R {:.1}  S {:.1} fps  {:.1} ms",
                r.rendered_fps, r.shown_fps, r.frame_ms
            );
            if input.frame_gen.mode != "off" {
                l.push_str(&format!(
                    "  FG {} x{}",
                    input.frame_gen.mode,
                    input.frame_gen.per_frame + 1
                ));
            }
            if let Some(s) = &input.summary {
                l.push_str(&format!("  1% {:.1}", s.low_fps));
            }
            l
        }
        None => "waiting for frames".to_owned(),
    };
    let color = input
        .rates
        .as_ref()
        .map_or(color::GRAY, |r| ms_color(r.frame_ms));
    let extra = external(input, 60);
    let cols = extra
        .iter()
        .map(|(l, _)| l.chars().count())
        .chain([line.chars().count()])
        .max()
        .unwrap_or(1) as u16;
    let mut screen = Screen::new(cols, 1 + extra.len() as u16);
    screen.put(0, 0, &std::mem::take(&mut line), color, 0);
    for (i, (l, c)) in extra.iter().enumerate() {
        screen.put(0, 1 + i as u16, l, *c, 0);
    }
    screen
}

fn full(input: &Input<'_>) -> Screen {
    let width = usize::from(FULL_COLS);
    let (top, bottom) = lines(input, width);
    let extra = external(input, width);
    let rows = top.len() + usize::from(GRAPH_ROWS) + bottom.len() + extra.len();
    let mut screen = Screen::new(FULL_COLS, rows as u16);
    let mut row = 0u16;
    for (l, c) in top {
        screen.put(0, row, &l, c, 0);
        row += 1;
    }
    screen.graph = Some(Graph {
        col: 0,
        row,
        cols: GRAPH_COLS,
        rows: GRAPH_ROWS,
        values: input
            .graph
            .iter()
            .map(|&ms| (ms * 10.0).round().clamp(0.0, f32::from(GRAPH_TOP)) as u16)
            .collect(),
        top: GRAPH_TOP,
    });
    row += GRAPH_ROWS;
    for (l, c) in bottom.into_iter().chain(extra) {
        screen.put(0, row, &l, c, 0);
        row += 1;
    }
    screen
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rates() -> Rates {
        Rates {
            rendered_fps: 29.8,
            shown_fps: 59.6,
            frame_ms: 33.6,
            prepare_ms: 4.1,
            gpu_ms: 20.3,
            rest_ms: 9.2,
            generated_per_frame: 1.0,
        }
    }

    fn input<'a>(
        graph: &'a [f32],
        switches: &'a [String],
        lines: &'a [(String, String)],
    ) -> Input<'a> {
        Input {
            detail: Detail::Full,
            rates: Some(rates()),
            summary: Some(Summary {
                frames: 298,
                average_fps: 29.7,
                low_fps: 24.1,
                worst_ms: 51.0,
            }),
            window_secs: 10.0,
            graph,
            frame_gen: FrameGen {
                mode: "MVFG",
                per_frame: 1,
            },
            render: Some((1920, 1080)),
            output: Some((3840, 2160)),
            upscaler: Some("MetalFX temporal"),
            switches,
            lines,
        }
    }

    #[test]
    fn the_full_hud_shows_every_measured_figure_with_its_label() {
        let sw = ["MVFG=1".to_owned(), "FRAMEGEN=1".to_owned()];
        let graph = [33.0f32; 10];
        let s = build(&input(&graph, &sw, &[]));
        let text = s.text().join("\n");
        for want in [
            "Rendered   29.8 fps   33.6 ms",
            "Shown      59.6 fps",
            "FG       MVFG x2 set, 1.00 generated per frame",
            "Avg 29.7 fps  1% low 24.1 fps  worst 51 ms",
            "over 298 frames, last 10 s",
            "Prep 4.1 ms  GPU 20.3 ms  Rest 9.2 ms",
            "Render 1920x1080 -> output 3840x2160 (2.00x)",
            "upscaler: MetalFX temporal",
            "Switches: MVFG=1 FRAMEGEN=1",
            "Last 10 frames, top 100 ms, line 33.3 ms",
        ] {
            assert!(text.contains(want), "missing {want:?} in\n{text}");
        }
        assert!(s.graph.is_some());
        assert_eq!(s.cols, FULL_COLS);
    }

    #[test]
    fn every_line_fits_the_columns() {
        let sw: Vec<String> = (0..40).map(|i| format!("SWITCH_NUMBER_{i}=1")).collect();
        let graph = [10.0f32; 240];
        let lines = [(
            "mp".to_owned(),
            "connected to a very long server name with many players".to_owned(),
        )];
        let s = build(&input(&graph, &sw, &lines));
        for r in 0..s.rows {
            assert!(s.row_text(r).chars().count() == usize::from(FULL_COLS));
        }
        // Wrapped text is not cut: all switches are there.
        let text = s.text().join(" ");
        assert!(text.contains("SWITCH_NUMBER_39=1"));
        assert!(text.contains("mp: connected to a very long"));
    }

    #[test]
    fn the_graph_block_is_reserved_between_the_text_blocks() {
        let graph = [10.0f32, 20.0, 120.0];
        let s = build(&input(&graph, &[], &[]));
        let g = s.graph.as_ref().unwrap();
        assert_eq!((g.cols, g.rows), (GRAPH_COLS, GRAPH_ROWS));
        assert_eq!(
            g.values,
            [100, 200, 1000],
            "tenths of a ms, clipped at the top"
        );
        // Text above and below the block, none inside it.
        assert!(!s.row_text(g.row - 1).trim_end().is_empty());
        for r in g.row..g.row + g.rows {
            assert!(s.row_text(r).trim().is_empty());
        }
        assert!(s.row_text(g.row + g.rows).starts_with("Last "));
    }

    #[test]
    fn no_frames_yet_says_so_and_frame_generation_off_is_plain() {
        let mut i = input(&[], &[], &[]);
        i.rates = None;
        i.summary = None;
        i.frame_gen = FrameGen {
            mode: "off",
            per_frame: 0,
        };
        i.render = None;
        i.output = None;
        i.upscaler = None;
        let text = build(&i).text().join("\n");
        assert!(text.contains("Rendered waiting for frames"));
        assert!(text.contains("FG       off"));
        assert!(text.contains("Render ? -> output ? upscaler: none seen"));
        assert!(!text.contains("Prep"));
    }

    #[test]
    fn the_compact_hud_is_one_line_plus_other_modules_lines() {
        let mut i = input(&[], &[], &[]);
        i.detail = Detail::Compact;
        let s = build(&i);
        assert_eq!(s.rows, 1);
        assert_eq!(
            s.text()[0],
            "R 29.8  S 59.6 fps  33.6 ms  FG MVFG x2  1% 24.1"
        );
        assert!(s.graph.is_none());
        let lines = [("mp".to_owned(), "3 players".to_owned())];
        i.lines = &lines;
        let s = build(&i);
        assert_eq!(s.rows, 2);
        assert_eq!(s.text()[1], "mp: 3 players");
        i.frame_gen = FrameGen {
            mode: "off",
            per_frame: 0,
        };
        assert_eq!(build(&i).text()[0], "R 29.8  S 59.6 fps  33.6 ms  1% 24.1");
    }

    #[test]
    fn the_frame_time_color_follows_the_target() {
        assert_eq!(ms_color(16.0), color::GREEN);
        assert_eq!(ms_color(33.3), color::GREEN);
        assert_eq!(ms_color(40.0), color::YELLOW);
        assert_eq!(ms_color(80.0), color::RED);
    }
}
