//! What the native HUD says: the stats the D3D12 side sends and the machine's
//! own figures become rows of coloured text runs. Pure data and no Cocoa, so
//! the traffic-light rules and the wording are tested without a window.

use super::{CAUSE_LEN, HudStats};

/// A colour by meaning; the view maps each to an `NSColor`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tone {
    Primary,
    Secondary,
    Tertiary,
    Green,
    Yellow,
    Red,
}

/// A font weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Weight {
    Regular,
    Medium,
    Semibold,
}

/// One styled piece of text. `size` is in points at HUD scale 1.
#[derive(Clone, Debug, PartialEq)]
pub struct Run {
    pub text: String,
    pub tone: Tone,
    pub size: f32,
    pub weight: Weight,
}

fn run(text: impl Into<String>, tone: Tone, size: f32, weight: Weight) -> Run {
    Run {
        text: text.into(),
        tone,
        size,
        weight,
    }
}

const BODY: f32 = 10.5;

fn body(text: impl Into<String>, tone: Tone) -> Run {
    run(text, tone, BODY, Weight::Regular)
}

fn label(text: &str) -> Run {
    run(text, Tone::Tertiary, BODY, Weight::Medium)
}

/// The colour a frame rate earns: 30 and above green, 20 and above yellow,
/// else red.
pub fn fps_tone(fps: f32) -> Tone {
    if fps >= 30.0 {
        Tone::Green
    } else if fps >= 20.0 {
        Tone::Yellow
    } else {
        Tone::Red
    }
}

/// The colour a load in percent earns: under 75 green, from 75 yellow, from
/// 90 red.
pub fn load_tone(percent: f32) -> Tone {
    if percent >= 90.0 {
        Tone::Red
    } else if percent >= 75.0 {
        Tone::Yellow
    } else {
        Tone::Green
    }
}

/// What the process and the machine report themselves, sampled on the
/// main thread.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SysSample {
    /// The process's CPU time as a share of all cores, percent (`None`
    /// until two samples are in).
    pub cpu_percent: Option<f32>,
    /// The same, in cores.
    pub cpu_cores: f32,
    pub ram_used_gb: f32,
    pub ram_total_gb: f32,
}

/// The machine line's parts, read once.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Machine {
    pub chip: String,
    pub model: String,
    pub os: String,
}

/// Which line is which, so the view can keep a label per line.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Id {
    Spread,
    Low,
    Gpu,
    Cpu,
    Ram,
    Shaders,
    FrameGen,
    Pacer,
    Slowest,
    Machine,
}

/// Lines under the graph, in order; `full` ones are left out of the minimal
/// view.
pub const LINES: [(Id, bool); 10] = [
    (Id::Spread, true),
    (Id::Low, false),
    (Id::Gpu, false),
    (Id::Cpu, true),
    (Id::Ram, true),
    (Id::Shaders, true),
    (Id::FrameGen, true),
    (Id::Pacer, true),
    (Id::Slowest, true),
    (Id::Machine, true),
];

/// The panel's text.
#[derive(Clone, Debug, Default)]
pub struct Rows {
    /// The big left block: fps and its ms.
    pub big_left: Vec<Run>,
    /// The big right block: shown fps.
    pub big_right: Vec<Run>,
    pub lines: Vec<(Id, Vec<Run>)>,
}

fn cause_text(bytes: &[u8; CAUSE_LEN]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn fg_name(mode: u32) -> &'static str {
    match mode {
        1 => "MVFG",
        2 => "MetalFX",
        _ => "off",
    }
}

fn gb(v: f32) -> String {
    if v < 1.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.1}")
    }
}

/// Lays the HUD's text out. `stats` is `None` before the first update;
/// `full` picks the full or the minimal view's lines.
pub fn build(stats: Option<&HudStats>, sys: &SysSample, machine: &Machine, full: bool) -> Rows {
    let mut rows = Rows::default();
    let Some(s) = stats.filter(|s| s.valid != 0) else {
        rows.big_left = vec![
            run("--", Tone::Tertiary, 30.0, Weight::Semibold),
            run(" fps", Tone::Tertiary, 12.0, Weight::Medium),
            body("\nwaiting for frames", Tone::Tertiary),
        ];
        rows.big_right = vec![body("", Tone::Tertiary)];
        add_machine(&mut rows, machine, full);
        return rows;
    };
    let tone = fps_tone(s.rendered_fps);
    rows.big_left = vec![
        run(
            format!("{:.1}", s.rendered_fps),
            tone,
            30.0,
            Weight::Semibold,
        ),
        run(" fps", Tone::Secondary, 12.0, Weight::Medium),
        body("\nrendered  ", Tone::Tertiary),
        run(
            format!("{:.1} ms", s.frame_ms),
            Tone::Primary,
            BODY,
            Weight::Medium,
        ),
    ];
    let shown_tone = fps_tone(s.shown_fps);
    rows.big_right = vec![
        run(
            format!("{:.1}", s.shown_fps),
            shown_tone,
            20.0,
            Weight::Semibold,
        ),
        run(" fps", Tone::Secondary, 11.0, Weight::Medium),
        body("\nshown", Tone::Tertiary),
    ];
    let mut push = |id: Id, runs: Vec<Run>| {
        let wanted = LINES
            .iter()
            .find(|(i, _)| *i == id)
            .is_some_and(|&(_, only_full)| full || !only_full);
        if wanted {
            rows.lines.push((id, runs));
        }
    };
    push(
        Id::Spread,
        vec![
            label("min "),
            body(format!("{:.1}", s.min_ms), Tone::Primary),
            label("  med "),
            body(format!("{:.1}", s.median_ms), Tone::Primary),
            label("  p95 "),
            body(format!("{:.1}", s.p95_ms), Tone::Primary),
            label("  max "),
            body(format!("{:.1}", s.max_ms), Tone::Primary),
            label(" ms"),
        ],
    );
    push(
        Id::Low,
        vec![
            label("1% low "),
            run(
                format!("{:.1} fps", s.low_fps),
                fps_tone(s.low_fps),
                BODY,
                Weight::Medium,
            ),
        ],
    );
    push(
        Id::Gpu,
        vec![
            label("GPU "),
            run(
                format!("{:.0}%", s.gpu_busy_pct),
                load_tone(s.gpu_busy_pct),
                BODY,
                Weight::Medium,
            ),
            body(format!("  {:.1} ms busy", s.gpu_busy_ms), Tone::Primary),
            label("  waiting "),
            body(format!("{:.1} ms", s.gpu_wait_ms), Tone::Primary),
        ],
    );
    let cpu = match sys.cpu_percent {
        Some(p) => vec![
            label("CPU "),
            run(format!("{p:.0}%"), load_tone(p), BODY, Weight::Medium),
            body(
                format!("  {:.1} cores busy", sys.cpu_cores),
                Tone::Secondary,
            ),
        ],
        None => vec![label("CPU "), body("measuring", Tone::Tertiary)],
    };
    push(Id::Cpu, cpu);
    let ram_percent = if sys.ram_total_gb > 0.0 {
        100.0 * sys.ram_used_gb / sys.ram_total_gb
    } else {
        0.0
    };
    push(
        Id::Ram,
        vec![
            label("RAM "),
            run(
                format!("{} / {} GB", gb(sys.ram_used_gb), gb(sys.ram_total_gb)),
                load_tone(ram_percent),
                BODY,
                Weight::Medium,
            ),
            body(format!("  {ram_percent:.0}%"), Tone::Secondary),
        ],
    );
    push(
        Id::Shaders,
        vec![
            label("Shaders "),
            body(format!("{:.1}/s", s.translations_per_s), Tone::Primary),
            body(" translated", Tone::Secondary),
        ],
    );
    let fg = if s.fg_mode == 0 {
        vec![label("Frame generation "), body("off", Tone::Secondary)]
    } else {
        vec![
            label("Frame generation "),
            run(
                format!("{} x{}", fg_name(s.fg_mode), s.fg_factor.max(1) + 1),
                Tone::Green,
                BODY,
                Weight::Medium,
            ),
            body(" on", Tone::Secondary),
        ]
    };
    push(Id::FrameGen, fg);
    let pacer = match s.pacer {
        0 => vec![label("Pacer "), body("off", Tone::Secondary)],
        1 => vec![
            label("Pacer "),
            body(
                format!("steady, {:.1} ms", s.pacer_period_ms),
                Tone::Primary,
            ),
        ],
        _ => vec![label("Pacer "), body("free-running", Tone::Primary)],
    };
    push(Id::Pacer, pacer);
    let cause = cause_text(&s.slowest_cause);
    let slow_tone = if s.slowest_ms <= 1000.0 / 30.0 + 0.5 {
        Tone::Green
    } else if s.slowest_ms <= 1000.0 / 20.0 {
        Tone::Yellow
    } else {
        Tone::Red
    };
    push(
        Id::Slowest,
        vec![
            label("Slowest frame "),
            run(
                format!("{:.1} ms", s.slowest_ms),
                slow_tone,
                BODY,
                Weight::Medium,
            ),
            body(
                if cause.is_empty() {
                    String::new()
                } else {
                    format!(" \u{2014} {cause}")
                },
                Tone::Secondary,
            ),
        ],
    );
    add_machine(&mut rows, machine, full);
    rows
}

fn add_machine(rows: &mut Rows, m: &Machine, full: bool) {
    if !full {
        return;
    }
    let parts: Vec<&str> = [m.chip.as_str(), m.model.as_str(), m.os.as_str()]
        .into_iter()
        .filter(|p| !p.is_empty())
        .collect();
    if parts.is_empty() {
        return;
    }
    rows.lines.push((
        Id::Machine,
        vec![run(
            parts.join(" \u{00B7} "),
            Tone::Tertiary,
            9.5,
            Weight::Regular,
        )],
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats() -> HudStats {
        let mut s = HudStats::zeroed();
        s.valid = 1;
        s.rendered_fps = 31.0;
        s.shown_fps = 62.0;
        s.frame_ms = 32.2;
        s.gpu_busy_pct = 80.0;
        s.slowest_ms = 52.3;
        s.fg_mode = 1;
        s.fg_factor = 1;
        s.slowest_cause[..9].copy_from_slice(b"shader tr");
        s
    }

    fn text(runs: &[Run]) -> String {
        runs.iter().map(|r| r.text.as_str()).collect()
    }

    #[test]
    fn frame_rate_lights_follow_the_thresholds() {
        assert_eq!(fps_tone(30.0), Tone::Green);
        assert_eq!(fps_tone(29.9), Tone::Yellow);
        assert_eq!(fps_tone(20.0), Tone::Yellow);
        assert_eq!(fps_tone(19.9), Tone::Red);
    }

    #[test]
    fn load_lights_follow_the_thresholds() {
        assert_eq!(load_tone(74.9), Tone::Green);
        assert_eq!(load_tone(75.0), Tone::Yellow);
        assert_eq!(load_tone(89.9), Tone::Yellow);
        assert_eq!(load_tone(90.0), Tone::Red);
    }

    #[test]
    fn the_full_view_has_every_line_and_the_minimal_view_three() {
        let sys = SysSample {
            cpu_percent: Some(40.0),
            cpu_cores: 4.8,
            ram_used_gb: 9.0,
            ram_total_gb: 36.0,
        };
        let m = Machine {
            chip: "Apple M5 Pro".into(),
            model: "Mac17,6".into(),
            os: "macOS 26.2".into(),
        };
        let s = stats();
        let full = build(Some(&s), &sys, &m, true);
        assert_eq!(full.lines.len(), LINES.len());
        let min = build(Some(&s), &sys, &m, false);
        let ids: Vec<Id> = min.lines.iter().map(|(i, _)| *i).collect();
        assert_eq!(ids, [Id::Low, Id::Gpu]);
    }

    #[test]
    fn the_slowest_line_names_the_cause_and_the_big_numbers_are_lit() {
        let sys = SysSample::default();
        let rows = build(Some(&stats()), &sys, &Machine::default(), true);
        let slow = rows.lines.iter().find(|(i, _)| *i == Id::Slowest).unwrap();
        assert!(text(&slow.1).contains("52.3 ms"));
        assert!(text(&slow.1).contains("\u{2014} shader tr"));
        assert_eq!(rows.big_left[0].tone, Tone::Green);
        assert_eq!(text(&rows.big_left[..2]), "31.0 fps");
        let fg = rows.lines.iter().find(|(i, _)| *i == Id::FrameGen).unwrap();
        assert!(text(&fg.1).contains("MVFG x2 on"), "{}", text(&fg.1));
    }

    #[test]
    fn without_frames_it_waits() {
        let rows = build(None, &SysSample::default(), &Machine::default(), true);
        assert!(text(&rows.big_left).contains("waiting for frames"));
    }
}
