//! `cargo xtask bench-compare <dir>`: compares the A and B runs of
//! `tools/macos/bench-ab.sh`.
//!
//! Reads `<dir>/A<n>.json` and `<dir>/B<n>.json` (`MANGROVE_BENCH_OUT`
//! reports), prints each run's median frame time, each side's median, the
//! difference B - A and a bootstrap 95 % interval of it. An interval that
//! holds 0 means the runs cannot tell A from B.
//!
//! It also prints each run's draws a frame and warns when the two sides'
//! medians of them are more than [`SCENE_DRAWS_APART`] apart: frame time
//! follows the draws, and a side that is faster leaves a warm-up counted in
//! frames sooner, while the world is still streaming in at fewer draws, so
//! it measures a cheaper scene than the other side.

use std::path::Path;

use anyhow::{Context, Result};

/// How far apart (as a share) the sides' median draws a frame may be before
/// the comparison says they measured different scenes.
const SCENE_DRAWS_APART: f64 = 0.05;

/// What a report gives the comparison.
#[derive(Debug, Clone, PartialEq)]
struct Run {
    name: String,
    median: f64,
    p95: f64,
    frames: u64,
    /// The average draws a frame, if the report has them.
    draws: Option<f64>,
}

/// The number after `"key":` at or after `from` in `text`.
fn number_after(text: &str, from: usize, key: &str) -> Option<(f64, usize)> {
    let needle = format!("\"{key}\":");
    let at = from + text[from..].find(&needle)? + needle.len();
    let rest = text[at..].trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(rest.len());
    Some((rest[..end].parse().ok()?, at))
}

/// A report's run, `None` if the device was removed or the timings are unusable.
fn parse(name: &str, text: &str) -> Option<Run> {
    if text.contains("\"device_removed\": true") || text.contains("\"device_removed\":true") {
        return None;
    }
    let frames = number_after(text, 0, "world_frames")?.0 as u64;
    let ms = text.find("\"frame_ms\"")?;
    let median = number_after(text, ms, "median")?.0;
    let p95 = number_after(text, ms, "p95")?.0;
    if !median.is_finite() || median <= 0.0 || !p95.is_finite() || p95 <= 0.0 {
        return None;
    }
    let draws = text
        .find("\"draws\"")
        .and_then(|at| number_after(text, at, "avg"))
        .map(|(n, _)| n);
    Some(Run {
        name: name.to_owned(),
        median,
        p95,
        frames,
        draws,
    })
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

/// A small fixed-seed generator (xorshift64*): the same interval each run.
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as usize % n
    }
}

/// The bootstrap 95 % interval of median(B) - median(A).
fn interval(a: &[f64], b: &[f64], rounds: usize) -> (f64, f64) {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut pick =
        |v: &[f64]| -> Vec<f64> { (0..v.len()).map(|_| v[rng.below(v.len())]).collect() };
    let mut diffs: Vec<f64> = (0..rounds)
        .map(|_| median(&pick(b)) - median(&pick(a)))
        .collect();
    diffs.sort_by(f64::total_cmp);
    (diffs[rounds * 25 / 1000], diffs[rounds * 975 / 1000])
}

/// The runs of side `side` (`A` or `B`) in `dir`, in name order.
fn side(dir: &Path, side: char, expected_frames: Option<u64>) -> Result<Vec<Run>> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            name.strip_prefix(side)
                .and_then(|r| r.strip_suffix(".json"))
                .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        })
        .collect();
    paths.sort();
    let mut runs = Vec::new();
    for p in paths {
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("?")
            .to_owned();
        let text =
            std::fs::read_to_string(&p).with_context(|| format!("reading {}", p.display()))?;
        let Some(run) = parse(&name, &text) else {
            println!("  {name}: device removed or no usable frame times, left out");
            continue;
        };
        if let Some(expected) = expected_frames
            && run.frames != expected
        {
            let actual = run.frames;
            println!("  {name}: {actual} frames, expected {expected}, left out");
            continue;
        }
        runs.push(run);
    }
    Ok(runs)
}

pub fn run(dir: &Path, expected_frames: Option<u64>) -> Result<()> {
    if let Ok(sets) = std::fs::read_to_string(dir.join("sets.txt")) {
        println!("{}", sets.trim_end());
    }
    let (a, b) = (
        side(dir, 'A', expected_frames)?,
        side(dir, 'B', expected_frames)?,
    );
    for r in a.iter().chain(&b) {
        let draws = r
            .draws
            .map_or(String::new(), |d| format!(", {d:.0} draws/frame"));
        println!(
            "  {}: median {:7.1} ms, p95 {:7.1} ms, {} frames{draws}",
            r.name, r.median, r.p95, r.frames
        );
    }
    anyhow::ensure!(
        a.len() >= 2 && b.len() >= 2,
        "need at least two runs a side"
    );
    let (ma, mb): (Vec<f64>, Vec<f64>) = (
        a.iter().map(|r| r.median).collect(),
        b.iter().map(|r| r.median).collect(),
    );
    let (xa, xb) = (median(&ma), median(&mb));
    let (lo, hi) = interval(&ma, &mb, 10_000);
    println!(
        "A median {xa:.1} ms ({:.2} fps), B median {xb:.1} ms ({:.2} fps)",
        1000.0 / xa,
        1000.0 / xb
    );
    println!(
        "B - A {:+.1} ms ({:+.1} %), 95 % interval {lo:+.1} to {hi:+.1} ms",
        xb - xa,
        100.0 * (xb - xa) / xa
    );
    if lo <= 0.0 && 0.0 <= hi {
        println!("the interval holds 0: no difference these runs can show");
    }
    if let Some((da, db)) = scenes_apart(&a, &b) {
        println!(
            "warning: A and B measured different scenes ({da:.0} against {db:.0} draws/frame, more than {:.0} % \
             apart), so B - A is partly the scene: a longer --warmup, or MANGROVE_BENCH_WARM_DRAWS, measures the \
             settled scene on both sides",
            SCENE_DRAWS_APART * 100.0
        );
    }
    Ok(())
}

/// The sides' median draws a frame, when every run has them and they are
/// more than [`SCENE_DRAWS_APART`] apart.
fn scenes_apart(a: &[Run], b: &[Run]) -> Option<(f64, f64)> {
    let draws = |runs: &[Run]| -> Option<f64> {
        let d: Option<Vec<f64>> = runs.iter().map(|r| r.draws).collect();
        d.filter(|d| !d.is_empty()).map(|d| median(&d))
    };
    let (da, db) = (draws(a)?, draws(b)?);
    ((da - db).abs() > SCENE_DRAWS_APART * da.max(db)).then_some((da, db))
}

#[cfg(test)]
mod tests {
    use super::*;

    const REPORT: &str = "{\n  \"world_frames\": 300,\n  \"warmup_frames\": 120,\n  \"frame_ms\": {\n    \"avg\": 341.000,\n    \"median\": 338.500,\n    \"p95\": 390.250,\n    \"p99\": 410.000\n  },\n  \"draws\": {\n    \"avg\": 6800.000\n  },\n  \"device_removed\": false\n}\n";

    #[test]
    fn reads_the_benchmark_report() {
        let r = parse("A1.json", REPORT).unwrap();
        assert_eq!(
            (r.median, r.p95, r.frames, r.draws),
            (338.5, 390.25, 300, Some(6800.0))
        );
        let older = REPORT.replace("  \"draws\": {\n    \"avg\": 6800.000\n  },\n", "");
        assert_eq!(parse("A3.json", &older).unwrap().draws, None);
        let gone = REPORT.replace("\"device_removed\": false", "\"device_removed\": true");
        assert_eq!(parse("A2.json", &gone), None);
    }

    #[test]
    fn leaves_out_unusable_frame_times() {
        for (median, p95) in [
            ("0.000", "0.000"),
            ("-1", "390.250"),
            ("1e999", "390.250"),
            ("338.500", "0.000"),
            ("338.500", "1e999"),
        ] {
            let report = REPORT.replace("338.500", median).replace("390.250", p95);
            assert_eq!(parse("A1.json", &report), None, "{median} ms, p95 {p95}");
        }
    }

    #[test]
    fn the_interval_tells_a_clear_change_from_noise() {
        let (a, b) = ([343.0, 346.0, 349.0], [304.0, 308.0, 312.0]);
        let (lo, hi) = interval(&a, &b, 10_000);
        assert!(hi < 0.0, "{lo} {hi}");
        let (lo, hi) = interval(&[340.0, 300.0, 380.0], &[330.0, 370.0, 310.0], 10_000);
        assert!(lo <= 0.0 && 0.0 <= hi, "{lo} {hi}");
        assert_eq!(median(&[3.0, 1.0, 2.0, 4.0]), 2.5);
    }

    #[test]
    fn sides_that_drew_different_scenes_are_told_apart() {
        let run = |draws| Run {
            name: String::new(),
            median: 300.0,
            p95: 320.0,
            frames: 250,
            draws,
        };
        // The 28 November runs on an M5 Pro: the faster side measured the
        // world still streaming in (3164 draws a frame against 4362).
        assert_eq!(
            scenes_apart(
                &[run(Some(4362.0)), run(Some(4371.0))],
                &[run(Some(3164.0)), run(Some(3200.0))]
            ),
            Some((4366.5, 3182.0))
        );
        assert_eq!(
            scenes_apart(
                &[run(Some(4938.0)), run(Some(4948.0))],
                &[run(Some(4970.0)), run(Some(4920.0))]
            ),
            None
        );
        assert_eq!(
            scenes_apart(&[run(None), run(Some(4000.0))], &[run(Some(3000.0))]),
            None
        );
    }

    #[test]
    fn compares_a_folder_of_reports() {
        let dir = std::env::temp_dir().join(format!("xtask-bench-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (name, m, frames) in [
            ("A1", 343.0, 300),
            ("A2", 346.0, 300),
            ("A3", 12.0, 30),
            ("B1", 304.0, 300),
            ("B2", 308.0, 300),
            ("B3", 500.0, 450),
            ("warm", 500.0, 300),
        ] {
            std::fs::write(
                dir.join(format!("{name}.json")),
                REPORT.replace("338.500", &m.to_string()).replace(
                    "\"world_frames\": 300",
                    &format!("\"world_frames\": {frames}"),
                ),
            )
            .unwrap();
        }
        let a = side(&dir, 'A', Some(300)).unwrap();
        assert_eq!(
            a.iter().map(|r| r.median).collect::<Vec<_>>(),
            [343.0, 346.0]
        );
        let b = side(&dir, 'B', Some(300)).unwrap();
        assert_eq!(
            b.iter().map(|r| r.median).collect::<Vec<_>>(),
            [304.0, 308.0]
        );
        assert_eq!(side(&dir, 'A', None).unwrap().len(), 3);
        assert!(run(&dir, Some(300)).is_ok());
        std::fs::remove_file(dir.join("A2.json")).unwrap();
        assert!(run(&dir, Some(300)).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
