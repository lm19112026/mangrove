//! Reads the lines `MANGROVE_WAIT_SITES` logs (`crates/mangrove-hle/src/wait_sites.rs`):
//! `wait-site` rows by second, and the `wait-sites` summary of each second.

use std::collections::BTreeMap;

/// One `wait-site` line.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub site: String,
    pub kind: String,
    pub thread: String,
    pub n: u64,
    pub total_ms: f64,
    pub max_ms: f64,
    pub up: Vec<String>,
}

/// What the log says, summed over every second in it.
#[derive(Debug, Default)]
pub struct Log {
    pub rows: Vec<Row>,
    pub seconds: u64,
    pub frames: u64,
    pub wait_ms: f64,
}

/// The `key=value` words after `marker` in `line`.
fn words<'a>(line: &'a str, marker: &str) -> Option<BTreeMap<&'a str, &'a str>> {
    let rest = &line[line.find(marker)? + marker.len()..];
    Some(
        rest.split_whitespace()
            .filter_map(|w| w.split_once('='))
            .collect(),
    )
}

impl Log {
    pub fn parse(text: &str) -> Log {
        let mut log = Log::default();
        for line in text.lines() {
            // "wait-site " (a row) is not a prefix of "wait-sites " (a summary).
            if let Some(w) = words(line, "wait-site ") {
                let (Some(site), Some(kind)) = (w.get("site"), w.get("kind")) else {
                    continue;
                };
                let num = |k: &str| w.get(k).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
                log.rows.push(Row {
                    site: (*site).to_owned(),
                    kind: (*kind).to_owned(),
                    thread: w.get("thread").copied().unwrap_or("-").to_owned(),
                    n: num("n") as u64,
                    total_ms: num("total_ms"),
                    max_ms: num("max_ms"),
                    up: w
                        .get("up")
                        .map(|u| {
                            u.split(',')
                                .filter(|a| *a != "-")
                                .map(str::to_owned)
                                .collect()
                        })
                        .unwrap_or_default(),
                });
            } else if let Some(w) = words(line, "wait-sites ") {
                let num = |k: &str| w.get(k).and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.0);
                log.seconds += 1;
                log.frames += num("frames") as u64;
                log.wait_ms += num("wait_ms");
            }
        }
        log
    }

    /// The rows summed by (site, kind), longest total first.
    pub fn by_site(&self) -> Vec<Site> {
        let mut map: BTreeMap<(String, String), Site> = BTreeMap::new();
        for r in &self.rows {
            let s = map
                .entry((r.site.clone(), r.kind.clone()))
                .or_insert_with(|| Site {
                    site: r.site.clone(),
                    kind: r.kind.clone(),
                    n: 0,
                    total_ms: 0.0,
                    max_ms: 0.0,
                    threads: BTreeMap::new(),
                    up: r.up.clone(),
                });
            s.n += r.n;
            s.total_ms += r.total_ms;
            s.max_ms = s.max_ms.max(r.max_ms);
            *s.threads.entry(r.thread.clone()).or_default() += r.total_ms;
        }
        let mut out: Vec<Site> = map.into_values().collect();
        out.sort_by(|a, b| b.total_ms.total_cmp(&a.total_ms).then(a.site.cmp(&b.site)));
        out
    }
}

#[derive(Clone, Debug)]
pub struct Site {
    pub site: String,
    pub kind: String,
    pub n: u64,
    pub total_ms: f64,
    pub max_ms: f64,
    /// Total wait by thread name.
    pub threads: BTreeMap<String, f64>,
    /// The title frames above the site, as the first row had them.
    pub up: Vec<String>,
}

/// An address word `module+0xrva` as its module (lower case) and RVA.
pub fn split_site(word: &str) -> Option<(String, u32)> {
    let (module, rva) = word.rsplit_once("+0x")?;
    Some((
        module.to_ascii_lowercase(),
        u32::from_str_radix(rva, 16).ok()?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lines as `wait_sites::Window::report` writes them, behind a logger's
    /// prefix.
    pub const SAMPLE: &str = "\
2026-12-08T10:00:01Z  INFO mangrove_hle::wait_sites: wait-sites sec=1 frames=2 waits=4 wait_ms=34.0 per_frame_ms=17.0 kinds=fence-event:15.5,sleep:1.5
2026-12-08T10:00:01Z  INFO mangrove_hle::wait_sites: wait-site sec=1 rank=1 site=game.exe+0x1234 kind=fence-event thread=title-aaa n=2 total_ms=30.0 max_ms=20.0 per_frame_ms=15.0 up=game.exe+0x2222,game.exe+0x3333
2026-12-08T10:00:01Z  INFO mangrove_hle::wait_sites: wait-site sec=1 rank=2 site=game.exe+0x5000 kind=sleep thread=render_worker n=1 total_ms=3.0 max_ms=3.0 per_frame_ms=1.5 up=-,-
unrelated line wait-site without words
2026-12-08T10:00:02Z  INFO mangrove_hle::wait_sites: wait-sites sec=2 frames=3 waits=1 wait_ms=10.0 per_frame_ms=3.3 kinds=fence-event:3.3
2026-12-08T10:00:02Z  INFO mangrove_hle::wait_sites: wait-site sec=2 rank=1 site=game.exe+0x1234 kind=fence-event thread=title-bbb n=1 total_ms=10.0 max_ms=10.0 per_frame_ms=3.3 up=-,-
";

    #[test]
    fn rows_and_summaries_are_read_through_a_log_prefix() {
        let log = Log::parse(SAMPLE);
        assert_eq!(log.seconds, 2);
        assert_eq!(log.frames, 5);
        assert!((log.wait_ms - 44.0).abs() < 1e-9);
        assert_eq!(log.rows.len(), 3);
        assert_eq!(log.rows[0].up, vec!["game.exe+0x2222", "game.exe+0x3333"]);
        assert!(log.rows[1].up.is_empty());
    }

    #[test]
    fn a_site_is_summed_over_seconds_and_threads() {
        let sites = Log::parse(SAMPLE).by_site();
        assert_eq!(sites.len(), 2);
        assert_eq!(sites[0].site, "game.exe+0x1234");
        assert_eq!(sites[0].n, 3);
        assert!((sites[0].total_ms - 40.0).abs() < 1e-9);
        assert!((sites[0].max_ms - 20.0).abs() < 1e-9);
        assert_eq!(sites[0].threads.len(), 2);
        // The first row's callers stay.
        assert_eq!(sites[0].up.len(), 2);
    }

    #[test]
    fn a_site_word_splits_into_module_and_rva() {
        assert_eq!(
            split_site("Game.EXE+0x1a2b"),
            Some(("game.exe".to_owned(), 0x1a2b))
        );
        assert_eq!(split_site("0x7ff600001234"), None);
        assert_eq!(split_site("-"), None);
    }
}
