//! Names the title functions behind a `MANGROVE_WAIT_SITES` log's sites.
//!
//! The log (see `crates/mangrove-hle/src/wait_sites.rs`) lists, per second, the
//! title code addresses (`module+0xrva`) that blocked, what on and for how
//! long. [`render`] takes the log and the title's own file (given at run
//! time, never stored here) and, for each of the longest sites, prints the
//! function that holds it (from the image's `.pdata`), the functions that
//! call that function directly, and the functions the run's own stack walk
//! found above it.

pub mod log;
pub mod pdata;

use std::collections::HashSet;
use std::fmt::Write as _;

use log::{Log, Site, split_site};
use pdata::Image;

/// What [`render`] prints.
pub struct Options {
    /// The module whose sites are named: the title's file name, lower case.
    pub module: String,
    /// How many sites.
    pub top: usize,
    /// How many callers per function.
    pub callers: usize,
}

fn function_word(img: &Image, rva: u32) -> String {
    match img.function_at(rva) {
        Some(f) if f.primary != f.begin => {
            format!(
                "fn +{:#x}..+{:#x} (part of fn +{:#x})",
                f.begin, f.end, f.primary
            )
        }
        Some(f) => format!("fn +{:#x}..+{:#x}", f.begin, f.end),
        None => "no function in the table".to_owned(),
    }
}

/// The report for `log` against `image`.
pub fn render(log: &Log, img: &Image, opts: &Options) -> String {
    let sites = log.by_site();
    let mine: Vec<&Site> = sites
        .iter()
        .filter(|s| split_site(&s.site).is_some_and(|(m, _)| m == opts.module))
        .collect();
    let skipped = sites.len() - mine.len();
    let top: Vec<&Site> = mine.iter().copied().take(opts.top).collect();
    // The heads of the functions at the sites: whom they are called by.
    let heads: HashSet<u32> = top
        .iter()
        .filter_map(|s| split_site(&s.site))
        .filter_map(|(_, rva)| img.function_at(rva))
        .map(|f| f.primary)
        .collect();
    let calls = img.direct_calls(&heads);
    let mut out = String::new();
    let frames = log.frames.max(1) as f64;
    let _ = writeln!(
        out,
        "{} seconds, {} frames, {:.1} ms waited in all ({:.1} ms a frame); {} sites of module {}{}",
        log.seconds,
        log.frames,
        log.wait_ms,
        log.wait_ms / frames,
        mine.len(),
        opts.module,
        if skipped > 0 {
            format!(", {skipped} more in other modules left out")
        } else {
            String::new()
        }
    );
    for (rank, s) in top.iter().enumerate() {
        let Some((_, rva)) = split_site(&s.site) else {
            continue;
        };
        let _ = writeln!(
            out,
            "#{} +{rva:#x}  {}  {:.1} ms ({:.2} ms a frame), {} waits, longest {:.1} ms",
            rank + 1,
            s.kind,
            s.total_ms,
            s.total_ms / frames,
            s.n,
            s.max_ms
        );
        let mut threads: Vec<_> = s.threads.iter().collect();
        threads.sort_by(|a, b| b.1.total_cmp(a.1).then(a.0.cmp(b.0)));
        let threads: Vec<String> = threads
            .iter()
            .take(4)
            .map(|(t, ms)| format!("{t} {ms:.1}"))
            .collect();
        let _ = writeln!(out, "    threads (ms): {}", threads.join(", "));
        let _ = writeln!(out, "    in {}", function_word(img, rva));
        if let Some(f) = img.function_at(rva)
            && let Some(sites) = calls.get(&f.primary)
        {
            let mut seen = HashSet::new();
            let mut shown = Vec::new();
            for &(site, jump) in sites {
                let from = img.function_at(site).map(|c| c.primary);
                if !seen.insert(from.unwrap_or(site)) {
                    continue;
                }
                shown.push(format!(
                    "+{site:#x} {} ({})",
                    if jump { "jmp" } else { "call" },
                    from.map_or("no function".to_owned(), |b| format!("fn +{b:#x}"))
                ));
            }
            let more = shown.len().saturating_sub(opts.callers);
            shown.truncate(opts.callers);
            let _ = writeln!(
                out,
                "    called directly from {} function(s): {}{}",
                seen.len(),
                shown.join("; "),
                if more > 0 {
                    format!("; {more} more")
                } else {
                    String::new()
                }
            );
        } else {
            let _ = writeln!(
                out,
                "    no direct call to it found (called through a pointer, or its head is unlisted)"
            );
        }
        let up: Vec<String> =
            s.up.iter()
                .filter_map(|w| split_site(w))
                .filter(|(m, _)| *m == opts.module)
                .map(|(_, r)| format!("+{r:#x} in {}", function_word(img, r)))
                .collect();
        if !up.is_empty() {
            let _ = writeln!(out, "    seen above it at run time: {}", up.join("; "));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_report_names_function_callers_and_run_time_frames() {
        let bytes = pdata::tests::image();
        let img = Image::parse(&bytes).unwrap();
        // A wait inside f2 (0x1012), called by f1 and by f1's cold part,
        // with f1's cold part seen above it; one in another module.
        let text = "\
INFO wait-sites sec=1 frames=4 waits=2 wait_ms=24.0 per_frame_ms=6.0 kinds=fence-event:6.0
INFO wait-site sec=1 rank=1 site=game.exe+0x1012 kind=fence-event thread=title-aaa n=2 total_ms=20.0 max_ms=15.0 per_frame_ms=5.0 up=game.exe+0x1104,game.exe+0x9999
INFO wait-site sec=1 rank=2 site=other.dll+0x10 kind=sleep thread=t n=1 total_ms=4.0 max_ms=4.0 per_frame_ms=1.0 up=-,-
";
        let out = render(
            &Log::parse(text),
            &img,
            &Options {
                module: "game.exe".into(),
                top: 5,
                callers: 5,
            },
        );
        assert!(
            out.contains("1 sites of module game.exe, 1 more in other modules left out"),
            "{out}"
        );
        assert!(
            out.contains(
                "#1 +0x1012  fence-event  20.0 ms (5.00 ms a frame), 2 waits, longest 15.0 ms"
            ),
            "{out}"
        );
        assert!(out.contains("threads (ms): title-aaa 20.0"), "{out}");
        assert!(out.contains("in fn +0x1010..+0x1020"), "{out}");
        // f1 calls f2 at 0x1000, its cold part at 0x1100: two call sites,
        // two functions (the cold part's head is f1, so one function).
        assert!(
            out.contains("called directly from 1 function(s): +0x1000 call (fn +0x1000)"),
            "{out}"
        );
        assert!(out.contains("seen above it at run time: +0x1104 in fn +0x1100..+0x1110 (part of fn +0x1000); +0x9999 in no function in the table"), "{out}");
    }

    #[test]
    fn a_function_without_a_direct_call_says_so() {
        let bytes = pdata::tests::image();
        let img = Image::parse(&bytes).unwrap();
        let text = "wait-site sec=1 rank=1 site=game.exe+0x1002 kind=sleep thread=t n=1 total_ms=2.0 max_ms=2.0 per_frame_ms=2.0 up=-,-\n";
        let out = render(
            &Log::parse(text),
            &img,
            &Options {
                module: "game.exe".into(),
                top: 5,
                callers: 5,
            },
        );
        assert!(out.contains("no direct call to it found"), "{out}");
    }
}
