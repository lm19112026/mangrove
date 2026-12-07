//! The visible window caption: the title's text followed by our statistics.
//!
//! In the world they are the frame rate (`13 fps 79.0 ms/frame 4816
//! draws/frame`), with the pictures shown a second when frame generation
//! made some (`13 fps (26 fps with frame generation) ...`; off with
//! `MANGROVE_TITLE_FG_FPS=0`). While the title loads, the window is black
//! and presents few frames or none, so its caption says what has been
//! loaded instead (`loading: 1,789 shaders new, 1,948 from cache, 1,984
//! pipelines, 0 frames shown`; off with `MANGROVE_LOAD_TITLE=0`). A frame
//! rate updates the caption only when a frame is presented, so with the
//! loading status on, a timer of ours keeps the caption, every half
//! second ([`start`]).

use std::time::Duration;

const SEPARATOR: &str = " | Mangrove ";

/// The draws a frame under which the title counts as loading. A frame of
/// Grand Theft Auto VI's world draws over 4,000.
const WORLD_DRAWS: f64 = 1000.0;

/// How long without a presented frame counts as loading.
const PRESENT_GAP: Duration = Duration::from_secs(1);

/// What the caption shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Switches {
    /// What the title has loaded, while it loads (`MANGROVE_LOAD_TITLE`, on
    /// unless `0`).
    pub load_status: bool,
    /// The pictures shown a second with frame generation's
    /// (`MANGROVE_TITLE_FG_FPS`, on unless `0`).
    pub fg_fps: bool,
}

impl Switches {
    /// As the environment sets them, `fg_fps` as the in-game menu has it now
    /// (the registry starts from the same variable).
    #[cfg(windows)]
    pub(crate) fn get() -> Switches {
        static LOAD_STATUS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        Switches {
            load_status: *LOAD_STATUS
                .get_or_init(|| crate::switch::on_by_default("MANGROVE_LOAD_TITLE")),
            fg_fps: mangrove_core::overlay::registry()
                .get_bool(mangrove_core::overlay::Id::TitleFgFps),
        }
    }
}

/// The frames presented over the last second or so.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Rates {
    pub fps: f64,
    pub ms: f64,
    pub draws: f64,
    /// The pictures shown a second, frame generation's in-between ones
    /// included; `None` when it showed none.
    pub shown_fps: Option<f64>,
}

/// What the title has loaded since the start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Progress {
    /// Shaders translated, and found translated in the shader cache.
    pub shaders_new: u64,
    pub shaders_cached: u64,
    /// Host pipelines made or loaded from the pipeline library.
    pub pipelines: u64,
    /// Frames presented.
    pub frames: u64,
}

/// The statistics after the title's text: what has been loaded while the
/// title loads (if `switches` show it), followed by the frame rate once
/// there is one, else the frame rate; `None` before a frame rate.
pub(crate) fn stats(
    switches: Switches,
    rates: Option<&Rates>,
    since_present: Option<Duration>,
    progress: &Progress,
) -> Option<String> {
    if switches.load_status && loading(rates, since_present) {
        let loaded = loading_text(progress);
        return Some(match rates {
            // The frame rate stays in view while loading and in hitches.
            Some(rates) => format!("{loaded}; {}", world_text(rates, switches.fg_fps)),
            None => loaded,
        });
    }
    rates.map(|rates| world_text(rates, switches.fg_fps))
}

/// Whether the title is loading: no frame rate yet, under [`WORLD_DRAWS`]
/// draws a frame, or no frame presented in the last second. The last also
/// holds for a frame rate under one a second: otherwise each present of a
/// slow loading screen would show the frame rate for a moment.
pub(crate) fn loading(rates: Option<&Rates>, since_present: Option<Duration>) -> bool {
    match (rates, since_present) {
        (Some(rates), Some(since)) => {
            rates.draws < WORLD_DRAWS || rates.fps < 1.0 || since > PRESENT_GAP
        }
        _ => true,
    }
}

/// `13 fps 79.0 ms/frame 4816 draws/frame`, or with the pictures shown
/// with frame generation's when it made some and `fg_fps` is on:
/// `13 fps (26 fps with frame generation) 79.0 ms/frame 4816 draws/frame`.
pub(crate) fn world_text(rates: &Rates, fg_fps: bool) -> String {
    let Rates {
        fps,
        ms,
        draws,
        shown_fps,
    } = *rates;
    match shown_fps.filter(|_| fg_fps) {
        Some(shown) => format!(
            "{fps:.0} fps ({shown:.0} fps with frame generation) {ms:.1} ms/frame {draws:.0} draws/frame"
        ),
        None => format!("{fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame"),
    }
}

/// `loading: 1,789 shaders new, 1,948 from cache, 1,984 pipelines, 0
/// frames shown`.
fn loading_text(progress: &Progress) -> String {
    format!(
        "loading: {} shaders new, {} from cache, {} pipelines, {} frames shown",
        grouped(progress.shaders_new),
        grouped(progress.shaders_cached),
        grouped(progress.pipelines),
        grouped(progress.frames),
    )
}

/// `n` with its thousands apart: `1,984`.
fn grouped(n: u64) -> String {
    let digits = n.to_string();
    let mut text = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

/// Replaces the suffix left by an earlier presenter. A replacement swap
/// chain reads the visible caption, which already contains that suffix.
pub(crate) fn with_stats(caption: &[u16], stats: &str) -> Vec<u16> {
    let separator: Vec<u16> = SEPARATOR.encode_utf16().collect();
    let base_len = caption
        .windows(separator.len())
        .enumerate()
        .rev()
        .find(|(at, part)| {
            **part == separator[..] && looks_like_stats(&caption[*at + separator.len()..])
        })
        .map_or(caption.len(), |(at, _)| at);
    caption[..base_len]
        .iter()
        .copied()
        .chain(separator)
        .chain(stats.encode_utf16())
        .collect()
}

/// The statistics' shapes, a number written `#`.
const SHAPES: [&str; 5] = [
    "# fps # ms/frame # draws/frame",
    "# fps (# fps with frame generation) # ms/frame # draws/frame",
    "loading: # shaders new, # from cache, # pipelines, # frames shown",
    "loading: # shaders new, # from cache, # pipelines, # frames shown; # fps # ms/frame # draws/frame",
    "loading: # shaders new, # from cache, # pipelines, # frames shown; # fps (# fps with frame generation) # ms/frame # draws/frame",
];

/// Whether `text` has the exact shape of statistics we append. The
/// separator alone is not enough: a title's own caption may contain
/// ` | Mangrove `.
fn looks_like_stats(text: &[u16]) -> bool {
    let Ok(text) = String::from_utf16(text) else {
        return false;
    };
    let shape: Vec<String> = text
        .split_whitespace()
        .map(|word| {
            let number = word.trim_start_matches('(').trim_end_matches([',', ')']);
            let is_number = number.bytes().any(|b| b.is_ascii_digit())
                && number
                    .bytes()
                    .all(|b| b.is_ascii_digit() || b == b',' || b == b'.');
            if is_number {
                word.replacen(number, "#", 1)
            } else {
                word.to_owned()
            }
        })
        .collect();
    SHAPES
        .iter()
        .any(|known| known.split(' ').eq(shape.iter().map(String::as_str)))
}

#[cfg(windows)]
pub(crate) use live::{presented, publish, start};

/// The caption of the window presented to, kept by a timer of ours.
#[cfg(windows)]
mod live {
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
    use std::sync::{Mutex, Once, OnceLock};
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::HWND;
    use windows::Win32::UI::WindowsAndMessaging::{InternalGetWindowText, SetWindowTextW};
    use windows::core::PCWSTR;

    use super::{Progress, Rates, Switches, stats, with_stats};

    /// How often the timer looks: the caption changes at most this often.
    const TICK: Duration = Duration::from_millis(500);

    /// Frames presented since the start.
    static PRESENTED: AtomicU64 = AtomicU64::new(0);
    /// When the last was, in nanoseconds after [`epoch`] (0: none yet).
    static LAST_PRESENT: AtomicU64 = AtomicU64::new(0);
    /// The window the last was presented to (0: none yet).
    static WINDOW: AtomicUsize = AtomicUsize::new(0);
    /// The frame rate over the last second, as presenting measured it.
    static RATES: Mutex<Option<Rates>> = Mutex::new(None);
    /// Whether the timer runs.
    static RUNNING: AtomicBool = AtomicBool::new(false);

    fn epoch() -> Instant {
        static EPOCH: OnceLock<Instant> = OnceLock::new();
        *EPOCH.get_or_init(Instant::now)
    }

    /// A frame was presented to `hwnd`.
    pub(crate) fn presented(hwnd: HWND) {
        PRESENTED.fetch_add(1, Relaxed);
        LAST_PRESENT.store((epoch().elapsed().as_nanos() as u64).max(1), Relaxed);
        WINDOW.store(hwnd.0 as usize, Relaxed);
    }

    /// Hands the frame rate over the last second to the timer, which shows
    /// it in the world. `false` when no timer runs: the caller shows it.
    pub(crate) fn publish(rates: Rates) -> bool {
        if !RUNNING.load(Relaxed) {
            return false;
        }
        *RATES.lock().unwrap_or_else(|e| e.into_inner()) = Some(rates);
        true
    }

    /// Starts the timer, with the loading status on (`MANGROVE_LOAD_TITLE`).
    /// Until a frame is presented, it shows the caption of `window()`'s
    /// window (the one presenting would pick).
    pub(crate) fn start(window: fn() -> Option<HWND>) {
        static START: Once = Once::new();
        if !Switches::get().load_status {
            return;
        }
        START.call_once(|| {
            epoch();
            let timer = std::thread::Builder::new()
                .name("mangrove-load-title".into())
                .spawn(move || {
                    loop {
                        std::thread::sleep(TICK);
                        tick(window);
                    }
                });
            match timer {
                Ok(_) => RUNNING.store(true, Relaxed),
                Err(e) => tracing::warn!(error = %e, "no loading status in the window caption"),
            }
        });
    }

    fn tick(window: fn() -> Option<HWND>) {
        let hwnd = match WINDOW.load(Relaxed) {
            0 => window(),
            hwnd => Some(HWND(hwnd as *mut _)),
        };
        let Some(hwnd) = hwnd else { return };
        let last = LAST_PRESENT.load(Relaxed);
        let since_present =
            (last != 0).then(|| epoch().elapsed().saturating_sub(Duration::from_nanos(last)));
        let rates = *RATES.lock().unwrap_or_else(|e| e.into_inner());
        let (shaders_cached, shaders_new) = crate::shader_cache::counts();
        let (made, loaded) = crate::pipeline::pipeline_counts();
        let progress = Progress {
            shaders_new,
            shaders_cached,
            pipelines: made + loaded,
            frames: PRESENTED.load(Relaxed),
        };
        if let Some(text) = stats(Switches::get(), rates.as_ref(), since_present, &progress) {
            show(hwnd, &text);
        }
    }

    /// Puts `stats` after the window's own text, unless it is there.
    fn show(hwnd: HWND, stats: &str) {
        // The window's text, read without a message.
        let mut caption = vec![0u16; 512];
        // SAFETY: a window handle and a buffer of that length.
        let n = unsafe { InternalGetWindowText(hwnd, &mut caption) };
        caption.truncate(n.max(0) as usize);
        let mut text = with_stats(&caption, stats);
        if text == caption {
            return;
        }
        text.push(0);
        // Waits for the window's thread: ours, or a thread of ours that
        // only reads its messages (the stand-in for the title's window).
        // SAFETY: a window handle and a NUL-terminated text.
        let _ = unsafe { SetWindowTextW(hwnd, PCWSTR(text.as_ptr())) };
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::{Progress, Rates, Switches, grouped, loading, stats, with_stats, world_text};

    fn text(wide: &[u16]) -> String {
        String::from_utf16_lossy(wide)
    }

    const WORLD: Rates = Rates {
        fps: 13.0,
        ms: 79.0,
        draws: 4816.0,
        shown_fps: None,
    };
    const GENERATING: Rates = Rates {
        shown_fps: Some(26.0),
        ..WORLD
    };
    const PROGRESS: Progress = Progress {
        shaders_new: 1789,
        shaders_cached: 1948,
        pipelines: 1984,
        frames: 0,
    };
    const LOADING: &str =
        "loading: 1,789 shaders new, 1,948 from cache, 1,984 pipelines, 0 frames shown";
    const JUST: Option<Duration> = Some(Duration::from_millis(200));

    #[test]
    fn statistics_replace_the_previous_suffix_and_preserve_the_base_title() {
        let base = "Synthetic base | Mangrove base | window";
        let mut caption: Vec<u16> = base.encode_utf16().collect();

        caption = with_stats(&caption, "0 fps 2973.1 ms/frame 4456 draws/frame");
        assert_eq!(
            text(&caption),
            "Synthetic base | Mangrove base | window | Mangrove 0 fps 2973.1 ms/frame 4456 draws/frame"
        );

        // A replacement presenter reads the caption left by the previous one.
        caption = with_stats(&caption, "1 fps 1425.4 ms/frame 4715 draws/frame");
        assert_eq!(
            text(&caption),
            "Synthetic base | Mangrove base | window | Mangrove 1 fps 1425.4 ms/frame 4715 draws/frame"
        );
    }

    #[test]
    fn each_kind_of_statistics_replaces_the_others() {
        let base = "Americas | Mangrove base";
        let mut caption: Vec<u16> = base.encode_utf16().collect();
        for stats in [
            LOADING.to_owned(),
            format!("{LOADING}; {}", world_text(&GENERATING, true)),
            world_text(&GENERATING, true),
            format!("{LOADING}; {}", world_text(&WORLD, true)),
            world_text(&WORLD, true),
            LOADING.to_owned(),
        ] {
            caption = with_stats(&caption, &stats);
            assert_eq!(text(&caption), format!("{base} | Mangrove {stats}"));
        }
    }

    #[test]
    fn the_world_shows_frame_generation_while_it_makes_pictures_unless_switched_off() {
        let on = Switches {
            load_status: true,
            fg_fps: true,
        };
        let fg_off = Switches {
            fg_fps: false,
            ..on
        };
        let all_off = Switches {
            load_status: false,
            fg_fps: false,
        };
        let load_off = Switches {
            load_status: false,
            ..on
        };
        let world =
            |switches: Switches, rates: &Rates| stats(switches, Some(rates), JUST, &PROGRESS);
        let plain = "13 fps 79.0 ms/frame 4816 draws/frame";
        let generating = "13 fps (26 fps with frame generation) 79.0 ms/frame 4816 draws/frame";
        for switches in [on, load_off] {
            assert_eq!(world(switches, &GENERATING).as_deref(), Some(generating));
            assert_eq!(world(switches, &WORLD).as_deref(), Some(plain));
        }
        for switches in [fg_off, all_off] {
            assert_eq!(world(switches, &GENERATING).as_deref(), Some(plain));
            assert_eq!(world(switches, &WORLD).as_deref(), Some(plain));
        }

        // Loading: the status with it on, followed by the frame rate once
        // there is one (frame generation's part as its switch says); the
        // last frame rate, if any, with it off.
        let slow = Rates {
            draws: 300.0,
            ..GENERATING
        };
        for switches in [on, fg_off] {
            assert_eq!(
                stats(switches, None, None, &PROGRESS).as_deref(),
                Some(LOADING)
            );
        }
        assert_eq!(
            stats(on, Some(&slow), JUST, &PROGRESS),
            Some(format!(
                "{LOADING}; 13 fps (26 fps with frame generation) 79.0 ms/frame 300 draws/frame"
            ))
        );
        assert_eq!(
            stats(fg_off, Some(&slow), JUST, &PROGRESS),
            Some(format!("{LOADING}; 13 fps 79.0 ms/frame 300 draws/frame"))
        );
        for switches in [load_off, all_off] {
            assert_eq!(stats(switches, None, None, &PROGRESS), None);
        }
        assert_eq!(
            stats(load_off, Some(&slow), JUST, &PROGRESS).as_deref(),
            Some("13 fps (26 fps with frame generation) 79.0 ms/frame 300 draws/frame")
        );
        assert_eq!(
            stats(all_off, Some(&slow), JUST, &PROGRESS).as_deref(),
            Some("13 fps 79.0 ms/frame 300 draws/frame")
        );
    }

    #[test]
    fn loading_until_world_frames_come_every_second() {
        let rates = |fps: f64, draws: f64| Rates {
            fps,
            ms: 1000.0 / fps,
            draws,
            shown_fps: None,
        };
        let after = |ms| Some(Duration::from_millis(ms));
        // Nothing presented yet.
        assert!(loading(None, None));
        assert!(loading(Some(&WORLD), None));
        // A loading screen's few draws.
        assert!(loading(Some(&rates(13.0, 999.0)), JUST));
        // The world, and a world frame late by more than a second.
        assert!(!loading(Some(&WORLD), JUST));
        assert!(!loading(Some(&rates(1.0, 1000.0)), after(1000)));
        assert!(loading(Some(&WORLD), after(1001)));
        // Fewer frames than seconds.
        assert!(loading(Some(&rates(0.3, 4456.0)), JUST));
    }

    #[test]
    fn loading_counts_have_their_thousands_apart() {
        let progress = Progress {
            shaders_new: 1_234_567,
            shaders_cached: 1000,
            pipelines: 999,
            frames: 12,
        };
        let on = Switches {
            load_status: true,
            fg_fps: true,
        };
        assert_eq!(
            stats(on, None, None, &progress).as_deref(),
            Some(
                "loading: 1,234,567 shaders new, 1,000 from cache, 999 pipelines, 12 frames shown"
            )
        );
        assert_eq!(
            [0, 7, 999, 1000, 65_536, 100_000].map(grouped),
            ["0", "7", "999", "1,000", "65,536", "100,000"]
        );
    }
}
