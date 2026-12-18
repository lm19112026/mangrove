//! `TARPON_GAP_PROF=1` (env only, off by default, diagnostic): where a
//! landing's post-GPU work (`Host::finish_post_gpu`) spends its time, by
//! part, per frame. It sizes the span between the GPU seen done and the end
//! of the landing's post-GPU work, which the landing phases of
//! `TARPON_CRITPATH` show only as one block.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Whether the parts are timed.
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::switch::on("TARPON_GAP_PROF");
        if on {
            tracing::info!(
                "TARPON_GAP_PROF=1: a landing's post-GPU work timed by part, one line per report"
            );
        }
        on
    })
}

/// Parts of a landing's post-GPU work, in the order they run.
#[derive(Clone, Copy)]
pub(crate) enum Post {
    /// The slow-submission and device-removed checks.
    Checks,
    /// Which ranges go back (withholding checks), marked pages back, views
    /// made for what shaders read, atomics' counts.
    Marks,
    /// The in-place decisions and the declared ranges back.
    Ranges,
    /// Texture write-backs and the lists' after-work.
    Textures,
    /// Bottom-of-pipe writes.
    Writes,
    /// Retired objects and the messages.
    Retire,
}

const POSTS: usize = Post::Retire as usize + 1;
const NAMES: [&str; POSTS] = [
    "checks",
    "marks and views",
    "in-place decisions and ranges back",
    "texture backs and after-work",
    "bottom-of-pipe writes",
    "retire and messages",
];

/// Microseconds per part, and the landings timed (last).
static US: [AtomicU64; POSTS + 1] = [const { AtomicU64::new(0) }; POSTS + 1];

/// Times the parts of one landing's post-GPU work from where it is made.
pub(crate) struct Lap(Option<Instant>);

impl Lap {
    pub(crate) fn start() -> Self {
        Self(on().then(Instant::now))
    }

    /// The time since the last part (or the start) is `part`'s.
    pub(crate) fn part(&mut self, part: Post) {
        if let Some(last) = &mut self.0 {
            let now = Instant::now();
            US[part as usize].fetch_add(now.duration_since(*last).as_micros() as u64, Ordering::Relaxed);
            *last = now;
        }
    }

    /// The landing's work is done.
    pub(crate) fn done(self) {
        if self.0.is_some() {
            US[POSTS].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The report's line, per frame over `frames`; none with the switch off.
pub(crate) fn log(frames: f64) {
    if !on() {
        return;
    }
    let us = US.each_ref().map(|a| a.swap(0, Ordering::Relaxed));
    let frames = frames.max(f64::MIN_POSITIVE);
    let parts: Vec<String> = (0..POSTS)
        .map(|i| format!("{} {:.2}", NAMES[i], us[i] as f64 / 1e3 / frames))
        .collect();
    let total: u64 = us[..POSTS].iter().sum();
    tracing::info!(
        "TARPON_GAP_PROF: landings' post-GPU work per frame ({:.1} landings), {:.2} ms in all, ms: {}",
        us[POSTS] as f64 / frames,
        total as f64 / 1e3 / frames,
        parts.join(", ")
    );
}
