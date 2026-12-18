//! The frame-rate arithmetic the window title and the native HUD share, so
//! both say the same numbers.
//!
//! Basis: a RENDERED frame is one the title presented. With frame generation
//! every rendered frame is followed by in-between ("generated") pictures
//! that go through the same swap chain, so a count of swap chain presents
//! is rendered plus generated. The headline fps and the ms a frame are per
//! RENDERED frame; "shown" is every picture the display got, generated ones
//! included. Anything per frame (GPU busy and waiting, percentiles) is per
//! rendered frame too: see [`per_real`].

/// The rates over one window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rates {
    /// Rendered frames a second.
    pub real_fps: f64,
    /// Milliseconds a rendered frame (the mean over the window).
    pub ms_per_real: f64,
    /// Pictures shown a second, generated ones included (equal to
    /// `real_fps` when none were generated).
    pub shown_fps: f64,
}

/// The rates of `real` rendered frames and `generated` in-between pictures
/// presented over `seconds`; `None` without a rendered frame or time.
pub fn rates(real: u64, generated: u64, seconds: f64) -> Option<Rates> {
    if real == 0 || seconds.is_nan() || seconds <= 0.0 {
        return None;
    }
    let real = real as f64;
    Some(Rates {
        real_fps: real / seconds,
        ms_per_real: seconds * 1000.0 / real,
        shown_fps: (real + generated as f64) / seconds,
    })
}

/// The rendered frames among `presents` swap chain presents of which
/// `generated` were in-between pictures.
pub fn real_of(presents: u64, generated: u64) -> u64 {
    presents.saturating_sub(generated)
}

/// `total` (a time or count over the window) per rendered frame; 0 with no
/// rendered frame.
pub fn per_real(total: f64, real: u64) -> f64 {
    if real == 0 { 0.0 } else { total / real as f64 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_generation_shown_is_rendered() {
        let r = rates(30, 0, 1.0).unwrap();
        assert_eq!((r.real_fps, r.shown_fps), (30.0, 30.0));
        assert!((r.ms_per_real - 1000.0 / 30.0).abs() < 1e-9);
    }

    #[test]
    fn with_generation_the_headline_is_rendered_and_shown_counts_both() {
        // The live example: 148.2 ms a rendered frame, one picture generated
        // for each: 6.75 rendered, 13.5 shown a second.
        let seconds = 10.0;
        let r = rates(67, 67, seconds).unwrap();
        assert!((r.real_fps - 6.7).abs() < 1e-9);
        assert!((r.shown_fps - 13.4).abs() < 1e-9);
        assert!((r.ms_per_real - 149.25).abs() < 0.01);
        // x1.5 (one generated picture for every second frame) too.
        let r = rates(20, 10, 1.0).unwrap();
        assert_eq!((r.real_fps, r.shown_fps), (20.0, 30.0));
    }

    #[test]
    fn generated_presents_are_not_rendered_frames() {
        // 132 swap chain presents of which 66 were generated.
        assert_eq!(real_of(132, 66), 66);
        assert_eq!(real_of(10, 20), 0);
        let real = real_of(132, 66);
        // 56.9 ms of GPU work a present is 113.8 ms a rendered frame.
        let per_present = 56.9;
        assert!((per_real(per_present * 132.0, real) - 113.8).abs() < 1e-9);
    }

    #[test]
    fn no_rendered_frame_or_no_time_gives_nothing() {
        assert_eq!(rates(0, 5, 1.0), None);
        assert_eq!(rates(5, 0, 0.0), None);
        assert_eq!(rates(5, 0, f64::NAN), None);
        assert_eq!(per_real(3.0, 0), 0.0);
    }
}
