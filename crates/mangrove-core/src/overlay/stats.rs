//! The frame statistics behind the HUD: averages and the 1 % low over a time
//! window, the frame-time graph's buffer, and the per-window rates.

use std::collections::VecDeque;

/// Frames the graph shows.
pub const GRAPH_FRAMES: usize = 240;

/// The frame time the graph's target line marks: 30 frames a second.
pub const TARGET_MS: f32 = 1000.0 / 30.0;

/// Frame times (milliseconds between two frames the title rendered) over the
/// last `window` seconds, plus the last [`GRAPH_FRAMES`] of them.
#[derive(Debug, Clone)]
pub struct FrameStats {
    window_ms: f64,
    /// (end time in ms since the start, duration in ms), oldest first.
    frames: VecDeque<(f64, f32)>,
    graph: VecDeque<f32>,
}

/// A frame rate summary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Summary {
    /// Frames in the window.
    pub frames: usize,
    /// Frames a second: the frames over the time they took.
    pub average_fps: f64,
    /// Frames a second of the slowest 1 % of the frames (at least one): the
    /// mean frame time of that slice, as a rate.
    pub low_fps: f64,
    /// The slowest frame in the window.
    pub worst_ms: f32,
}

impl FrameStats {
    pub fn new(window_secs: f64) -> Self {
        Self {
            window_ms: window_secs * 1000.0,
            frames: VecDeque::new(),
            graph: VecDeque::with_capacity(GRAPH_FRAMES),
        }
    }

    /// A frame ended at `now_ms` after taking `ms`. Frames older than the
    /// window leave.
    pub fn push(&mut self, now_ms: f64, ms: f32) {
        if !ms.is_finite() || ms <= 0.0 {
            return;
        }
        self.frames.push_back((now_ms, ms));
        while self
            .frames
            .front()
            .is_some_and(|&(end, _)| end < now_ms - self.window_ms)
        {
            self.frames.pop_front();
        }
        if self.graph.len() == GRAPH_FRAMES {
            self.graph.pop_front();
        }
        self.graph.push_back(ms);
    }

    /// Forgets everything (the HUD was switched off for a while).
    pub fn clear(&mut self) {
        self.frames.clear();
        self.graph.clear();
    }

    /// The last frame times, oldest first, at most [`GRAPH_FRAMES`].
    pub fn graph(&self) -> impl ExactSizeIterator<Item = f32> + '_ {
        self.graph.iter().copied()
    }

    /// The last frame's time.
    pub fn last_ms(&self) -> Option<f32> {
        self.graph.back().copied()
    }

    /// `None` until a frame is in the window.
    pub fn summary(&self) -> Option<Summary> {
        if self.frames.is_empty() {
            return None;
        }
        let total: f64 = self.frames.iter().map(|&(_, ms)| f64::from(ms)).sum();
        let mut times: Vec<f32> = self.frames.iter().map(|&(_, ms)| ms).collect();
        times.sort_unstable_by(|a, b| b.total_cmp(a));
        let slice = times.len().div_ceil(100).max(1);
        let low_mean = times[..slice].iter().map(|&m| f64::from(m)).sum::<f64>() / slice as f64;
        Some(Summary {
            frames: times.len(),
            average_fps: times.len() as f64 * 1000.0 / total,
            low_fps: 1000.0 / low_mean,
            worst_ms: times[0],
        })
    }
}

/// Counters read at one moment (cumulative since the start).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Counters {
    /// Seconds since the start.
    pub seconds: f64,
    /// Frames the title rendered (presented as its own).
    pub rendered: u64,
    /// In-between pictures frame generation presented.
    pub generated: u64,
    /// Time the host spent preparing submissions, microseconds.
    pub prepare_us: u64,
    /// Time submissions took from the end of preparing to their fence,
    /// microseconds.
    pub gpu_us: u64,
}

/// What happened between two [`Counters`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rates {
    pub rendered_fps: f64,
    /// Pictures shown a second, generated ones included.
    pub shown_fps: f64,
    /// Per rendered frame, milliseconds.
    pub frame_ms: f64,
    pub prepare_ms: f64,
    pub gpu_ms: f64,
    /// What the other two leave of the frame: negative only when the two
    /// overlap the frame's time (they are summed over submissions).
    pub rest_ms: f64,
    /// Generated pictures to each rendered frame.
    pub generated_per_frame: f64,
}

impl Rates {
    /// `None` when no frame was rendered or no time passed.
    pub fn between(a: &Counters, b: &Counters) -> Option<Rates> {
        let seconds = b.seconds - a.seconds;
        let frames = b.rendered.checked_sub(a.rendered)? as f64;
        if frames <= 0.0 || seconds <= 0.0 {
            return None;
        }
        let generated = b.generated.saturating_sub(a.generated) as f64;
        let per = |us: u64| us as f64 / 1000.0 / frames;
        let frame_ms = seconds * 1000.0 / frames;
        let prepare_ms = per(b.prepare_us.saturating_sub(a.prepare_us));
        let gpu_ms = per(b.gpu_us.saturating_sub(a.gpu_us));
        Some(Rates {
            rendered_fps: frames / seconds,
            shown_fps: (frames + generated) / seconds,
            frame_ms,
            prepare_ms,
            gpu_ms,
            rest_ms: frame_ms - prepare_ms - gpu_ms,
            generated_per_frame: generated / frames,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(stats: &mut FrameStats, times: &[f32]) {
        let mut now = 0.0;
        for &ms in times {
            now += f64::from(ms);
            stats.push(now, ms);
        }
    }

    #[test]
    fn the_average_is_frames_over_their_time() {
        let mut s = FrameStats::new(10.0);
        feed(&mut s, &[20.0, 40.0]);
        let sum = s.summary().unwrap();
        assert_eq!(sum.frames, 2);
        // 2 frames in 60 ms, not the mean of 50 and 25.
        assert!((sum.average_fps - 33.333).abs() < 0.01);
        assert_eq!(sum.worst_ms, 40.0);
    }

    #[test]
    fn the_one_percent_low_is_the_slowest_percent() {
        let mut s = FrameStats::new(60.0);
        let mut times = vec![10.0; 198];
        times.extend([50.0, 70.0]);
        feed(&mut s, &times);
        let sum = s.summary().unwrap();
        // 200 frames: 1 % is 2 frames, 50 and 70 ms: mean 60 ms.
        assert!((sum.low_fps - 1000.0 / 60.0).abs() < 1e-9);
        assert_eq!(sum.frames, 200);
    }

    #[test]
    fn with_few_frames_the_low_is_the_slowest_one() {
        let mut s = FrameStats::new(10.0);
        feed(&mut s, &[16.0, 33.0, 16.0]);
        assert!((s.summary().unwrap().low_fps - 1000.0 / 33.0).abs() < 1e-9);
    }

    #[test]
    fn old_frames_leave_the_window_but_not_the_graph() {
        let mut s = FrameStats::new(1.0);
        s.push(100.0, 10.0);
        s.push(900.0, 10.0);
        s.push(1500.0, 20.0);
        // The first ended more than a second before the last.
        assert_eq!(s.summary().unwrap().frames, 2);
        assert_eq!(s.graph().len(), 3);
    }

    #[test]
    fn the_graph_keeps_the_last_240_in_order() {
        let mut s = FrameStats::new(1000.0);
        for i in 0..300 {
            s.push(f64::from(i), 1.0 + i as f32);
        }
        let g: Vec<f32> = s.graph().collect();
        assert_eq!(g.len(), GRAPH_FRAMES);
        assert_eq!(g[0], 61.0);
        assert_eq!(*g.last().unwrap(), 300.0);
        assert_eq!(s.last_ms(), Some(300.0));
    }

    #[test]
    fn bad_times_are_ignored_and_clear_empties() {
        let mut s = FrameStats::new(10.0);
        s.push(1.0, 0.0);
        s.push(2.0, f32::NAN);
        s.push(3.0, -4.0);
        assert!(s.summary().is_none());
        s.push(4.0, 8.0);
        assert!(s.summary().is_some());
        s.clear();
        assert!(s.summary().is_none());
        assert_eq!(s.graph().len(), 0);
    }

    #[test]
    fn rates_split_the_frame_into_what_is_measured() {
        let a = Counters::default();
        let b = Counters {
            seconds: 2.0,
            rendered: 60,
            generated: 60,
            prepare_us: 60 * 4_000,
            gpu_us: 60 * 20_000,
        };
        let r = Rates::between(&a, &b).unwrap();
        assert_eq!(r.rendered_fps, 30.0);
        assert_eq!(r.shown_fps, 60.0);
        assert!((r.frame_ms - 33.333).abs() < 0.01);
        assert!((r.prepare_ms - 4.0).abs() < 1e-9);
        assert!((r.gpu_ms - 20.0).abs() < 1e-9);
        assert!((r.rest_ms - 9.333).abs() < 0.01);
        assert_eq!(r.generated_per_frame, 1.0);
    }

    #[test]
    fn rates_need_frames_and_time() {
        let a = Counters::default();
        assert!(Rates::between(&a, &a).is_none());
        let later = Counters { seconds: 1.0, ..a };
        assert!(Rates::between(&a, &later).is_none());
    }
}
