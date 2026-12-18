//! Raw mouse counts, collected without loss.
//!
//! One thread adds what the system reports (two atomics, no lock: a mouse
//! at 8 kHz must never stall anything); a reader takes everything since its
//! last look with one swap each. Nothing is smoothed or predicted. After a
//! hitch (no look for over a second) the stored burst is thrown away: a view
//! that jumps a full turn is worse than one that lost a flick.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicI64, AtomicU8, AtomicU64, Ordering};
use std::time::Instant;

/// A gap between two looks longer than this drops what had piled up.
pub const HITCH_US: u64 = 1_000_000;

/// Microseconds since the first call: the clock of the mouse and the poll.
pub fn clock_us() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_micros() as u64
}

#[derive(Default)]
pub struct Mouse {
    dx: AtomicI64,
    dy: AtomicI64,
    wheel: AtomicI64,
    buttons: AtomicU8,
    /// Signed sums of the counts that came in, were taken, and were thrown
    /// away, per axis: received = applied + dropped + what is waiting.
    received: [AtomicI64; 2],
    applied: [AtomicI64; 2],
    dropped: [AtomicI64; 2],
}

/// Wheel deltas as notches: a notch is 120 units, but a trackpad or a Magic
/// Mouse sends many small ones. The remainder is kept, so they add up.
#[derive(Default)]
pub struct Notches(i32);

impl Notches {
    /// Adds a delta; returns the whole notches now due (signed).
    pub fn add(&mut self, delta: i32) -> i32 {
        self.0 = self.0.saturating_add(delta);
        let n = self.0 / 120;
        self.0 -= n * 120;
        n
    }
}

/// The mouse of this process.
pub fn mouse() -> &'static Mouse {
    static M: OnceLock<Mouse> = OnceLock::new();
    M.get_or_init(Mouse::default)
}

fn add_to(to: &[AtomicI64; 2], dx: i64, dy: i64) {
    to[0].fetch_add(dx, Ordering::Relaxed);
    to[1].fetch_add(dy, Ordering::Relaxed);
}

fn read(from: &[AtomicI64; 2]) -> (i64, i64) {
    (
        from[0].load(Ordering::Relaxed),
        from[1].load(Ordering::Relaxed),
    )
}

impl Mouse {
    /// Counts from the system; adds, never replaces.
    pub fn add(&self, dx: i32, dy: i32) {
        if dx == 0 && dy == 0 {
            return;
        }
        self.dx.fetch_add(i64::from(dx), Ordering::Relaxed);
        self.dy.fetch_add(i64::from(dy), Ordering::Relaxed);
        add_to(&self.received, i64::from(dx), i64::from(dy));
    }

    pub fn add_wheel(&self, notches: i32) {
        self.wheel.fetch_add(i64::from(notches), Ordering::Relaxed);
    }

    pub fn set_button(&self, bit: u8, down: bool) {
        if down {
            self.buttons.fetch_or(bit, Ordering::Relaxed);
        } else {
            self.buttons.fetch_and(!bit, Ordering::Relaxed);
        }
    }

    /// Drops every stored button the system says is up. A release that
    /// happened outside the window (or while another had focus) never
    /// reached us; this brings the stored state back to the truth.
    ///
    /// `seen` is what [`Self::buttons`] gave BEFORE the system was asked: only
    /// bits set then and up now are cleared, so a press that arrives in
    /// between is kept.
    pub fn resync_buttons(&self, seen: u8, truth: u8) {
        self.buttons.fetch_and(!(seen & !truth), Ordering::Relaxed);
    }

    pub fn buttons(&self) -> u8 {
        self.buttons.load(Ordering::Relaxed)
    }

    pub fn take_wheel(&self) -> i32 {
        self.wheel
            .swap(0, Ordering::Relaxed)
            .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
    }

    /// Everything since the last take by this reader (`last` is its own
    /// clock cell). After a hitch the burst is dropped and zero returned.
    pub fn take(&self, last: &AtomicU64, now_us: u64) -> (i32, i32) {
        let dx = self.dx.swap(0, Ordering::Relaxed);
        let dy = self.dy.swap(0, Ordering::Relaxed);
        let before = last.swap(now_us, Ordering::Relaxed);
        if before != 0 && now_us.saturating_sub(before) > HITCH_US {
            add_to(&self.dropped, dx, dy);
            return (0, 0);
        }
        add_to(&self.applied, dx, dy);
        let c = |v: i64| v.clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
        (c(dx), c(dy))
    }

    /// Throws away what is stored (not in play: menu, focus lost).
    pub fn discard(&self) {
        let dx = self.dx.swap(0, Ordering::Relaxed);
        let dy = self.dy.swap(0, Ordering::Relaxed);
        add_to(&self.dropped, dx, dy);
    }

    /// (received, applied, dropped) since the start, per axis. Received
    /// equals applied plus dropped plus what is waiting; the log line shows
    /// them as sums of |x| + |y|.
    pub fn totals(&self) -> ((i64, i64), (i64, i64), (i64, i64)) {
        (
            read(&self.received),
            read(&self.applied),
            read(&self.dropped),
        )
    }

    /// Received minus applied minus dropped, minus what still waits: zero
    /// when nothing was lost.
    pub fn unaccounted(&self) -> (i64, i64) {
        let (r, a, d) = self.totals();
        let w = (
            self.dx.load(Ordering::Relaxed),
            self.dy.load(Ordering::Relaxed),
        );
        (r.0 - a.0 - d.0 - w.0, r.1 - a.1 - d.1 - w.1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small deterministic generator, so the test needs no crate.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
    }

    #[test]
    fn ten_thousand_packets_in_random_frame_cuts_lose_nothing() {
        let m = Mouse::default();
        let last = AtomicU64::new(0);
        let mut rng = Lcg(7);
        let (mut sent, mut got) = ((0i64, 0i64), (0i64, 0i64));
        let mut now = 10_000;
        for _ in 0..10_000 {
            let (dx, dy) = ((rng.next() % 41) as i32 - 20, (rng.next() % 41) as i32 - 20);
            m.add(dx, dy);
            sent = (sent.0 + i64::from(dx), sent.1 + i64::from(dy));
            if rng.next().is_multiple_of(17) {
                now += 8_000 + rng.next() % 150_000;
                let (x, y) = m.take(&last, now);
                got = (got.0 + i64::from(x), got.1 + i64::from(y));
            }
        }
        now += 10_000;
        let (x, y) = m.take(&last, now);
        got = (got.0 + i64::from(x), got.1 + i64::from(y));
        assert_eq!(got, sent);
        let (received, applied, dropped) = m.totals();
        assert_eq!(received, applied);
        assert_eq!(received, sent);
        assert_eq!(dropped, (0, 0));
        assert_eq!(m.unaccounted(), (0, 0));
    }

    #[test]
    fn a_burst_after_a_long_frame_is_dropped_and_counted() {
        let m = Mouse::default();
        let last = AtomicU64::new(0);
        m.add(1, 1);
        assert_eq!(m.take(&last, 5_000), (1, 1));
        m.add(900, -900);
        assert_eq!(m.take(&last, 5_000 + 1_500_000), (0, 0));
        let (received, applied, dropped) = m.totals();
        assert_eq!(
            (received, applied, dropped),
            ((901, -899), (1, 1), (900, -900))
        );
        assert_eq!(m.unaccounted(), (0, 0));
        // The next look is normal again.
        m.add(3, 0);
        assert_eq!(m.take(&last, 1_520_000), (3, 0));
    }

    #[test]
    fn the_overwriting_reader_would_lose_counts() {
        // The negative of the first test: a store instead of an add.
        let dx = AtomicI64::new(0);
        let mut sent = 0;
        for i in 0..100 {
            dx.store(i, Ordering::Relaxed);
            sent += i;
        }
        assert_ne!(dx.swap(0, Ordering::Relaxed), sent);
    }

    #[test]
    fn discarding_counts_what_it_throws_away() {
        let m = Mouse::default();
        m.add(10, -5);
        m.discard();
        let last = AtomicU64::new(0);
        assert_eq!(m.take(&last, 1_000), (0, 0));
        assert_eq!(m.totals(), ((10, -5), (0, 0), (10, -5)));
    }

    #[test]
    fn buttons_and_wheel() {
        let m = Mouse::default();
        m.set_button(1, true);
        m.set_button(2, true);
        m.set_button(1, false);
        assert_eq!(m.buttons(), 2);
        m.add_wheel(2);
        m.add_wheel(-1);
        assert_eq!(m.take_wheel(), 1);
        assert_eq!(m.take_wheel(), 0);
    }

    #[test]
    fn small_wheel_steps_add_up_to_notches() {
        let mut n = Notches::default();
        let mut got = 0;
        for _ in 0..24 {
            got += n.add(10);
        }
        assert_eq!(got, 2);
        assert_eq!(n.add(120), 1);
        assert_eq!(n.add(-120), -1);
        // Reversal: the remainder goes the other way.
        assert_eq!(n.add(100), 0);
        assert_eq!(n.add(-100), 0);
        assert_eq!(n.add(-130), -1);
    }

    #[test]
    fn a_stored_button_the_system_says_is_up_is_dropped() {
        let m = Mouse::default();
        m.set_button(1, true);
        m.set_button(2, true);
        m.resync_buttons(m.buttons(), 2);
        assert_eq!(m.buttons(), 2);
        m.resync_buttons(m.buttons(), 0);
        assert_eq!(m.buttons(), 0);
        // A press that arrives after the system was asked is kept.
        m.set_button(1, true);
        let seen = m.buttons();
        m.set_button(2, true);
        m.resync_buttons(seen, 0);
        assert_eq!(m.buttons(), 2);
    }
}
