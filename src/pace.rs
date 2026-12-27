//! How far behind the source the speakers are, and the silences the listener got.
//!
//! Both are measured as the audio passes, not added up from the settings: how long the
//! player waited before starting depends on how the model's runs fell, and a slow run is
//! only a dropout if the buffer didn't cover it. Shared by the desktop's player
//! (src/audio.rs) and the Android app's. Times are seconds on any steady clock.

use std::collections::VecDeque;

/// Shorter holes than this are within the clocks' error.
const HOLE: f64 = 0.005;

/// Below this (-80 dBFS) a block counts as silence: a hole next to it isn't heard.
pub const SILENCE: f32 = 1e-4;

/// A run of stem frames from the separator, one hop.
struct Hop {
    /// The stem frame after its last.
    end: i64,
    /// When its newest input frame was captured.
    at: f64,
    /// Its stems trail that input by this many frames (the lookahead).
    trail: i64,
    fresh: bool,
}

/// What a block did, as it's handed to the device.
#[derive(Debug, Default, PartialEq)]
pub struct Block {
    /// Seconds from the source to the speakers (live blocks only).
    pub lag: Option<f64>,
    /// Seconds of silence heard just before it, in the middle of the music.
    pub dropout: Option<f64>,
}

pub struct Pace {
    rate: f64,
    /// Seconds the device's buffer holds.
    device: f64,
    /// When the device will have played all it was given.
    dry_at: Option<f64>,
    began: f64,
    /// The last block had something to hear in it.
    sounding: bool,
    hops: VecDeque<Hop>,
    total: i64,
}

impl Pace {
    pub fn new(rate: u32, device: f64) -> Self {
        Pace {
            rate: rate as f64,
            device,
            dry_at: None,
            began: 0.0,
            sounding: false,
            hops: VecDeque::new(),
            total: 0,
        }
    }

    /// `frames` more stem frames for the player, whose newest input was captured at
    /// `at`. `fresh`: the first since the separator was away for something the person
    /// asked for (another model); waiting for that isn't a dropout.
    pub fn arrived(&mut self, frames: usize, at: f64, trail: usize, fresh: bool) {
        self.total += frames as i64;
        self.hops.push_back(Hop {
            end: self.total,
            at,
            trail: trail as i64,
            fresh,
        });
    }

    /// Call right before giving the device `frames` frames. `live`: the first of the
    /// stem frames they are (counted as they `arrived`), or None for a loop.
    /// `queued`: seconds still to be heard before them, where the platform can tell.
    pub fn write(
        &mut self,
        now: f64,
        frames: usize,
        sounding: bool,
        live: Option<i64>,
        queued: Option<f64>,
    ) -> Block {
        let dry_at = self.dry_at.unwrap_or(now);
        let starts = queued.map_or(dry_at.max(now), |q| now + q);
        let mut b = Block::default();
        let mut fresh = false;
        if let Some(p) = live {
            let last = p + frames as i64;
            while self.hops.len() > 1 && self.hops[0].end < last {
                self.hops.pop_front();
            }
            if let Some(h) = self.hops.front() {
                let captured = h.at - (h.end - p + h.trail) as f64 / self.rate;
                b.lag = Some(starts - captured);
                fresh = h.fresh;
            }
        }
        let hole = now - dry_at;
        if hole > HOLE && self.sounding && sounding && !fresh {
            b.dropout = Some(hole);
        }
        self.sounding = sounding;
        self.began = now;
        self.dry_at = Some(dry_at.max(now) + frames as f64 / self.rate);
        b
    }

    /// Call when that write has returned.
    pub fn written(&mut self, now: f64) {
        let full = now + self.device;
        if let Some(d) = &mut self.dry_at {
            // It waited for room, so the buffer is full now: set our count right (the
            // device's clock isn't quite ours).
            *d = if now - self.began > 0.002 {
                full
            } else {
                d.min(full)
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 1000;
    const BLOCK: usize = 20;

    /// A player with a 0.1 s device, given hops of 1 s that trail by 1.5 s.
    struct Player {
        p: Pace,
        now: f64,
        played: i64,
        dropouts: Vec<f64>,
        lag: f64,
    }

    impl Player {
        fn new() -> Self {
            Player {
                p: Pace::new(RATE, 0.1),
                now: 0.0,
                played: 0,
                dropouts: vec![],
                lag: 0.0,
            }
        }
        fn hop(&mut self, at: f64, fresh: bool) {
            self.p.arrived(1000, at, 1500, fresh);
        }
        /// One hop from the buffer to the device, which takes 20 ms at a time.
        fn play(&mut self, sounding: bool) {
            for _ in 0..1000 / BLOCK {
                let b = self
                    .p
                    .write(self.now, BLOCK, sounding, Some(self.played), None);
                self.dropouts.extend(b.dropout);
                self.lag = b.lag.unwrap();
                // a full device makes the write wait
                let room = self.p.dry_at.unwrap() - 0.1;
                self.now = self.now.max(room);
                self.p.written(self.now);
                self.played += BLOCK as i64;
            }
        }
    }

    #[test]
    fn lag_is_the_wait_and_the_lookahead() {
        let mut p = Player::new();
        // hops captured at 1 and 2 s; the player starts once it has both (what's in the
        // device's buffer is part of them, not on top)
        p.hop(1.0, false);
        p.hop(2.0, false);
        p.now = 2.0;
        p.play(true);
        assert!((p.lag - 3.5).abs() < 0.001, "{}", p.lag);
        // started later (the model's run): as much later for good
        let mut p = Player::new();
        p.hop(1.0, false);
        p.hop(2.0, false);
        p.now = 2.35;
        p.play(true);
        assert!((p.lag - 3.85).abs() < 0.001, "{}", p.lag);
        assert!(p.dropouts.is_empty());
    }

    #[test]
    fn counts_the_silences_that_are_heard() {
        // sounding before, after, fresh -> heard
        for (before, after, fresh, heard) in [
            (true, true, false, true),
            (false, true, false, false),
            (true, false, false, false),
            (true, true, true, false),
        ] {
            let mut p = Player::new();
            p.hop(1.0, false);
            p.play(before);
            let dry = p.p.dry_at.unwrap();
            p.hop(2.0, fresh);
            p.now = dry + 0.4;
            p.play(after);
            assert_eq!(p.dropouts.len(), heard as usize, "{before} {after} {fresh}");
            if heard {
                assert!((p.dropouts[0] - 0.4).abs() < 1e-6);
            }
        }
        // late, but the device had enough: nothing heard
        let mut p = Player::new();
        p.hop(1.0, false);
        p.play(true);
        p.hop(2.0, false);
        p.now += 0.09;
        p.play(true);
        assert!(p.dropouts.is_empty());
    }

    #[test]
    fn a_slow_device_clock_is_no_dropout() {
        let mut p = Pace::new(RATE, 0.1);
        let mut now = 0.0;
        for _ in 0..100_000 {
            assert_eq!(p.write(now, BLOCK, true, None, None).dropout, None);
            now += 0.0201; // 0.5% slow
            p.written(now);
        }
    }
}
