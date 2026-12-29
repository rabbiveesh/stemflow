//! Notices a macOS route that has gone deaf: the app plays, but the tap hears nothing.
//!
//! It happens after a long pause: the Mac slept, or the output device went away and came
//! back, and the tap or the device under it never delivers again. Core Audio reports no
//! error for it, so the only sign is silence while the app says it's playing. Real
//! silence looks the same, so this never reopens under something we're playing (a loop,
//! the end of a song), and tries less and less often while it doesn't help.

/// What the route did since the last look, 2 s ago.
pub struct Look {
    /// The app has audio output running.
    pub playing: bool,
    /// The tap delivered something other than exact zeros.
    pub heard: bool,
    /// We played something audible.
    pub sounding: bool,
}

#[derive(Debug, PartialEq)]
pub enum Verdict {
    Fine,
    /// Reopen the route. `first`: the first try since sound was last heard.
    Reopen {
        first: bool,
    },
    /// Sound again, after reopening.
    Back,
    /// Reopened, and nothing has ever been heard: we may not be allowed to record.
    Denied,
}

/// Looks without sound before the first reopening (6 s: a Bluetooth output can take a few
/// seconds to start), and the most between later ones (1 min).
const FIRST: u32 = 3;
const MOST: u32 = 30;

pub struct Watch {
    /// Looks in a row where the app played and nothing was heard.
    deaf: u32,
    /// ...and how many it takes to reopen.
    wait: u32,
    /// Reopenings since sound was last heard.
    tries: u32,
    playing: bool,
    /// Something was heard since we started.
    ever: bool,
    told: bool,
}

impl Watch {
    pub fn new() -> Self {
        Watch {
            deaf: 0,
            wait: FIRST,
            tries: 0,
            playing: false,
            ever: false,
            told: false,
        }
    }

    pub fn look(&mut self, l: Look) -> Verdict {
        let started = l.playing && !self.playing;
        self.playing = l.playing;
        if l.heard {
            let back = self.tries > 0;
            (self.deaf, self.wait, self.tries, self.ever) = (0, FIRST, 0, true);
            return if back { Verdict::Back } else { Verdict::Fine };
        }
        if !l.playing {
            self.deaf = 0;
            return Verdict::Fine;
        }
        if started {
            // playing again after a pause: as quick to help as the first time
            self.wait = FIRST;
        }
        self.deaf += 1;
        if self.deaf < self.wait || l.sounding {
            return Verdict::Fine;
        }
        if self.tries > 0 && !self.ever && !self.told {
            self.told = true;
            return Verdict::Denied;
        }
        self.deaf = 0;
        self.wait = (2 * self.wait).min(MOST);
        self.tries += 1;
        Verdict::Reopen {
            first: self.tries == 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn look(playing: bool, heard: bool) -> Look {
        Look {
            playing,
            heard,
            sounding: false,
        }
    }

    /// The looks (from 1) at which it reopens, over `n` of the same.
    fn reopens(w: &mut Watch, n: usize, l: impl Fn() -> Look) -> Vec<usize> {
        (1..=n)
            .filter(|_| matches!(w.look(l()), Verdict::Reopen { .. }))
            .collect()
    }

    #[test]
    fn a_route_deaf_after_a_long_pause_is_reopened() {
        let mut w = Watch::new();
        assert_eq!(w.look(look(true, true)), Verdict::Fine);
        // paused for an hour: nothing to do
        assert!(reopens(&mut w, 1800, || look(false, false)).is_empty());
        // playing again, and nothing comes
        assert_eq!(w.look(look(true, false)), Verdict::Fine);
        assert_eq!(w.look(look(true, false)), Verdict::Fine);
        assert_eq!(w.look(look(true, false)), Verdict::Reopen { first: true });
        assert_eq!(w.look(look(true, true)), Verdict::Back);
        assert_eq!(w.look(look(true, true)), Verdict::Fine);
    }

    #[test]
    fn tries_back_off_until_the_app_starts_again() {
        let mut w = Watch::new();
        w.look(look(true, true));
        // an app that keeps its output running while paused
        let at = reopens(&mut w, 200, || look(true, false));
        assert_eq!(at, [3, 9, 21, 45, 75, 105, 135, 165, 195]);
        w.look(look(false, false));
        assert_eq!(reopens(&mut w, 5, || look(true, false)), [3]);
    }

    #[test]
    fn never_under_a_loop() {
        let mut w = Watch::new();
        w.look(look(true, true));
        let looping = || Look {
            playing: true,
            heard: false,
            sounding: true,
        };
        assert!(reopens(&mut w, 500, looping).is_empty());
        // back to live, and still nothing: straight away
        assert_eq!(reopens(&mut w, 1, || look(true, false)), [1]);
    }

    #[test]
    fn permission_is_blamed_only_if_nothing_was_ever_heard() {
        let denied = |heard_first: bool| {
            let mut w = Watch::new();
            if heard_first {
                w.look(look(true, true));
            }
            (0..200)
                .filter(|_| w.look(look(true, false)) == Verdict::Denied)
                .count()
        };
        assert_eq!(denied(false), 1);
        assert_eq!(denied(true), 0);
    }
}
