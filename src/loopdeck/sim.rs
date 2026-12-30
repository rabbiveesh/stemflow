//! The deck in fake time: a fake player (songs, seeks, pauses, skips), fake music
//! (a click on every beat, a thump on every bar line, and the song and position
//! written into the band stem so what's heard can be read back) and a fake beat
//! network that finds those clicks. The same core as the app runs on it, one 50 ms
//! block at a time, so whole sessions (loop, extend, Live, skip...) run as tests in
//! a few seconds, with no audio device, player or model.
//!
//! The scripted tests are bugs that were heard live; `random_sessions` throws random
//! sequences of what a person might do at it and checks the rules after each step.

use super::command::Command;
use super::core::{Core, Event, Job};
use super::{Io, Now, Source};
use crate::beats::{BeatModel, Settings, MELS};
use crate::looper::Looper;
use crate::songmap::Song;
use anyhow::Result;
use std::sync::{Arc, Mutex};

const SR: usize = 44_100;
/// One step of the simulation: 50 ms.
const BLOCK: usize = SR / 20;
const STEP_MS: i64 = 50;

#[derive(Clone)]
pub struct Tune {
    pub song: Song,
    pub len_ms: i64,
    pub bpm: f64,
    /// Where the first beat is (ms).
    pub offset: f64,
}

pub fn tune(n: usize, len_s: i64, bpm: f64) -> Tune {
    Tune {
        song: Song {
            id: format!("sim:track:{n}"),
            title: format!("Song {n}"),
            artist: "Sim".into(),
            album: String::new(),
            ..Default::default()
        },
        len_ms: len_s * 1000,
        bpm,
        offset: 0.0,
    }
}

pub struct Player {
    pub tunes: Vec<Tune>,
    pub cur: usize,
    pub ms: f64,
    pub playing: bool,
    /// What the deck asked of it.
    pub seeks: Vec<i64>,
    pub opens: usize,
    pub pauses: usize,
    pub plays: usize,
    /// Like Spotify on the Mac once: after an open, the next seek lands in this
    /// tune instead (it switched track once more).
    pub drift: Option<usize>,
    drift_armed: Option<usize>,
}

impl Player {
    /// The person skips to the next song.
    pub fn skip(&mut self) {
        self.cur = (self.cur + 1) % self.tunes.len();
        self.ms = 0.0;
    }
}

struct FakePlayer(Arc<Mutex<Player>>);

impl Source for FakePlayer {
    fn pause(&self) -> bool {
        let mut p = self.0.lock().unwrap();
        p.playing = false;
        p.pauses += 1;
        true
    }
    fn play(&self) -> bool {
        let mut p = self.0.lock().unwrap();
        p.playing = true;
        p.plays += 1;
        true
    }
    fn now(&self) -> Option<Now> {
        let p = self.0.lock().unwrap();
        let t = &p.tunes[p.cur];
        Some(Now {
            song: t.song.clone(),
            ms: p.ms as i64,
            playing: p.playing,
            len_ms: t.len_ms,
        })
    }
    fn seek(&self, ms: i64) -> bool {
        let mut p = self.0.lock().unwrap();
        if let Some(k) = p.drift_armed.take() {
            p.cur = k;
        }
        p.ms = ms as f64;
        p.seeks.push(ms);
        true
    }
    fn open(&self, song: &Song) -> bool {
        let mut p = self.0.lock().unwrap();
        let Some(i) = p.tunes.iter().position(|t| t.song.id == song.id) else {
            return false;
        };
        p.cur = i;
        p.ms = 0.0;
        p.playing = true;
        p.opens += 1;
        p.drift_armed = p.drift.take();
        true
    }
}

/// Song `i` at `ms`, written into a band sample pair exactly (i16 steps): the left
/// carries the song and second, the right the ms in the second. Zero is silence.
fn code(i: usize, ms: i64) -> [f32; 2] {
    let hi = (i as i64 + 1) * 1000 + ms / 1000;
    let lo = ms % 1000;
    [(hi as f32 + 0.5) / 32767.0, (lo as f32 + 0.5) / 32767.0]
}

fn decode(l: f32, r: f32) -> Option<(usize, i64)> {
    let hi = (l * 32767.0).round() as i64;
    let lo = (r * 32767.0).round() as i64;
    if hi < 1000 {
        return None;
    }
    Some(((hi / 1000 - 1) as usize, (hi % 1000) * 1000 + lo))
}

/// Finds the sim's clicks: a beat where the highs jump, a downbeat where the lows do.
struct ClickNet;

impl BeatModel for ClickNet {
    fn run(&mut self, spect: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let n = spect.len() / MELS;
        let band = |t: usize, a: usize, b: usize| {
            spect[t * MELS + a..t * MELS + b].iter().sum::<f32>() / (b - a) as f32
        };
        let pick = |a: usize, b: usize, frac: f32| {
            let e: Vec<f32> = (0..n).map(|t| band(t, a, b)).collect();
            let on: Vec<f32> = (0..n)
                .map(|t| {
                    if t == 0 {
                        0.0
                    } else {
                        (e[t] - e[t - 1]).max(0.0)
                    }
                })
                .collect();
            let max = on.iter().cloned().fold(0.0, f32::max);
            (0..n)
                .map(|t| {
                    let peak = on[t] > frac * max
                        && (t == 0 || on[t] >= on[t - 1])
                        && (t + 1 == n || on[t] > on[t + 1]);
                    if max > 0.0 && peak {
                        8.0
                    } else {
                        -8.0
                    }
                })
                .collect::<Vec<f32>>()
        };
        Ok((pick(40, MELS, 0.4), pick(0, 6, 0.6)))
    }
}

pub struct Sim {
    pub core: Core,
    pub looper: Arc<Looper>,
    pub io: Arc<Io>,
    pub p: Arc<Mutex<Player>>,
    pub t: i64,
    pub poll_ms: i64,
    next_poll: i64,
    /// What was heard, each step: (t, song and ms, or silence).
    pub heard: Vec<(i64, Option<(usize, i64)>)>,
    pub s: Settings,
    noise: u32,
    /// Some: the slow jobs wait here until `finish_jobs`, as they take a while in
    /// the app (20 s and more for a long loop on the phone).
    pub held: Option<Vec<(u64, Job)>>,
    /// The live stream is heard this many frames behind the player (0: at once).
    pub behind: usize,
    /// The live stream's next frame, and whether it plays yet.
    played: usize,
    started: bool,
    /// How often the newest input frame is told to the deck (0: every step). The
    /// phone tells it once per separator hop, 2 s.
    pub input_every_ms: i64,
}

impl Sim {
    pub fn new(tunes: Vec<Tune>) -> Self {
        let looper = Arc::new(Looper::new(Box::new(ClickNet)));
        let io = Arc::new(Io::new());
        io.stems_only
            .store(false, std::sync::atomic::Ordering::Relaxed);
        let p = Arc::new(Mutex::new(Player {
            tunes,
            cur: 0,
            ms: 0.0,
            playing: false,
            seeks: Vec::new(),
            opens: 0,
            pauses: 0,
            plays: 0,
            drift: None,
            drift_armed: None,
        }));
        let core = Core::new(looper.clone(), Arc::new(FakePlayer(p.clone())), io.clone());
        Sim {
            core,
            looper,
            io,
            p,
            t: 0,
            poll_ms: 1000,
            next_poll: 1000,
            heard: Vec::new(),
            s: Settings {
                meter: 4,
                ..Settings::default()
            },
            noise: 12345,
            held: None,
            behind: 0,
            played: 0,
            started: false,
            input_every_ms: 0,
        }
    }

    fn rand(&mut self) -> f32 {
        self.noise = self
            .noise
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        (self.noise >> 8) as f32 / (1 << 24) as f32 * 2.0 - 1.0
    }

    /// One block of what the player plays now (silence while paused).
    fn music(&mut self) -> (Vec<f32>, Vec<f32>) {
        let mut bass = vec![0f32; 2 * BLOCK];
        let mut band = vec![0f32; 2 * BLOCK];
        let (playing, mut cur, mut ms) = {
            let p = self.p.lock().unwrap();
            (p.playing, p.cur, p.ms)
        };
        if !playing {
            return (bass, band);
        }
        for i in 0..BLOCK {
            let t = self.p.lock().unwrap().tunes[cur].clone();
            if ms >= t.len_ms as f64 {
                // the next song in the queue
                let mut p = self.p.lock().unwrap();
                p.cur = (cur + 1) % p.tunes.len();
                cur = p.cur;
                ms = 0.0;
            }
            let beat = 60_000.0 / t.bpm;
            let x = ms - t.offset;
            let (k, dt) = if x < 0.0 {
                (-1, 1e9)
            } else {
                ((x / beat).floor() as i64, x - (x / beat).floor() * beat)
            };
            let mut v = 0.0;
            if dt < 30.0 {
                v += 0.5 * (-dt / 6.0).exp() as f32 * self.rand();
                if k % 4 == 0 {
                    let ph = 2.0 * std::f64::consts::PI * 80.0 * dt / 1000.0;
                    v += 0.6 * (ph.sin() * (-dt / 15.0).exp()) as f32;
                }
            }
            bass[2 * i] = v;
            bass[2 * i + 1] = v;
            let c = code(cur, ms as i64);
            band[2 * i] = c[0];
            band[2 * i + 1] = c[1];
            ms += 1000.0 / SR as f64;
        }
        let mut p = self.p.lock().unwrap();
        p.cur = cur;
        p.ms = ms;
        (bass, band)
    }

    /// One 50 ms step: the player plays a block into the buffer, the speakers play
    /// the loop's block or the live one, the clock ticks, the player is asked.
    pub fn step(&mut self) {
        let (bass, band) = self.music();
        self.looper.push(&bass, &band, &[]);
        let total = self.looper.total() as i64;
        if self.input_every_ms == 0 || self.t % self.input_every_ms == 0 {
            self.set_input(total);
        }
        let (mut lb, mut lr, mut lc) = (
            vec![0f32; 2 * BLOCK],
            vec![0f32; 2 * BLOCK],
            vec![0f32; BLOCK],
        );
        let avail = total as usize - self.played;
        self.played += self.looper.follow(self.played as i64, avail, BLOCK);
        let heard = match self
            .looper
            .read(&mut lb, &mut lr, &mut [], &mut lc, BLOCK, BLOCK)
        {
            Some(at) => {
                self.io
                    .heard
                    .store(at, std::sync::atomic::Ordering::Relaxed);
                let i = BLOCK / 2;
                decode(lr[2 * i], lr[2 * i + 1])
            }
            None => {
                let avail = total as usize - self.played;
                self.started |= avail >= BLOCK + self.behind;
                if self.started && avail >= BLOCK {
                    let at = self.played as i64;
                    self.io
                        .heard
                        .store(at, std::sync::atomic::Ordering::Relaxed);
                    self.played += BLOCK;
                    let v = self.looper.frame(at + BLOCK as i64 / 2);
                    decode(v[2], v[3])
                } else {
                    None
                }
            }
        };
        self.heard.push((self.t, heard));
        self.t += STEP_MS;
        self.event(Event::Tick);
        if self.t >= self.next_poll {
            self.next_poll += self.poll_ms;
            let n = FakePlayer(self.p.clone()).now();
            self.event(Event::Player(n));
        }
    }

    pub fn run(&mut self, ms: i64) {
        for _ in 0..(ms / STEP_MS) {
            self.step();
        }
    }

    fn event(&mut self, ev: Event) {
        let jobs = self.core.on(self.t, ev);
        if let Some(h) = &mut self.held {
            h.extend(jobs);
            return;
        }
        // the slow jobs, done at once (they take a second or so in the app)
        for (id, j) in jobs {
            let starts = j.starts();
            let r = j.run(&self.looper);
            self.event(Event::Done { id, starts, r });
        }
    }

    /// `frame` is the newest input: the end of the block being played, so as of
    /// the end of this step.
    fn set_input(&mut self, frame: i64) {
        self.io
            .input_at
            .store(self.t + STEP_MS, std::sync::atomic::Ordering::Relaxed);
        self.io
            .input
            .store(frame, std::sync::atomic::Ordering::Relaxed);
    }

    /// Run the jobs held back so far, in order, and stop holding them.
    pub fn finish_jobs(&mut self) {
        for (id, j) in self.held.take().unwrap_or_default() {
            let starts = j.starts();
            let r = j.run(&self.looper);
            self.event(Event::Done { id, starts, r });
        }
    }

    pub fn cmd(&mut self, c: &str) {
        let c: Command = c.parse().unwrap();
        self.event(Event::Cmd(c, self.s));
    }

    pub fn output_gone(&mut self) {
        self.event(Event::OutputGone);
    }

    pub fn play(&mut self) {
        self.p.lock().unwrap().playing = true;
    }

    /// What's heard now.
    pub fn now_heard(&self) -> Option<(usize, i64)> {
        self.heard.last().and_then(|h| h.1)
    }

    /// The player's song and position.
    pub fn player(&self) -> (usize, i64, bool) {
        let p = self.p.lock().unwrap();
        (p.cur, p.ms as i64, p.playing)
    }

    pub fn status(&self) -> String {
        self.core.state().status
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_songs() -> Sim {
        Sim::new(vec![tune(0, 120, 120.0), tune(1, 120, 100.0)])
    }

    /// A 4-bar loop at 120 BPM is 8 s: what's heard keeps coming back to its start.
    #[test]
    fn a_loop_repeats() {
        let mut s = two_songs();
        s.play();
        s.run(40_000);
        s.cmd("4");
        assert_eq!(s.core.mode_name(), "looping", "{}", s.status());
        let st = s.core.state();
        assert_eq!(st.beats, 16, "{st:?}");
        assert!((st.length - 8.0).abs() < 0.1, "{st:?}");
        s.run(20_000);
        // the player is paused once the next phrase is buffered
        assert!(!s.player().2);
        assert!(s.core.paused_by_us());
        // heard: inside 8 s of song time, again and again
        let late: Vec<i64> = s.heard[s.heard.len() - 200..]
            .iter()
            .filter_map(|h| h.1.map(|x| x.1))
            .collect();
        let (lo, hi) = (late.iter().min().unwrap(), late.iter().max().unwrap());
        assert!(hi - lo <= 8_100 && hi - lo >= 7_500, "{lo}..{hi}");
        assert!(*hi <= 40_500, "the loop ends where it was pressed: {hi}");
    }

    /// Heard at `ms` after now... the song heard within the last `ms`.
    fn heard_since(s: &Sim, ms: i64) -> Vec<Option<(usize, i64)>> {
        s.heard
            .iter()
            .filter(|h| h.0 >= s.t - ms)
            .map(|h| h.1)
            .collect()
    }

    /// A loop, Live, then 16 s of buffer behind the player: switching songs in the
    /// player must be heard at once, not after the old song's buffered music.
    #[test]
    fn a_loop_works_when_the_input_is_told_once_a_hop() {
        // The phone tells the deck the newest input once per separator hop (2 s),
        // while the player is asked every second: the song map saw a jump between
        // most pairs of anchors, and after two minutes of a song a loop said "not
        // enough of this song yet" (2026-12-02).
        let mut s = two_songs();
        s.input_every_ms = 2_000;
        s.play();
        s.run(60_000);
        s.cmd("8");
        assert_eq!(s.core.mode_name(), "looping", "{}", s.status());
        assert_eq!(s.core.state().beats, 32);
    }

    #[test]
    fn pressing_loop_again_while_finding_doesnt_find_again() {
        let mut s = two_songs();
        s.play();
        s.run(40_000);
        s.held = Some(Vec::new());
        s.cmd("8");
        s.run(2_000);
        s.cmd("8");
        s.run(2_000);
        assert_eq!(
            s.held.as_ref().unwrap().len(),
            1,
            "one search for both presses"
        );
        s.finish_jobs();
        assert_eq!(s.core.mode_name(), "looping", "{}", s.status());
        assert_eq!(s.core.state().beats, 32);
    }

    #[test]
    fn fewer_bars_pressed_while_finding_makes_the_loop_shorter() {
        let mut s = two_songs();
        s.play();
        s.run(40_000);
        s.held = Some(Vec::new());
        s.cmd("8");
        s.run(1_000);
        s.cmd("4");
        assert_eq!(s.held.as_ref().unwrap().len(), 1);
        s.finish_jobs();
        assert_eq!(s.core.mode_name(), "looping", "{}", s.status());
        assert_eq!(s.core.state().beats, 16);
    }

    #[test]
    fn more_bars_pressed_while_finding_finds_them() {
        let mut s = two_songs();
        s.play();
        s.run(40_000);
        s.held = Some(Vec::new());
        s.cmd("4");
        s.run(1_000);
        s.cmd("8");
        assert_eq!(s.held.as_ref().unwrap().len(), 2);
        s.finish_jobs();
        assert_eq!(s.core.mode_name(), "looping", "{}", s.status());
        assert_eq!(s.core.state().beats, 32);
    }

    #[test]
    fn a_skip_after_live_is_heard_at_once() {
        let mut s = two_songs();
        s.play();
        s.run(40_000);
        s.cmd("4");
        s.run(20_000);
        s.cmd("live");
        s.run(3_000);
        assert!(s.core.state().tail, "the buffer plays on from the loop");
        s.p.lock().unwrap().skip();
        s.run(2_500);
        let h = heard_since(&s, 300);
        assert!(h.iter().all(|x| x.is_some_and(|x| x.0 == 1)), "{h:?}");
    }

    /// Skipping in the player while a loop plays (live on the phone, 2026-11-23):
    /// the person has moved on, so the loop stops and the new song is heard.
    #[test]
    fn a_skip_during_a_loop_goes_live() {
        let mut s = two_songs();
        s.play();
        s.run(40_000);
        s.cmd("4");
        s.run(2_000);
        assert_eq!(s.core.mode_name(), "looping");
        s.p.lock().unwrap().skip();
        s.p.lock().unwrap().playing = true;
        s.run(2_500);
        assert_eq!(s.core.mode_name(), "live");
        let h = heard_since(&s, 300);
        assert!(h.iter().all(|x| x.is_some_and(|x| x.0 == 1)), "{h:?}");
    }

    /// ...but a song that plays to its end carries on from the buffer, every bit of
    /// it heard.
    #[test]
    fn a_song_that_ends_plays_to_its_end() {
        let mut s = Sim::new(vec![tune(0, 50, 120.0), tune(1, 120, 100.0)]);
        s.play();
        s.run(40_000);
        s.cmd("4");
        s.run(20_000);
        s.cmd("live");
        let from = s.heard.len();
        s.run(25_000);
        let after: Vec<(usize, i64)> = s.heard[from..].iter().filter_map(|h| h.1).collect();
        let first_b = after.iter().position(|x| x.0 == 1).expect("the next song");
        let last_a = after[..first_b].iter().map(|x| x.1).max().unwrap();
        assert!(last_a >= 49_800, "song 0 cut off at {last_a}");
        // and no going back: one run up the song, then the next
        assert!(after[..first_b].windows(2).all(|w| w[1].1 >= w[0].1 - 30));
    }

    /// Extending a loop by a bar into the phrase already buffered after it needs no
    /// seek (it once played the whole loop again).
    #[test]
    fn extending_into_the_next_phrase_plays_nothing_again() {
        let mut s = two_songs();
        s.play();
        s.run(40_000);
        s.cmd("8");
        s.run(30_000);
        assert!(!s.player().2, "paused after the next phrase");
        let seeks = s.p.lock().unwrap().seeks.len();
        s.cmd("move 0 4");
        s.run(1_000);
        let st = s.core.state();
        assert_eq!(st.beats, 36, "{st:?}");
        assert_eq!(st.status, "");
        assert_eq!(
            s.p.lock().unwrap().seeks.len(),
            seeks,
            "a seek for what's buffered"
        );
        // and again: still buffered
        s.cmd("move 0 4");
        s.run(1_000);
        assert_eq!(s.core.state().beats, 40);
        assert_eq!(s.p.lock().unwrap().seeks.len(), seeks);
    }

    /// Looping 8 bars just after a song began: only what's of this song, and it
    /// says so (it once took a beat of the song before).
    #[test]
    fn a_loop_at_a_songs_start_stays_in_the_song() {
        let mut s = two_songs();
        s.p.lock().unwrap().ms = 105_000.0;
        s.play();
        s.run(25_000); // song 1, 10 s in
        assert_eq!(s.player().0, 1);
        s.cmd("8");
        assert_eq!(s.core.mode_name(), "looping", "{}", s.status());
        assert!(
            s.status().starts_with("Only"),
            "{} {:?}",
            s.status(),
            s.core.state()
        );
        s.run(10_000);
        let h = heard_since(&s, 9_000);
        assert!(h.iter().all(|x| x.is_some_and(|x| x.0 == 1)), "{h:?}");
        assert!(s.core.state().loop_from >= 0);
    }

    /// The headphones disconnect: whatever plays stops, and stays stopped until played.
    #[test]
    fn headphones_that_disconnect_pause_the_music() {
        // live, in the buffer after a loop, and while a loop is being found
        for case in ["live", "tail", "finding"] {
            let mut s = two_songs();
            s.play();
            s.run(40_000);
            match case {
                "tail" => {
                    s.cmd("4");
                    s.run(20_000);
                    s.cmd("live");
                    s.run(500);
                }
                "finding" => {
                    s.held = Some(Vec::new());
                    s.cmd("4");
                }
                _ => {}
            }
            s.output_gone();
            if case == "finding" {
                s.finish_jobs();
            }
            s.run(5_000);
            assert!(!s.player().2, "{case}: the player is paused");
            assert_eq!(s.core.mode_name(), "live", "{case}");
            assert!(heard_since(&s, 4_500).iter().all(|h| h.is_none()), "{case}");
            s.play();
            s.run(3_000);
            assert!(s.now_heard().is_some(), "{case}: plays again");
        }
        // a loop is held where it is, and pausing an already held one changes nothing
        let mut s = two_songs();
        s.play();
        s.run(40_000);
        s.cmd("4");
        s.run(20_000);
        for _ in 0..2 {
            s.output_gone();
            s.run(3_000);
            let st = s.core.state();
            assert!(st.playing && st.held && !s.player().2, "{st:?}");
            assert!(s.now_heard().is_none());
        }
        s.cmd("playpause");
        s.run(500);
        assert!(s.now_heard().is_some());
    }

    /// `two_songs`, heard 3.5 s behind the player, which is asked often (as the deck does
    /// when its sound stops or starts).
    fn behind() -> Sim {
        let mut s = two_songs();
        s.behind = 7 * SR / 2;
        s.poll_ms = 100;
        s.play();
        s.run(20_000);
        s
    }

    /// The media key: it goes to the player, whatever is heard.
    fn media_key(s: &Sim) {
        let mut p = s.p.lock().unwrap();
        p.playing = !p.playing;
    }

    /// What's heard goes on from `ms` without a hole or a repeat (`slack`: ms), after at
    /// most `wait` ms of silence.
    fn goes_on(h: &[Option<(usize, i64)>], ms: i64, wait: i64) {
        let quiet = h.iter().take_while(|x| x.is_none()).count() as i64 * STEP_MS;
        assert!(quiet <= wait, "{quiet} ms of silence first");
        let mut at = ms;
        for x in h.iter().skip_while(|x| x.is_none()) {
            let x = x.expect("silence in the middle");
            assert!((x.1 - at - STEP_MS).abs() <= 20, "{} after {at}", x.1);
            at = x.1;
        }
    }

    /// Asked for on 2026-12-30: a media key pauses what's heard at once, not when the
    /// player's own pause has come through, and play goes on from what was buffered.
    #[test]
    fn a_media_key_pauses_live_at_once_and_plays_on_from_the_buffer() {
        // a moment, less and more than the delay, and longer than the buffer
        for (away, ours) in [
            (600, false),
            (2_000, false),
            (10_000, false),
            (400_000, false),
            (600, true),
            (10_000, true),
        ] {
            let mut s = behind();
            for _ in 0..3 {
                let press = |s: &mut Sim| {
                    if ours {
                        s.cmd("playpause"); // stemflow has the key itself
                    } else {
                        media_key(s);
                    }
                };
                press(&mut s);
                s.run(200);
                let last = s.heard.iter().rev().find_map(|h| h.1).unwrap().1;
                assert!(s.player().1 - last > 3_000, "it was behind");
                s.run(away - 200);
                let h = heard_since(&s, away - 200);
                assert!(h.iter().all(|x| x.is_none()), "{away}: {h:?}");
                assert!(!s.core.state().song_playing && !s.core.state().tail);
                press(&mut s);
                s.run(9_000);
                goes_on(&heard_since(&s, 9_000), last, 200);
                // and it's the live stream again, no later than it was
                assert!(!s.looper.tail_playing(), "{away}: live again");
                let late = s.player().1 - s.now_heard().unwrap().1;
                assert!((3_000..=4_000).contains(&late), "{away}: {late} ms behind");
            }
        }
    }

    /// Moved in the player while paused: what was buffered isn't wanted any more.
    #[test]
    fn moving_the_song_while_paused_drops_what_was_buffered() {
        for skip in [false, true] {
            for away in [500, 6_000] {
                let mut s = behind();
                media_key(&s);
                s.run(away);
                if skip {
                    s.p.lock().unwrap().skip();
                } else {
                    s.p.lock().unwrap().ms = 90_000.0;
                }
                s.run(500);
                media_key(&s);
                s.run(6_000);
                let h: Vec<_> = heard_since(&s, 6_000).into_iter().flatten().collect();
                let from = if skip { (1, 0) } else { (0, 90_000) };
                assert!(h.len() > 40, "{skip} {away}: {}", h.len());
                assert!(
                    h[0].0 == from.0 && (h[0].1 - from.1).abs() < 200,
                    "{skip} {away}: {:?}",
                    h[0]
                );
            }
        }
    }

    /// The last song ends, and the player says it's paused: the end is still heard.
    #[test]
    fn the_end_of_the_last_song_is_no_pause() {
        let mut s = behind();
        s.p.lock().unwrap().ms = 115_000.0;
        s.run(4_950);
        s.p.lock().unwrap().playing = false; // at its end
        s.run(3_400);
        let h = s.now_heard().expect("still heard");
        assert!(h.1 > 119_500, "{h:?}");
    }

    /// The media key in a loop: the player is paused under it, so the key plays it, but
    /// what's meant is the loop. It pauses where it is, and plays on from there.
    #[test]
    fn a_media_key_pauses_a_loop_and_plays_it_on() {
        let mut s = behind();
        s.run(20_000);
        s.cmd("4");
        s.run(20_000);
        assert!(!s.player().2);
        for _ in 0..3 {
            let was = s.now_heard().unwrap().1;
            media_key(&s);
            s.run(4_000);
            assert_eq!(s.core.mode_name(), "looping");
            let h = heard_since(&s, 3_700);
            assert!(h.iter().all(|x| x.is_none()), "{h:?}");
            assert!(!s.player().2, "the player stays paused");
            media_key(&s);
            s.run(300);
            let st = s.core.state();
            let on = s.now_heard().unwrap().1;
            let len = st.loop_to - st.loop_from;
            let went = (on - was).rem_euclid(len);
            assert!(went <= 600, "from {was} on to {on}");
            s.run(4_000);
            assert!(heard_since(&s, 4_000).iter().all(|x| x.is_some()));
            assert!(!s.player().2, "the player stays paused");
        }
        // and Live still goes on from the loop
        s.cmd("live");
        s.run(20_000);
        assert!(s.player().2 && s.now_heard().is_some());
        assert_eq!(s.core.mode_name(), "live");
    }

    /// ...while the player plays the next phrase unheard: the key pauses it. The loop
    /// pauses, and the phrase is fetched once it plays on.
    #[test]
    fn a_media_key_pauses_a_loop_that_is_fetching() {
        let mut s = behind();
        s.run(30_000);
        s.cmd("8");
        s.run(2_000);
        assert!(s.player().2 && s.core.waiting());
        media_key(&s);
        s.run(90_000); // (longer than a fetch gets)
        assert!(s.core.state().held && !s.player().2);
        assert!(heard_since(&s, 89_000).iter().all(|x| x.is_none()));
        media_key(&s);
        s.run(50_000);
        assert!(heard_since(&s, 49_500).iter().all(|x| x.is_some()));
        assert!(!s.core.state().held && !s.core.waiting() && !s.player().2);
        let st = s.core.state();
        s.cmd("move 32 32");
        s.run(500);
        assert!((s.core.state().loop_from - st.loop_to).abs() < 60);
    }

    /// Paused while the bars are being found: the loop waits for play.
    #[test]
    fn a_media_key_while_finding_holds_the_new_loop() {
        let mut s = behind();
        s.run(20_000);
        s.held = Some(Vec::new());
        s.cmd("4");
        s.run(500);
        media_key(&s);
        s.run(1_000);
        assert!(s.now_heard().is_none());
        s.finish_jobs();
        s.run(1_000);
        let st = s.core.state();
        assert!(st.playing && st.held && s.now_heard().is_none(), "{st:?}");
        s.cmd("playpause");
        s.run(500);
        assert!(s.now_heard().is_some());
    }

    /// Paused or seeked in the player while the buffer plays on after a loop: heard
    /// at once.
    #[test]
    fn pausing_or_seeking_the_player_after_live_is_heard_at_once() {
        for seek in [false, true] {
            let mut s = two_songs();
            s.play();
            s.run(40_000);
            s.cmd("4");
            s.run(20_000);
            s.cmd("live");
            s.run(3_000);
            if seek {
                s.p.lock().unwrap().ms = 90_000.0;
            } else {
                s.p.lock().unwrap().playing = false;
            }
            s.run(2_500);
            let h = heard_since(&s, 300);
            if seek {
                assert!(h.iter().all(|x| x.is_some_and(|x| x.1 > 90_000)), "{h:?}");
            } else {
                assert!(h.iter().all(|x| x.is_none()), "{h:?}");
            }
        }
    }

    /// Extending past what's buffered plays the song there (unheard: the loop plays
    /// on meanwhile), then the loop is the longer one, all of it one stretch.
    #[test]
    fn extending_past_the_buffer_plays_it_unheard() {
        let mut s = two_songs();
        s.play();
        s.run(40_000);
        s.cmd("4");
        s.run(15_000);
        let was = s.core.state();
        s.cmd("move 0 32");
        assert!(s.status().starts_with("Listening to"), "{}", s.status());
        let from = s.heard.len();
        s.run(45_000);
        let st = s.core.state();
        assert_eq!(st.beats, 48, "{st:?}");
        assert_eq!(st.status, "");
        let (lo, hi) = (was.loop_from, was.loop_from + 24_000);
        assert!(
            (st.loop_from - lo).abs() < 60 && (st.loop_to - hi).abs() < 60,
            "{st:?}"
        );
        // never the player's music meanwhile: only the loop, old or new
        let h: Vec<i64> = s.heard[from..]
            .iter()
            .filter_map(|h| h.1.map(|x| x.1))
            .collect();
        assert_eq!(h.len(), s.heard.len() - from, "silence heard");
        assert!(
            h.iter().all(|&ms| (lo - 100..hi + 100).contains(&ms)),
            "{:?}",
            h.iter().max()
        );
    }

    /// A loop left playing a while, then extended (on the Mac, 2026-11-23): the
    /// paused player's silence had pushed the loop out of the newest minute of the
    /// buffer, so finding the beats there again laid the loop on silence, out of
    /// the song map ("Can't tell where in the song this loop is", and Save failed).
    /// The loop must play on unchanged while the player fetches the new part.
    #[test]
    fn extending_after_a_long_loop_keeps_it_playing() {
        let mut s = two_songs();
        s.p.lock().unwrap().ms = 60_000.0;
        s.play();
        s.run(12_000);
        s.cmd("1");
        s.run(60_000);
        // a little longer: the player fetches the next phrase, far along the buffer
        s.cmd("move 0 2");
        s.run(15_000);
        let was = s.core.state();
        assert!(was.loop_from > 0, "{was:?}");
        // back past where the buffer began: the player plays it again
        s.cmd("move -16 0");
        assert!(s.status().starts_with("Listening to"), "{}", s.status());
        let from = s.heard.len();
        s.run(30_000);
        let st = s.core.state();
        assert_eq!(st.status, "", "{st:?}");
        assert_eq!(st.beats, 22, "{st:?}");
        assert!(
            (st.loop_from - (was.loop_from - 8_000)).abs() < 60
                && (st.loop_to - was.loop_to).abs() < 60,
            "{was:?} {st:?}"
        );
        // only the loop, old or new, never silence
        let h: Vec<i64> = s.heard[from..]
            .iter()
            .filter_map(|h| h.1.map(|x| x.1))
            .collect();
        assert_eq!(h.len(), s.heard.len() - from, "silence heard");
        assert!(h
            .iter()
            .all(|&ms| (st.loop_from - 100..st.loop_to + 100).contains(&ms)));
    }

    /// Minutes of loop: the paused player's silence fills the whole buffer, and a
    /// copy of its newest minute must not crash (it underflowed past 150 s).
    #[test]
    fn a_loop_left_playing_for_minutes_can_still_be_extended() {
        let mut s = Sim::new(vec![tune(0, 400, 120.0)]);
        s.p.lock().unwrap().ms = 60_000.0;
        s.play();
        s.run(12_000);
        s.cmd("4");
        s.run(200_000);
        s.cmd("move -16 0");
        s.run(30_000);
        let st = s.core.state();
        assert_eq!(st.status, "", "{st:?}");
        assert_eq!(st.beats, 32, "{st:?}");
        assert!(st.loop_from > 0, "{st:?}");
    }

    /// A long loop (37 s live on the Mac, 2026-11-23): the next phrase it fetched
    /// reached past what one minute of buffer holds, so the fetch never finished
    /// and the player played on unheard until it timed out, minutes later.
    #[test]
    fn a_long_loop_pauses_the_player_soon() {
        let mut s = Sim::new(vec![tune(0, 400, 120.0)]);
        s.play();
        s.run(80_000);
        s.cmd("16");
        assert_eq!(s.core.state().beats, 64);
        s.run(30_000);
        assert!(!s.player().2, "the player still plays, at {}", s.player().1);
        assert!(!s.core.waiting());
        assert!(s.core.paused_by_us());
    }

    /// Live while a loop waits for the player to open its song (a repair after a
    /// skip and a pause), then a pause in the player: the open was called off with
    /// Live, so the pause is the person's, and the buffer behind the player stops
    /// with it. (It was still taken as ours for the open's 6 s: the buffer played on.)
    #[test]
    fn a_pause_right_after_live_is_heard_at_once() {
        let mut s = two_songs();
        s.play();
        s.run(30_000);
        s.p.lock().unwrap().skip();
        s.run(1_500);
        s.p.lock().unwrap().playing = false;
        s.run(1_500);
        s.cmd("1");
        s.run(1_500);
        s.cmd("repair");
        s.run(1_500);
        s.cmd("live");
        s.run(1_500);
        assert!(s.core.state().tail, "the buffer plays on behind the player");
        s.p.lock().unwrap().playing = false;
        s.run(1_700);
        let h = heard_since(&s, 300);
        assert!(h.iter().all(|x| x.is_none()), "{h:?}");
    }

    /// Pause in a loop (asked for on the Mac, 2026-11-29): silence, the loop
    /// stays where it is, the player stays paused; Play goes on from there.
    #[test]
    fn a_loop_pauses_and_plays_on() {
        let mut s = two_songs();
        s.play();
        s.run(40_000);
        s.cmd("4");
        s.run(10_000);
        assert!(!s.player().2);
        s.cmd("playpause");
        s.run(3_000);
        let st = s.core.state();
        assert!(st.playing && st.held, "{st:?}");
        assert_eq!(s.core.mode_name(), "looping");
        assert!(
            heard_since(&s, 2_900).iter().all(|h| h.is_none()),
            "silence"
        );
        assert!(!s.player().2, "the player stays paused");
        let before = s.heard.iter().rev().find_map(|h| h.1).unwrap();
        s.cmd("playpause");
        s.run(100);
        let st = s.core.state();
        assert!(st.playing && !st.held, "{st:?}");
        let after = s.now_heard().unwrap();
        assert_eq!(after.0, before.0);
        assert!((after.1 - before.1).abs() < 200, "{before:?} -> {after:?}");
        assert!(!s.player().2);
        // an edit while paused keeps the pause (more bars too); From the top plays
        s.cmd("playpause");
        s.cmd("move 0 4");
        s.run(20_000);
        let st = s.core.state();
        assert!(st.held && st.beats == 20, "{st:?}");
        s.cmd("2");
        s.run(500);
        assert!(s.core.state().held && s.now_heard().is_none());
        s.cmd("top");
        s.run(500);
        assert!(!s.core.state().held && s.now_heard().is_some());
    }

    /// Saved, then another song, then recalled: the player goes back there and the
    /// same loop plays.
    #[test]
    fn a_bookmark_comes_back() {
        crate::bookmarks::use_test_state_dir();
        let mut s = two_songs();
        s.play();
        s.run(40_000);
        s.cmd("4");
        s.run(5_000);
        s.cmd("save Groove");
        let st = s.core.state();
        assert_eq!(st.status, "");
        let b = crate::bookmarks::all()
            .into_iter()
            .find(|b| b.name == "Groove")
            .unwrap();
        assert!((b.start_ms - st.loop_from).abs() < 50);
        s.cmd("live");
        s.p.lock().unwrap().skip();
        s.run(10_000);
        s.cmd(&format!("recall {}", b.created));
        s.run(30_000);
        let st = s.core.state();
        assert!(st.playing && st.status.is_empty(), "{st:?}");
        assert_eq!(s.player().0, 0, "back to the song");
        assert!(
            (st.loop_from - b.start_ms).abs() < 60 && (st.loop_to - b.end_ms).abs() < 60,
            "{st:?} {b:?}"
        );
        let h = heard_since(&s, 8_000);
        assert!(h.iter().all(
            |x| x.is_some_and(|x| x.0 == 0 && (b.start_ms - 60..b.end_ms + 60).contains(&x.1))
        ));
        // Again, with the player switching track once more after it opens the song
        // (Spotify on the Mac, 2026-11-23): the seek lands in the other song, which
        // is caught, and the song opened again.
        s.cmd("live");
        s.p.lock().unwrap().skip();
        s.run(10_000);
        s.p.lock().unwrap().drift = Some(1);
        s.cmd(&format!("recall {}", b.created));
        s.run(40_000);
        let st = s.core.state();
        assert!(st.playing && st.status.is_empty(), "{st:?}");
        assert_eq!(s.player().0, 0, "back to the song");
        assert_eq!(s.p.lock().unwrap().opens, 3, "opened again once");
        assert!(
            (st.loop_from - b.start_ms).abs() < 60 && (st.loop_to - b.end_ms).abs() < 60,
            "{st:?} {b:?}"
        );
        // And with it going to the next track before we seek (or the person
        // skipping then: the same to us): opened again too.
        s.cmd("live");
        s.p.lock().unwrap().skip();
        s.run(10_000);
        s.cmd(&format!("recall {}", b.created));
        s.run(1_100);
        assert_eq!(s.player().0, 0, "opened");
        s.p.lock().unwrap().skip();
        s.run(40_000);
        let st = s.core.state();
        assert!(st.playing && st.status.is_empty(), "{st:?}");
        assert_eq!(s.player().0, 0, "back to the song");
        assert_eq!(s.p.lock().unwrap().opens, 5, "opened again once");
        assert!(
            (st.loop_from - b.start_ms).abs() < 60 && (st.loop_to - b.end_ms).abs() < 60,
            "{st:?} {b:?}"
        );
        let _ = crate::bookmarks::remove(b.created);
    }

    /// A loop made on another device, whose song times run a little off ours: the
    /// first time, its beats are found here and the loop lands on them; after that
    /// how far off it is is known.
    #[test]
    fn a_loop_from_another_device_lands_on_the_beat() {
        crate::bookmarks::use_test_state_dir();
        let me = crate::bookmarks::device_id();
        for (n, off) in [(0, 180), (1, -140), (2, 0)] {
            let created = 1_500_000_000_000 + n;
            // beats every 500 ms here; there, `off` ms sooner
            let beats: Vec<f64> = (40..=72).map(|k| (k * 500 - off) as f64).collect();
            let theirs = serde_json::json!({
                "v": 2, "name": "From the phone", "mediaId": "sim:track:0", "title": "Song 0",
                "artist": "Sim", "startMs": 24_000 - off, "endMs": 32_000 - off,
                "bar1Ms": 24_000 - off, "meter": 4, "bars": 4, "created": created,
                "origin": "a phone", "beats": beats, "a": 8, "b": 24, "one": 8, "bpm": 120.0,
            });
            crate::bookmarks::merge(vec![theirs], &[], &me).unwrap();
            let kept = || {
                crate::bookmarks::all()
                    .into_iter()
                    .find(|b| b.created == created)
                    .unwrap()
            };
            let mut s = two_songs();
            s.p.lock().unwrap().skip();
            s.play();
            s.run(5_000);
            for _ in 0..2 {
                s.cmd(&format!("recall {created}"));
                s.run(45_000);
                let st = s.core.state();
                assert!(st.playing && st.status.is_empty(), "{st:?}");
                assert!(
                    (st.loop_from - 24_000).abs() < 30 && (st.loop_to - 32_000).abs() < 30,
                    "{off}: {st:?}"
                );
                let here = kept().here.expect("known now");
                assert!((here - off).abs() < 30, "{off}: {here}");
                s.cmd("live");
                s.run(2_000);
            }
            assert_eq!(kept().start_ms, 24_000 - off, "as it was made");
            crate::bookmarks::remove(created).unwrap();
        }
    }
}

/// Random sessions: what a person might do, in any order, with the rules checked
/// after every 50 ms.
#[cfg(test)]
mod random {
    use super::*;
    use proptest::prelude::*;

    #[derive(Clone, Debug)]
    pub enum Act {
        Loop(usize),
        Live,
        Top,
        Move(i64, i64),
        Repair,
        PlayPause,
        Wait(i64),
        /// In the player itself:
        Skip,
        Seek(i64),
        Pause,
        Play,
    }

    fn act() -> impl Strategy<Value = Act> {
        prop_oneof![
            3 => prop::sample::select(vec![1usize, 2, 4, 8]).prop_map(Act::Loop),
            2 => Just(Act::Live),
            1 => Just(Act::Top),
            3 => (-8i64..=4, -4i64..=16).prop_map(|(a, b)| Act::Move(a, b)),
            1 => Just(Act::Repair),
            1 => Just(Act::PlayPause),
            4 => (200i64..12_000).prop_map(Act::Wait),
            // a loop left playing a while: the paused player's silence fills the buffer
            1 => (60_000i64..200_000).prop_map(Act::Wait),
            1 => Just(Act::Skip),
            1 => (0i64..100_000).prop_map(Act::Seek),
            1 => Just(Act::Pause),
            1 => Just(Act::Play),
        ]
    }

    struct Rules {
        /// The person skipped to another song while a loop played: the loop stops.
        skipped_loop: Option<i64>,
        /// The person did something in the player at this time, while live: from a
        /// moment later, what's heard is the player.
        synced_after: Option<i64>,
        /// Since when a loop has left the player playing with nothing to wait for.
        idle_playing_since: Option<i64>,
        /// The loop playing now has had its place in the song.
        mapped: bool,
        /// Since when the player plays, live, and nothing is heard.
        silent_since: Option<i64>,
        /// The loop was paused as of the last step (whose block came before its events).
        held: bool,
        /// How far behind the player what's heard may be (ms): what was buffered plays on
        /// once a play is noticed, so each may add as long as the player goes unasked (a
        /// second here; the app asks at once, when it hears it).
        late: i64,
    }

    impl Rules {
        fn check(&mut self, s: &Sim, stepped: bool) -> Result<(), TestCaseError> {
            let mode = s.core.mode_name();
            let st = s.core.state();
            prop_assert_eq!(
                mode == "looping",
                s.looper.playing(),
                "the mode says looping exactly when a loop plays"
            );
            let heard = s.now_heard();
            let held = std::mem::replace(&mut self.held, st.held);
            if mode == "looping" && stepped && !st.held && !held {
                // a loop is music: never a pause in it, never before the song
                prop_assert!(heard.is_some(), "silence in a loop at {}", s.t);
                if st.loop_from >= 0 {
                    prop_assert!(st.loop_from >= -300, "a loop before the song: {:?}", st);
                }
            }
            // a loop the song map placed stays placed while it plays (after a long
            // loop, extending it laid it on silence: Mac, 2026-11-23)
            if mode != "looping" {
                self.mapped = false;
            } else if st.loop_from != -1 {
                self.mapped = true;
            } else if self.mapped && !s.core.waiting() {
                prop_assert!(false, "the loop left the song map at {}: {:?}", s.t, st);
            }
            let (cur, ms, playing) = s.player();
            // a loop never leaves the player playing unheard with nothing to wait for
            if mode == "looping" && playing && !s.core.waiting() {
                let since = *self.idle_playing_since.get_or_insert(s.t);
                // (the person may have played it: that's seen once the player has had
                // time to do what we last asked, and is asked again)
                prop_assert!(
                    s.t - since <= super::super::core::OURS_MS + s.poll_ms + 100,
                    "the player plays unheard under an idle loop since {since} (now {})",
                    s.t
                );
            } else {
                self.idle_playing_since = None;
            }
            if let Some(t0) = self.skipped_loop {
                if mode != "looping" {
                    self.skipped_loop = None;
                } else {
                    prop_assert!(
                        s.t <= t0 + s.poll_ms + 600,
                        "still looping at {} after a skip at {t0}",
                        s.t
                    );
                }
            }
            if mode != "live" {
                self.synced_after = None;
            }
            // whatever was paused, the player playing is heard in the end
            if mode == "live" && playing && heard.is_none() {
                let since = *self.silent_since.get_or_insert(s.t);
                prop_assert!(
                    s.t - since <= 8_000 + (s.behind * 1000 / SR) as i64,
                    "silence since {since}, with the player playing (now {})",
                    s.t
                );
            } else {
                self.silent_since = None;
            }
            // (as heard: with the live stream behind the player it isn't in step)
            if let Some(t0) = self.synced_after.filter(|_| stepped && s.behind == 0) {
                if s.t >= t0 + s.poll_ms + 600 {
                    match heard {
                        None => {
                            // (a moment of it as it starts: the stream may be a few blocks behind)
                            let quiet = self.silent_since.map_or(0, |t| s.t - t);
                            prop_assert!(
                                !playing || quiet < 200,
                                "silence while the player plays, at {}",
                                s.t
                            )
                        }
                        // (the block in which the next track began is heard as the
                        // last of the one before)
                        Some((i, _)) if i != cur && ms < 100 => {}
                        Some((i, h)) => {
                            prop_assert!(
                                playing,
                                "heard {i}/{h} with the player paused, at {}",
                                s.t
                            );
                            prop_assert_eq!(i, cur, "another song than the player's, at {}", s.t);
                            prop_assert!(
                                (h - ms).abs() <= self.late,
                                "heard {} but the player is at {}, at {}",
                                h,
                                ms,
                                s.t
                            );
                        }
                    }
                }
            }
            Ok(())
        }
    }

    pub fn session(acts: Vec<Act>) -> Result<(), TestCaseError> {
        session_behind(acts, 0)
    }

    /// ...with the live stream heard `behind` frames after the player.
    fn session_behind(acts: Vec<Act>, behind: usize) -> Result<(), TestCaseError> {
        let mut s = Sim::new(vec![
            tune(0, 300, 120.0),
            tune(1, 300, 96.0),
            tune(2, 300, 140.0),
        ]);
        s.behind = behind;
        s.play();
        s.run(30_000);
        let mut rules = Rules {
            skipped_loop: None,
            synced_after: None,
            idle_playing_since: None,
            mapped: false,
            silent_since: None,
            held: false,
            late: 1_200,
        };
        let trace = std::env::var("SIM_TRACE").is_ok();
        for a in acts {
            if trace {
                let st = s.core.state();
                eprintln!(
                    "SIM t={} {:?} mode={} player={:?} heard={:?} loop={}..{} tail={} status={:?}",
                    s.t,
                    a,
                    s.core.mode_name(),
                    s.player(),
                    s.now_heard(),
                    st.loop_from,
                    st.loop_to,
                    st.tail,
                    st.status
                );
            }
            // what the person does in the player (that changes anything)
            let was_playing = s.player().2;
            let was_tail = s.core.state().tail;
            let user = match a {
                Act::Skip => true,
                // a seek by less than the song map's tolerance can't be told from
                // playing on (nor heard): not the person's doing as far as the rules go
                Act::Seek(ms) => (ms - s.player().1).abs() > 1_000,
                Act::Pause => was_playing,
                Act::Play => !was_playing,
                _ => false,
            };
            match a {
                Act::Loop(n) => s.cmd(&n.to_string()),
                Act::Live => s.cmd("live"),
                Act::Top => s.cmd("top"),
                Act::Move(a, b) => s.cmd(&format!("move {a} {b}")),
                Act::Repair => s.cmd("repair"),
                Act::PlayPause => s.cmd("playpause"),
                Act::Wait(_) => {}
                Act::Skip => s.p.lock().unwrap().skip(),
                Act::Seek(ms) => s.p.lock().unwrap().ms = ms as f64,
                Act::Pause => s.p.lock().unwrap().playing = false,
                Act::Play => s.p.lock().unwrap().playing = true,
            }
            if user && matches!(a, Act::Play) {
                rules.late += s.poll_ms;
            }
            if matches!(a, Act::Pause | Act::PlayPause) && was_tail {
                // the buffer after a loop, as far behind as the loop was: it's kept
                rules.late = 100_000;
            }
            if user && s.core.mode_name() == "live" {
                rules.synced_after = Some(s.t);
            }
            // (a skip while the deck opens a song can't be told from the player
            // drifting to the next track, which the deck undoes once)
            if matches!(a, Act::Skip) && s.core.mode_name() == "looping" && !s.core.may_reopen() {
                rules.skipped_loop = Some(s.t);
            }
            if matches!(a, Act::Live | Act::Top | Act::Loop(_)) {
                rules.synced_after = None; // our own doing: the buffer may play on
                rules.skipped_loop = None; // a loop asked for after the skip
            }
            if matches!(a, Act::Loop(_)) {
                rules.mapped = false; // another loop
            }
            rules.check(&s, false)?;
            let wait = if let Act::Wait(ms) = a { ms } else { 1_500 };
            for _ in 0..wait / STEP_MS {
                s.step();
                rules.check(&s, true)?;
            }
        }
        Ok(())
    }

    /// Paused in what's still buffered after a loop, by its own button: it plays on from
    /// there, as far behind the player as the loop was (a random session, 2026-12-30).
    #[test]
    fn a_pause_after_a_loop_plays_on_from_the_buffer() {
        use Act::*;
        session(vec![Loop(1), Live, PlayPause, Play, Move(0, 0)]).unwrap();
    }

    /// Skipped while paused: told of once, not again when it plays (which dropped what
    /// was just buffered: a random session, 2026-12-30).
    #[test]
    fn a_skip_while_paused_is_told_once() {
        use Act::*;
        session(vec![
            PlayPause,
            Wait(7500),
            Play,
            Move(0, 15),
            Move(4, 7),
            Pause,
            Skip,
            PlayPause,
        ])
        .unwrap();
    }

    /// A loop's start moved back to before the player first said where it was: it fell
    /// out of the song map (a random session, 2026-12-30).
    #[test]
    fn a_loop_moved_back_to_the_first_sound_stays_in_the_song() {
        use Act::*;
        session(vec![
            Loop(8),
            Repair,
            Wait(550),
            Live,
            Loop(8),
            Move(-2, 15),
        ])
        .unwrap();
    }

    /// Skipped just after the deck sought in the song (the media key had played a loop on,
    /// and its next phrase was fetched again): the seek hid the skip, and the loop played
    /// on (found by a random session, 2026-12-30).
    #[test]
    fn a_skip_right_after_our_seek_is_a_skip() {
        use Act::*;
        let acts = vec![Loop(8), Pause, Move(0, 0), Play, Skip, Wait(11_340)];
        for first in [0, 200, 500, 700, 900] {
            let mut a = vec![Live, Wait(first)];
            a.extend(acts.clone());
            for behind in [0, 7 * SR / 2] {
                session_behind(a.clone(), behind).unwrap();
            }
        }
    }

    /// (found by a random session, 2026-12-27)
    #[test]
    fn a_loop_pressed_after_an_odd_one_isnt_silent() {
        use Act::*;
        session(vec![
            Wait(2550),
            Live,
            Loop(1),
            Play,
            Live,
            Move(1, 13),
            PlayPause,
            Loop(2),
        ])
        .unwrap();
    }

    /// A loop moved back to a song's first beat, a moment before its 0, fell out of
    /// the song map (so it couldn't be saved or extended). Found by these sessions.
    #[test]
    fn a_loop_from_a_songs_first_beat_stays_in_the_song() {
        session(vec![
            Act::Skip,
            Act::Skip,
            Act::Loop(1),
            Act::Loop(1),
            Act::Move(-1, 0),
        ])
        .unwrap();
    }

    /// (found by a random session, 2026-12-27)
    #[test]
    fn a_loop_extended_after_a_skip_and_a_pause_stays_in_the_song() {
        use Act::*;
        session(vec![
            Loop(1),
            Wait(6000),
            Skip,
            PlayPause,
            Wait(5250),
            Loop(2),
            Move(-6, 16),
            Wait(60_000),
        ])
        .unwrap();
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: std::env::var("SIM_CASES").ok().and_then(|v| v.parse().ok()).unwrap_or(12),
            max_shrink_iters: 40,
            ..ProptestConfig::default()
        })]
        #[test]
        fn random_sessions(acts in prop::collection::vec(act(), 4..14)) {
            session(acts)?;
        }
        #[test]
        fn random_sessions_heard_late(acts in prop::collection::vec(act(), 4..14)) {
            session_behind(acts, 7 * SR / 2)?;
        }
    }
}
