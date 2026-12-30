//! Bar-snapped looping of what was just heard: "loop the last 4 bars".
//!
//! The separated stems (target and band, so the mix levels still apply to a loop) go
//! into a ring buffer of the last few minutes as they are played. Asking for a loop
//! runs Beat This! once over the last minute (src/beats.rs: mel, network, steady
//! decoder), lays the bar lines, and picks the N bars that end at the bar line nearest
//! to the moment of the request. Everything is in the past, so nothing is predicted.
//!
//! The logits are kept: a different meter, half or double time, or another bar 1 is
//! a re-decode (milliseconds), not another network run. The loop's ends are beat
//! indices, so moving them always lands on a beat.
//!
//! Frame numbers count stem frames since the first push (44.1 kHz), the player's own
//! timeline for what it has played.

#![allow(dead_code)]

use crate::beats::{
    self, BeatModel, Decimator, Mel, Settings, DECIM_DELAY, FPS, FRAMES, HOP, MELS,
};
use crate::model::Separator;
use crate::stream::Streamer;
use crate::stretch::Stretch;
use anyhow::{bail, ensure, Result};
use std::sync::Mutex;

const RATE: usize = 44_100;
/// Minutes of stems kept for looping.
pub const KEEP_S: usize = 150;
/// Seconds of music kept through a longer pause than that, to play on with: more than
/// what's heard can be behind the source.
const KEPT_S: usize = 20;
/// Seconds analysed per request (two network runs).
const ANALYSE_S: usize = 60;
/// Crossfade at the loop point: the end fades into the audio just before the start,
/// so the wrap is as continuous as the music.
const XFADE: usize = RATE / 100;
/// Silence at least this long in the buffer is a paused source, skipped by the
/// tail after a loop or a pause (music never has a quarter second of exact zeros).
const GAP_SKIP: i64 = RATE as i64 / 4;
/// Fade when what's heard is paused, or plays on.
const FADE: usize = RATE / 100;
/// When a pause begins, the live stream waits this long before it's used up unheard: the
/// source may be heard to stop and start again at slightly different delays, and what
/// plays on afterwards can only join a live stream that isn't past it.
const PAUSE_SLACK: usize = RATE * 3 / 2;
/// Beat This! discards this many frames at either edge of a chunk.
const BORDER: usize = 6;

/// Values per frame, at most: target L R, band L R, then L R for each of a model's
/// extra stems (`control::MAX_EXTRAS`; vocals with bass, ...). Target + band + extras is
/// the mix. The buffers store only what the models so far needed (`Ring::ch`: 6 values,
/// target, band and one extra, until a model with more stems plays), so one- and
/// two-stem models cost what they always did.
const CH: usize = 2 * (2 + crate::stream::MAX_EXTRAS);
/// Values stored per frame before any model needed more.
const CH_MIN: usize = 6;
/// One frame of the stems (values past the stored ones are silence).
pub type Frame = [f32; CH];

/// Stems, interleaved, as i16 (half the memory of f32).
struct Ring {
    data: Vec<i16>,
    /// values stored per frame (CH_MIN..=CH)
    ch: usize,
    cap: usize,
    total: u64,
    /// frames in the last block pushed: how bursty the arrivals are
    last_push: usize,
    /// The frame after the last one with any sound: a paused source keeps adding
    /// exact zeros after it.
    sound_end: u64,
}

fn to_i16(x: f32) -> i16 {
    (x.clamp(-1.0, 1.0) * 32767.0) as i16
}

fn frame_of(d: &[i16]) -> Frame {
    let s = 1.0 / 32767.0;
    std::array::from_fn(|c| d.get(c).map_or(0.0, |&x| x as f32 * s))
}

/// Interleaved stereo stems (an extra may be empty, or missing) into frame `i`'s
/// `dst.len()` values.
fn put(dst: &mut [i16], bass: &[f32], band: &[f32], extras: &[&[f32]], i: usize) {
    let z = [0f32; 2];
    let st = |x: &[f32]| -> [f32; 2] {
        let v = x.get(2 * i..2 * i + 2).unwrap_or(&z);
        [v[0], v[1]]
    };
    for (c, d) in dst.iter_mut().enumerate() {
        let v = match c {
            0 | 1 => bass[2 * i + c],
            2 | 3 => band[2 * i + c - 2],
            c => extras.get(c / 2 - 2).map_or(0.0, |e| st(e)[c % 2]),
        };
        *d = to_i16(v);
    }
}

/// `data` (frames of `from` values) as frames of `to` values, the new ones silent.
fn widen(data: &[i16], from: usize, to: usize) -> Vec<i16> {
    let mut out = vec![0; data.len() / from * to];
    for (src, dst) in data.chunks(from).zip(out.chunks_mut(to)) {
        dst[..from].copy_from_slice(src);
    }
    out
}

impl Ring {
    fn new(frames: usize) -> Self {
        Ring {
            data: vec![0; CH_MIN * frames],
            ch: CH_MIN,
            cap: frames,
            total: 0,
            last_push: 0,
            sound_end: 0,
        }
    }

    fn push(&mut self, bass: &[f32], band: &[f32], extras: &[&[f32]]) {
        // a model with more stems than the buffer holds: make room (the past keeps its
        // stems, the new ones silent there)
        let need = (4 + 2 * extras.len()).clamp(CH_MIN, CH);
        if need > self.ch {
            self.data = widen(&self.data, self.ch, need);
            self.ch = need;
        }
        let ch = self.ch;
        let n = bass.len() / 2;
        for i in 0..n {
            let k = ch * ((self.total as usize + i) % self.cap);
            put(&mut self.data[k..k + ch], bass, band, extras, i);
            if self.data[k..k + ch].iter().any(|&x| x != 0) {
                self.sound_end = self.total + i as u64 + 1;
            }
        }
        self.total += n as u64;
        self.last_push = n;
    }

    /// Frames [from, to), which it must have.
    fn copy(&self, from: u64, to: u64) -> Clip {
        let ch = self.ch;
        let mut data = Vec::with_capacity(ch * (to - from) as usize);
        for f in from..to {
            let k = ch * (f as usize % self.cap);
            data.extend_from_slice(&self.data[k..k + ch]);
        }
        Clip { from, data, ch }
    }

    fn oldest(&self) -> u64 {
        self.total.saturating_sub(self.cap as u64)
    }

    /// Frame `f`; silence outside what is kept.
    fn at(&self, f: i64) -> Frame {
        if f < self.oldest() as i64 || f >= self.total as i64 {
            return [0.0; CH];
        }
        let k = self.ch * (f as usize % self.cap);
        frame_of(&self.data[k..k + self.ch])
    }
}

/// A copy of the analysed minute: the loop plays from it, so the ring can keep
/// filling (or fill with the silence of a paused source) for as long as the loop plays.
#[derive(Clone)]
struct Clip {
    from: u64,
    data: Vec<i16>,
    /// values per frame (the ring's when it was taken)
    ch: usize,
}

impl Clip {
    fn frames(&self) -> usize {
        self.data.len() / self.ch
    }

    /// Whether it has the music of frames [from, to].
    fn holds(&self, from: f64, to: f64) -> bool {
        from >= self.from as f64 && to <= self.music_end() as f64
    }

    /// The frame after the last one with any sound: a paused source leaves exact
    /// zeros at the end of the buffer.
    fn music_end(&self) -> u64 {
        let n = self.frames();
        let last = (0..n).rev().find(|&i| {
            self.data[self.ch * i..self.ch * (i + 1)]
                .iter()
                .any(|&x| x != 0)
        });
        self.from + last.map_or(0, |i| i as u64 + 1)
    }

    fn at(&self, f: i64) -> Frame {
        let i = f - self.from as i64;
        if i < 0 || i as usize >= self.frames() {
            return [0.0; CH];
        }
        let k = self.ch * i as usize;
        frame_of(&self.data[k..k + self.ch])
    }
}

/// Frame `v` into frame `i` of the interleaved stereo outputs (an extra's buffer may be
/// empty when the caller doesn't take it; extras past the given ones are dropped).
fn write(v: &Frame, i: usize, bass: &mut [f32], band: &mut [f32], extras: &mut [Vec<f32>]) {
    bass[2 * i] = v[0];
    bass[2 * i + 1] = v[1];
    band[2 * i] = v[2];
    band[2 * i + 1] = v[3];
    for (j, e) in extras
        .iter_mut()
        .enumerate()
        .take(crate::stream::MAX_EXTRAS)
    {
        if e.len() >= 2 * i + 2 {
            e[2 * i] = v[4 + 2 * j];
            e[2 * i + 1] = v[5 + 2 * j];
        }
    }
}

/// The mix (all stems) of a frame, stereo.
fn mixed(v: &Frame) -> [f32; 2] {
    let mut m = [0.0; 2];
    for (c, x) in v.iter().enumerate() {
        m[c % 2] += x;
    }
    m
}

/// Nothing was playing: the source's mix is silent. Not that every stem is zero: where a
/// pause begins and ends the model still sees music, and what it puts in one stem it takes
/// out of another. (Rounding leaves up to 1 per stem.)
fn silent(v: &Frame) -> bool {
    mixed(v)
        .iter()
        .all(|x| x.abs() * 32767.0 <= (CH / 2) as f32 + 0.5)
}

/// The network's view of the analysed stretch, kept for re-decoding.
struct Analysis {
    /// stem frame of 50 fps frame 0
    origin: f64,
    beat: Vec<f32>,
    down: Vec<f32>,
}

impl Analysis {
    fn frame_to_stem(&self, t_s: f64) -> f64 {
        self.origin + t_s * RATE as f64
    }
}

/// The decoded beats over the analysed stretch.
#[derive(Clone)]
struct Grid {
    beats: Vec<f64>,
    bar: Vec<bool>,
    meter: usize,
    bpm: f32,
}

struct State {
    analysis: Option<Analysis>,
    clip: Option<Clip>,
    /// Buffer frames that aren't continuous song audio (a seek, a pause, skipped
    /// input, another track): a loop may not span one.
    gaps: Vec<(i64, i64)>,
    /// counts writes of separated audio (see `with_fresh_clip`)
    stem_gen: u64,
    /// Buffer frames holding the plain mix (in the band's place), not separated yet.
    plain: Vec<(i64, i64)>,
    settings: Settings,
    grid: Option<Grid>,
    /// the loop is beats[a]..beats[b]
    a: usize,
    b: usize,
    playing: bool,
    /// Paused by the person: the loop (or the tail) stays where it is, silent.
    held: bool,
    /// What was read last had its sound, not a pause's silence (see `read`).
    loud: bool,
    /// frames into the loop
    pos: usize,
    click: bool,
    /// set while a request is being analysed
    finding: bool,
    /// After a loop: playing on from the buffer at this frame (see `go_live`).
    tail: Option<i64>,
    /// the tail ran out of audio: silence until a margin has built up again
    tail_wait: bool,
    /// how far the tail has looked for the end of a silent gap
    scanned: i64,
    /// The buffer's total when the tail last read, and how many frames it has read since
    /// that grew.
    seen: i64,
    since_push: i64,
    /// The tail follows a loop, not a pause of the live stream.
    after_loop: bool,
    /// The tail may turn into the live stream from this frame on: past the source's own
    /// pause, which live would play as the silence it was.
    rejoin: Option<i64>,
    /// The next frame of the live stream, as the player counts (see `follow`).
    live: Option<i64>,
    /// Live frames left to wait at the start of a pause (see PAUSE_SLACK), and how many
    /// it has waited: made up for if the tail goes without joining the live stream.
    slack: usize,
    owed: usize,
    /// What's still to be heard after a pause so long that the buffer is losing it.
    kept: Option<Clip>,
    /// Practice speed (1 = as recorded), transposition in semitones, and whether a
    /// slower speed keeps the pitch (else it drops with the speed, like tape).
    speed: f32,
    semis: f32,
    keep_pitch: bool,
    /// The stretcher while speed or pitch is changed, and its output not yet played:
    /// CH + 1 values per frame (the stems, then the click).
    stretch: Option<Stretch>,
    /// values per frame the stretcher runs on (the clip's)
    stretch_ch: usize,
    fifo: Vec<f32>,
    frac: f64,
}

/// The shift (frames) that puts `beats` where the network heard beats most surely: at
/// most 0.35 s, or a bit under half a beat, past which it would be the beat beside.
fn beat_offset(an: &Analysis, beats: &[f64]) -> Option<f64> {
    let rate = RATE as f64;
    let mut gaps: Vec<f64> = beats.windows(2).map(|w| w[1] - w[0]).collect();
    gaps.sort_by(f64::total_cmp);
    let gap = *gaps.get(gaps.len() / 2)?;
    // how sure the network is of a beat at stem frame `f`
    let at = |f: f64| {
        let x = (f - an.origin) / rate * beats::FPS as f64;
        let (i, w) = (x.floor(), x - x.floor());
        let p = |i: f64| {
            let l = if i >= 0.0 {
                an.beat.get(i as usize)
            } else {
                None
            };
            l.map(|&l| 1.0 / (1.0 + (-l as f64).exp()))
        };
        Some(p(i)? * (1.0 - w) + p(i + 1.0)? * w)
    };
    let score = |d: f64| {
        let v: Vec<f64> = beats.iter().filter_map(|&b| at(b + d)).collect();
        if v.len() >= 4 && 2 * v.len() > beats.len() {
            v.iter().sum::<f64>() / v.len() as f64
        } else {
            0.0
        }
    };
    let step = 0.005 * rate;
    let most = ((0.35 * rate).min(0.45 * gap) / step) as i64;
    let s: Vec<(f64, f64)> = (-most..=most)
        .map(|k| (k as f64 * step, score(k as f64 * step)))
        .collect();
    let best = s.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1))?;
    if best.1 < 0.3 {
        return None;
    }
    // the middle of the peak, finer than the network's 20 ms
    let near = s.iter().filter(|x| (x.0 - best.0).abs() <= 0.04 * rate);
    let (sum, w) = near.fold((0.0, 0.0), |(a, w), x| (a + x.0 * x.1, w + x.1));
    Some(sum / w)
}

impl State {
    /// The buffer frame the loop or the tail is at.
    fn position(&self) -> Option<i64> {
        if !self.playing {
            return self.tail;
        }
        let g = self.grid.as_ref()?;
        Some(g.beats[self.a].round() as i64 + self.pos as i64)
    }

    /// The loop's own tempo: the grid's is the whole analysed minute's, which can
    /// hold the song before (at another tempo).
    fn loop_bpm(&self) -> f32 {
        let Some(g) = self.grid.as_ref() else {
            return 0.0;
        };
        let span = g.beats[self.b] - g.beats[self.a];
        if self.b > self.a && span > 0.0 {
            (60.0 * RATE as f64 * (self.b - self.a) as f64 / span) as f32
        } else {
            g.bpm
        }
    }

    /// The pitch multiplier for the stretcher.
    fn transpose(&self) -> f32 {
        2f32.powf(self.semis / 12.0) * if self.keep_pitch { 1.0 } else { self.speed }
    }

    fn plain(&self) -> bool {
        (self.speed - 1.0).abs() < 1e-3 && (self.transpose() - 1.0).abs() < 1e-4
    }

    /// The loop's position changed: the stretcher starts again from there.
    fn resync(&mut self) {
        self.stretch = None;
        self.fifo.clear();
        self.frac = 0.0;
    }
}

/// Frame `p` of a loop `len` frames long starting at `start`: near the end it fades
/// into the audio leading up to the start, so the wrap is as continuous as the music.
fn loop_frame(clip: &Clip, start: i64, len: usize, p: usize) -> Frame {
    let mut v = clip.at(start + p as i64);
    if p >= len - XFADE {
        let w = (p - (len - XFADE)) as f32 / XFADE as f32;
        let u = clip.at(start - (len - p) as i64);
        for c in 0..CH {
            v[c] = (1.0 - w) * v[c] + w * u[c];
        }
    }
    v
}

/// The first beat at or after `a`, a whole number of bars on, from which beats
/// `..=b` are clear of every gap; None if not even the last bar is.
fn clear_of_gaps(
    beats: &[f64],
    gaps: &[(i64, i64)],
    a: usize,
    b: usize,
    meter: usize,
) -> Option<usize> {
    let to = beats[b].round() as i64;
    let mut a = a;
    while a < b {
        let from = beats[a].round() as i64;
        if !gaps.iter().any(|&(s, e)| s < to && e > from) {
            return Some(a);
        }
        a += meter.max(1);
    }
    None
}

/// Audio the tail has in hand when it goes on after a pause or after running out, beyond
/// when the next block is due: how late that block may come without a hole.
const TAIL_MARGIN: usize = 3 * RATE / 20;

/// Output frames per stretcher call.
const STRETCH_BLOCK: usize = 512;

pub struct Looper {
    ring: Mutex<Ring>,
    net: Mutex<Box<dyn BeatModel>>,
    mel: Mel,
    state: Mutex<State>,
    clicks: [Vec<f32>; 2],
}

/// What the loop view draws (frames are stem frames).
pub struct View {
    pub playing: bool,
    pub finding: bool,
    pub bpm: f32,
    pub meter: usize,
    pub bars: usize,
    pub from: f64,
    pub to: f64,
    pub start: f64,
    pub end: f64,
    pub playhead: f64,
    pub a: usize,
    pub b: usize,
    /// (frame, is a bar line, beat index) for the beats in view
    pub beats: Vec<(f64, bool, usize)>,
    /// peak level per bin across the view, 0..1
    pub peaks: Vec<f32>,
}

fn click_sound(freq: f64) -> Vec<f32> {
    let n = RATE * 4 / 100;
    (0..n)
        .map(|i| {
            let t = i as f64 / RATE as f64;
            ((2.0 * std::f64::consts::PI * freq * t).sin() * (-t * 90.0).exp()) as f32
        })
        .collect()
}

impl Looper {
    pub fn new(net: Box<dyn BeatModel>) -> Self {
        Looper {
            ring: Mutex::new(Ring::new(KEEP_S * RATE)),
            net: Mutex::new(net),
            mel: Mel::new(),
            state: Mutex::new(State {
                analysis: None,
                clip: None,
                gaps: Vec::new(),
                stem_gen: 0,
                plain: Vec::new(),
                settings: Settings::default(),
                grid: None,
                a: 0,
                b: 0,
                playing: false,
                held: false,
                pos: 0,
                click: false,
                finding: false,
                tail: None,
                loud: true,
                seen: 0,
                since_push: 0,
                after_loop: false,
                rejoin: None,
                live: None,
                slack: 0,
                owed: 0,
                kept: None,
                tail_wait: false,
                scanned: 0,
                speed: 1.0,
                semis: 0.0,
                keep_pitch: true,
                stretch: None,
                stretch_ch: 0,
                fifo: Vec::new(),
                frac: 0.0,
            }),
            clicks: [click_sound(1000.0), click_sound(1700.0)],
        }
    }

    /// Interleaved stereo stems, in play order, every frame (`extras`: a multi-stem
    /// model's other stems, none for a one-stem model).
    pub fn push(&self, bass: &[f32], band: &[f32], extras: &[&[f32]]) {
        let mut st = self.state.lock().unwrap();
        let mut ring = self.ring.lock().unwrap();
        // Paused for minutes: the buffer is about to lose what plays when it's over.
        if let Some(c) = st.tail.filter(|_| st.held && !st.playing) {
            let next = (ring.total as usize + bass.len() / 2).saturating_sub(ring.cap);
            if st.kept.is_none() && next as i64 > c && c >= ring.oldest() as i64 {
                let to = ring.sound_end.min(c as u64 + (KEPT_S * RATE) as u64);
                let to = to.max(c as u64);
                st.kept = Some(ring.copy(c as u64, to));
            }
        }
        drop(st);
        ring.push(bass, band, extras);
    }

    /// Frame `f` of the buffer.
    #[cfg(test)]
    pub fn frame(&self, f: i64) -> Frame {
        self.ring.lock().unwrap().at(f)
    }

    pub fn total(&self) -> u64 {
        self.ring.lock().unwrap().total
    }

    /// The frame after the last one pushed with any sound in it (while the source is
    /// paused, `total` runs on with silence).
    pub fn sound_end(&self) -> u64 {
        self.ring.lock().unwrap().sound_end
    }

    /// Analyse the last minute and loop the `bars` bars ending at the bar line nearest
    /// to stem frame `press`. Blocks for the network runs (about a second each on a
    /// phone CPU); playback carries on meanwhile.
    pub fn find(&self, press: u64, bars: usize, s: Settings) -> Result<()> {
        self.state.lock().unwrap().finding = true;
        let r = self.find_inner(press, bars, s);
        self.state.lock().unwrap().finding = false;
        r
    }

    fn find_inner(&self, press: u64, bars: usize, s: Settings) -> Result<()> {
        let clip = self.snapshot();
        let an = self.analyse(&clip)?;
        let (mut st, old_clip) = self.with_fresh_clip();
        // a find that fails leaves the loop (if any) as it was, playing from its copy
        let before = (st.settings, st.analysis.take(), st.grid.clone());
        st.settings = s;
        st.analysis = Some(an);
        self.decode(&mut st);
        let r = Self::place(&mut st, press, bars);
        if r.is_err() {
            (st.settings, st.analysis, st.grid) = before;
            if st.grid.is_some() {
                st.clip = old_clip;
            }
        }
        r
    }

    /// The loop on a freshly decoded grid: `bars` bars ending at the bar line
    /// nearest to `press`.
    fn place(st: &mut State, press: u64, bars: usize) -> Result<()> {
        let g = st.grid.as_ref().unwrap();
        ensure!(g.beats.len() > 2, "no beat found");
        // The bar line nearest to the press ends the loop; not one in the silence
        // after the music stopped (a paused player), where the beats only go on.
        let music = st.clip.as_ref().map_or(f64::MAX, |c| c.music_end() as f64);
        let b = (0..g.beats.len())
            .filter(|&i| g.bar[i] && g.beats[i] <= music)
            .min_by(|&i, &j| {
                (g.beats[i] - press as f64)
                    .abs()
                    .total_cmp(&(g.beats[j] - press as f64).abs())
            })
            .unwrap_or(g.beats.len() - 1);
        let a = b.saturating_sub(bars.max(1) * g.meter);
        ensure!(b > a, "no bars found");
        // Only one unbroken play of the song: a loop pressed just after the next track
        // began (or a seek) would reach back across it. Fewer bars then, or none yet.
        let a = clear_of_gaps(&g.beats, &st.gaps, a, b, g.meter).ok_or_else(|| {
            anyhow::anyhow!("not enough of this song yet: loop again in a few seconds")
        })?;
        st.a = a;
        st.b = b;
        st.pos = 0;
        st.resync();
        st.playing = true;
        st.tail = None;
        st.resync();
        Ok(())
    }

    /// The state, with a copy of the buffer newer than any separated audio written
    /// so far. A copy taken before an analysis can't be used after it: what was
    /// separated meanwhile wouldn't be in it, though it's marked as done. With the
    /// copy it replaced: the loop plays from that, so a change that fails puts it back.
    fn with_fresh_clip(&self) -> (std::sync::MutexGuard<'_, State>, Option<Clip>) {
        loop {
            let gen = self.state.lock().unwrap().stem_gen;
            let clip = self.snapshot();
            let mut st = self.state.lock().unwrap();
            if st.stem_gen == gen {
                let old = st.clip.replace(clip);
                return (st, old);
            }
        }
    }

    /// A copy of the newest minute of music in the buffer, to loop from: up to where
    /// the sound stops (the silence of a paused source would push the music the loop
    /// needs out of the minute).
    fn snapshot(&self) -> Clip {
        let ring = self.ring.lock().unwrap();
        // a second of the silence too, for a loop that ends as the music does
        let to = (ring.sound_end + RATE as u64).min(ring.total);
        // (none of it, once the silence of a long pause has filled the whole ring)
        let from = to
            .saturating_sub((ANALYSE_S * RATE) as u64)
            .max(ring.oldest())
            .min(to);
        ring.copy(from, to)
    }

    /// Beat This! over a clip's mono mix.
    fn analyse(&self, clip: &Clip) -> Result<Analysis> {
        let from = clip.from;
        let mono: Vec<f32> = (0..clip.frames())
            .map(|i| {
                let m = mixed(&clip.at(from as i64 + i as i64));
                0.5 * (m[0] + m[1])
            })
            .collect();
        ensure!(
            mono.len() >= 6 * RATE,
            "not enough audio yet ({:.0} s)",
            mono.len() as f32 / RATE as f32
        );
        let mut x22 = Vec::with_capacity(mono.len() / 2 + 1);
        Decimator::new().push(&mono, &mut x22);
        let spect = self.mel.spect_any(&x22);
        let (beat, down) = self.logits(&spect)?;
        // 22.05 kHz sample k is stem frame from + 2k - delay
        let origin = from as f64 - DECIM_DELAY as f64;
        Ok(Analysis { origin, beat, down })
    }

    /// The newest minute as heard (the stems mixed back), interleaved stereo: for
    /// debugging the beat tracker on what the phone captured.
    pub fn recent_mix(&self) -> Vec<f32> {
        let clip = self.snapshot();
        let mut out = Vec::with_capacity(2 * clip.frames());
        for i in 0..clip.frames() {
            let m = mixed(&clip.at(clip.from as i64 + i as i64));
            out.extend_from_slice(&m);
        }
        out
    }

    /// The decoder's view of the last analysis (see `beats::explain`).
    pub fn explain(&self) -> String {
        let st = self.state.lock().unwrap();
        st.analysis.as_ref().map_or_else(String::new, |an| {
            beats::explain(&an.beat, &an.down, &st.settings)
        })
    }

    /// The beats around the loop, `pad` bars either side, to keep with a bookmark:
    /// (beat frames, the loop's ends and a bar line as indices into them, meter, bpm).
    pub fn grid_around(&self, pad: usize) -> Option<(Vec<f64>, usize, usize, usize, usize, f32)> {
        let st = self.state.lock().unwrap();
        let g = st.grid.as_ref()?;
        let lo = st.a.saturating_sub(pad * g.meter);
        let hi = (st.b + pad * g.meter).min(g.beats.len() - 1);
        let one = (st.a..=st.b).find(|&i| g.bar[i]).unwrap_or(st.a);
        Some((
            g.beats[lo..=hi].to_vec(),
            st.a - lo,
            st.b - lo,
            one - lo,
            g.meter,
            st.loop_bpm(),
        ))
    }

    /// Loop beats `a`..`b` of a grid kept from before (a recalled bookmark): no
    /// analysis, only a copy of the buffer, which must hold the beats by now. The
    /// network runs later only if the meter or feel is changed.
    #[allow(clippy::too_many_arguments)]
    pub fn lay(
        &self,
        beats: Vec<f64>,
        a: usize,
        b: usize,
        one: usize,
        meter: usize,
        bpm: f32,
        feel: f32,
    ) -> Result<()> {
        let meter = meter.max(1);
        ensure!(a < b && b < beats.len(), "bad grid");
        let clip = self.snapshot();
        let (lo, hi) = (
            clip.from as f64,
            (clip.from as usize + clip.frames()) as f64,
        );
        ensure!(
            beats[a] - XFADE as f64 >= lo && beats[b] <= hi,
            "the loop isn't in the buffer"
        );
        let bar = (0..beats.len())
            .map(|k| (k + meter - one % meter).is_multiple_of(meter))
            .collect();
        let (mut st, _) = self.with_fresh_clip();
        st.settings.meter = meter;
        st.settings.feel = feel;
        st.analysis = None;
        st.grid = Some(Grid {
            beats,
            bar,
            meter,
            bpm,
        });
        st.a = a;
        st.b = b;
        st.pos = 0;
        st.playing = true;
        st.tail = None;
        st.resync();
        Ok(())
    }

    /// How much later (frames) the beats are heard here than `beats` says: those of a
    /// loop saved on another device, whose player and capture run a little early or
    /// late against ours. Runs the beat network. None if they don't fit what's heard.
    pub fn offset_of(&self, beats: &[f64]) -> Result<Option<f64>> {
        let clip = self.snapshot();
        let an = self.analyse(&clip)?;
        Ok(beat_offset(&an, beats))
    }

    /// Take a fresh copy of the buffer and its beats, keeping the loop where it is
    /// (same start, length in beats, and bar 1) and playing on undisturbed: then
    /// edits into what was buffered since need no analysis. Near the loop's tempo.
    /// False without a loop, or if the copy reaches no further.
    pub fn refresh(&self) -> Result<bool> {
        let (start, end, len, one, bpm, heard0) = {
            let st = self.state.lock().unwrap();
            let (Some(g), Some(c)) = (st.grid.as_ref(), st.clip.as_ref()) else {
                return Ok(false);
            };
            let one = (st.a..st.b).find(|&i| g.bar[i]).unwrap_or(st.a);
            let raw = st.loop_bpm() / st.settings.feel.max(0.25);
            let b = st.b.min(g.beats.len() - 1);
            (
                g.beats[st.a],
                g.beats[b],
                st.b - st.a,
                g.beats[one],
                raw,
                c.music_end(),
            )
        };
        let clip = self.snapshot();
        if clip.music_end() <= heard0 + RATE as u64 {
            return Ok(false);
        }
        // After a long loop the newest minute may not reach back to it any more (the
        // paused player's silence, then what it played for us since): nothing there
        // to move the loop to, and laying it there would play silence.
        if !clip.holds(start.min(one) - XFADE as f64, end) {
            return Ok(false);
        }
        let an = self.analyse(&clip)?;
        let (mut st, old_clip) = self.with_fresh_clip();
        if st.grid.is_none() {
            return Ok(false); // the loop went meanwhile
        }
        let old = st.settings;
        let before = (st.analysis.take(), st.grid.clone());
        st.settings.min_bpm = bpm * 0.85;
        st.settings.max_bpm = bpm * 1.18;
        st.analysis = Some(an);
        self.decode(&mut st);
        st.settings.min_bpm = old.min_bpm;
        st.settings.max_bpm = old.max_bpm;
        // the loop as it was (and the copy it plays from), if the new beats would
        // put it across a gap or out of the copy
        if !self.relay(&mut st, start, len, one) {
            (st.analysis, st.grid) = before;
            st.clip = old_clip;
            return Ok(false);
        }
        Ok(true)
    }

    /// The loop on fresh beats: the beat nearest `start`, `len` beats long, bar 1 the
    /// beat nearest `one`. False if that runs across a gap.
    fn relay(&self, st: &mut State, start: f64, len: usize, one: f64) -> bool {
        let g = st.grid.as_mut().unwrap();
        let near = |t: f64| {
            (0..g.beats.len())
                .min_by(|&i, &j| (g.beats[i] - t).abs().total_cmp(&(g.beats[j] - t).abs()))
                .unwrap_or(0)
        };
        let (a, one) = (near(start), near(one));
        let b = (a + len).min(g.beats.len() - 1);
        let m = g.meter;
        for (k, f) in g.bar.iter_mut().enumerate() {
            *f = (k + m - one % m).is_multiple_of(m);
        }
        // keep the playhead on the same music
        let shift = g.beats[a] - start;
        let held = st
            .clip
            .as_ref()
            .is_some_and(|c| c.holds(g.beats[a] - XFADE as f64, g.beats[b]));
        if b <= a || !held || !self.spans_music(st, a, b) {
            return false;
        }
        st.a = a;
        st.b = b;
        st.pos = (st.pos as f64 - shift).max(0.0) as usize;
        true
    }

    /// The phrase after the loop: as many beats, starting where the loop ends, with a
    /// bar line there. The buffer must have heard all of it (it can, if the source
    /// played on after the loop was made); then the newest minute is analysed again
    /// and the loop moves. Ok(false) if the buffer doesn't reach far enough yet.
    pub fn next_phrase(&self) -> Result<bool> {
        let (end, span, len, meter) = {
            let st = self.state.lock().unwrap();
            let Some(g) = st.grid.as_ref() else {
                return Ok(false);
            };
            (
                g.beats[st.b],
                g.beats[st.b] - g.beats[st.a],
                st.b - st.a,
                g.meter,
            )
        };
        let clip = self.snapshot();
        let heard = clip.music_end() as f64;
        if !clip.holds(end - XFADE as f64, end + span + 0.3 * RATE as f64) {
            return Ok(false);
        }
        self.state.lock().unwrap().finding = true;
        let an = self.analyse(&clip);
        let (mut st, old_clip) = self.with_fresh_clip();
        st.finding = false;
        let an = match an {
            Ok(an) => an,
            Err(e) => {
                st.clip = old_clip;
                return Err(e);
            }
        };
        // the loop as it was, if the next phrase can't be laid
        let before = (st.settings.meter, st.analysis.take(), st.grid.clone());
        st.settings.meter = meter;
        st.analysis = Some(an);
        self.decode(&mut st);
        let g = st.grid.as_mut().unwrap();
        let a = (0..g.beats.len())
            .min_by(|&i, &j| {
                (g.beats[i] - end)
                    .abs()
                    .total_cmp(&(g.beats[j] - end).abs())
            })
            .unwrap_or(0);
        let b = a + len;
        if b >= g.beats.len() || g.beats[b] > heard {
            (st.settings.meter, st.analysis, st.grid) = before;
            st.clip = old_clip;
            bail!("the next phrase isn't in the buffer");
        }
        let m = g.meter;
        for (k, f) in g.bar.iter_mut().enumerate() {
            *f = (k + m - a % m).is_multiple_of(m);
        }
        st.a = a;
        st.b = b;
        st.pos = 0;
        st.playing = true;
        st.tail = None;
        st.resync();
        Ok(true)
    }

    /// Network over a spectrogram of any length: 1500-frame chunks overlapping by the
    /// discarded borders, the last one aligned to the end (Beat This!'s own chunking);
    /// a short one is zero-padded in front (zero = silence in log-mel).
    fn logits(&self, spect: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let n = spect.len() / MELS;
        let mut beat = vec![0f32; n];
        let mut down = vec![0f32; n];
        let mut net = self.net.lock().unwrap();
        if n <= FRAMES {
            let mut x = vec![0f32; (FRAMES - n) * MELS];
            x.extend_from_slice(spect);
            let (b, d) = net.run(&x)?;
            beat.copy_from_slice(&b[FRAMES - n..]);
            down.copy_from_slice(&d[FRAMES - n..]);
            return Ok((beat, down));
        }
        let step = FRAMES - 2 * BORDER;
        let mut starts: Vec<usize> = (0..)
            .map(|k| k * step)
            .take_while(|&s| s + FRAMES < n)
            .collect();
        starts.push(n - FRAMES);
        let mut done = 0;
        for (k, &s0) in starts.iter().enumerate() {
            let (b, d) = net.run(&spect[s0 * MELS..(s0 + FRAMES) * MELS])?;
            let lo = if k == 0 { 0 } else { (s0 + BORDER).max(done) };
            let hi = if k + 1 == starts.len() {
                n
            } else {
                s0 + FRAMES - BORDER
            };
            beat[lo..hi].copy_from_slice(&b[lo - s0..hi - s0]);
            down[lo..hi].copy_from_slice(&d[lo - s0..hi - s0]);
            done = hi;
        }
        Ok((beat, down))
    }

    /// Decode the kept logits with the current settings into `st.grid`.
    fn decode(&self, st: &mut State) {
        let Some(an) = &st.analysis else { return };
        let dec = beats::decode(&an.beat, &an.down, &st.settings);
        let beats: Vec<f64> = dec.beats.iter().map(|&t| an.frame_to_stem(t)).collect();
        let bar = (0..beats.len())
            .map(|i| i >= dec.first_bar && (i - dec.first_bar).is_multiple_of(dec.meter))
            .collect();
        st.grid = Some(Grid {
            beats,
            bar,
            meter: dec.meter,
            bpm: dec.bpm,
        });
    }

    /// Another meter or feel: re-decode, keeping the loop's end time and bar count.
    pub fn redecode(&self, meter: usize, feel: f32) {
        // A laid grid has no analysis yet: run the network on its copy now.
        let pending = {
            let st = self.state.lock().unwrap();
            if st.analysis.is_none() {
                st.clip.clone()
            } else {
                None
            }
        };
        if let Some(clip) = pending {
            self.state.lock().unwrap().finding = true;
            let an = self.analyse(&clip);
            let mut st = self.state.lock().unwrap();
            st.finding = false;
            match an {
                Ok(an) => st.analysis = Some(an),
                Err(_) => return,
            }
        }
        let mut st = self.state.lock().unwrap();
        let Some(g) = &st.grid else { return };
        let (end, bars) = (
            g.beats[st.b],
            ((st.b - st.a) as f32 / g.meter as f32).round().max(1.0) as usize,
        );
        st.settings.meter = meter;
        st.settings.feel = feel;
        self.decode(&mut st);
        let g = st.grid.as_ref().unwrap();
        let m = g.meter;
        let b = (0..g.beats.len())
            .filter(|&i| g.bar[i])
            .min_by(|&i, &j| {
                (g.beats[i] - end)
                    .abs()
                    .total_cmp(&(g.beats[j] - end).abs())
            })
            .unwrap_or(g.beats.len() - 1);
        st.b = b;
        st.a = b.saturating_sub(bars * m);
        st.pos = 0;
        st.resync();
    }

    /// Make beat `i` a bar line (the tracker picked the wrong bar 1).
    pub fn bar_one(&self, i: usize) {
        let mut st = self.state.lock().unwrap();
        let Some(g) = st.grid.as_mut() else { return };
        let m = g.meter;
        for (k, f) in g.bar.iter_mut().enumerate() {
            *f = (k + m - i % m).is_multiple_of(m);
        }
    }

    /// Move both ends by `k` beats.
    pub fn shift(&self, k: i32) {
        let mut st = self.state.lock().unwrap();
        let Some(n) = st.grid.as_ref().map(|g| g.beats.len()) else {
            return;
        };
        let (a, b) = (st.a as i64 + k as i64, st.b as i64 + k as i64);
        if a >= 0 && (b as usize) < n {
            st.a = a as usize;
            st.b = b as usize;
            st.resync();
        }
    }

    /// Set the ends to beats `a` and `b` (from dragging the handles).
    pub fn set_edges(&self, a: usize, b: usize) {
        let mut st = self.state.lock().unwrap();
        let Some(n) = st.grid.as_ref().map(|g| g.beats.len()) else {
            return;
        };
        if a < b && b < n && self.spans_music(&st, a, b) {
            st.a = a;
            st.b = b;
            if st.pos >= self.loop_len(&st) {
                st.pos = 0;
                st.resync();
            }
        }
    }

    /// Move the loop's start by `da` beats and its end by `db` (extend, trim or move
    /// it), if the new ends are on beats the buffer has heard: false if not (an end
    /// past the music, before the grid, or a start not before the end).
    pub fn nudge(&self, da: i64, db: i64) -> bool {
        let mut st = self.state.lock().unwrap();
        let heard = st.clip.as_ref().map_or(0.0, |c| c.music_end() as f64);
        let Some(g) = st.grid.as_ref() else {
            return false;
        };
        let (a, b) = (st.a as i64 + da, st.b as i64 + db);
        if a < 0 || b >= g.beats.len() as i64 || a >= b || g.beats[b as usize] > heard {
            return false;
        }
        if !self.spans_music(&st, a as usize, b as usize) {
            return false;
        }
        st.a = a as usize;
        st.b = b as usize;
        if da != 0 || st.pos >= self.loop_len(&st) {
            st.pos = 0;
        }
        st.resync();
        true
    }

    /// `n` bars ending where the loop ends now.
    pub fn set_bars(&self, n: usize) {
        let mut st = self.state.lock().unwrap();
        let Some(m) = st.grid.as_ref().map(|g| g.meter) else {
            return;
        };
        let a = st.b.saturating_sub(n.max(1) * m);
        if !self.spans_music(&st, a, st.b) {
            return;
        }
        st.a = a;
        st.resync();
    }

    pub fn set_click(&self, on: bool) {
        self.state.lock().unwrap().click = on;
    }

    /// Back to live: the music carries on from where the loop is, through what was
    /// buffered after it, and into the source once it plays again (the paused stretch
    /// is skipped), so going live never waits out the separator's delay.
    pub fn go_live(&self) {
        let mut st = self.state.lock().unwrap();
        if !st.playing {
            return;
        }
        st.playing = false;
        st.held = false;
        let here = st
            .grid
            .as_ref()
            .map(|g| g.beats[st.a].round() as i64 + st.pos as i64);
        st.tail = here;
        st.after_loop = true;
        st.rejoin = None;
        st.tail_wait = false;
        st.scanned = here.unwrap_or(0);
        Self::forget_loop(&mut st);
    }

    /// No loop any more: the tail plays from the buffer and needs none of this.
    fn forget_loop(st: &mut State) {
        st.grid = None;
        st.analysis = None;
        st.clip = None;
        st.a = 0;
        st.b = 0;
        st.pos = 0;
        st.resync();
    }

    /// Straight to the live stream, dropping the buffered tail.
    pub fn stop(&self) {
        let mut st = self.state.lock().unwrap();
        st.playing = false;
        st.held = false;
        st.tail = None;
        Self::forget_loop(&mut st);
    }

    /// Start the loop again from the top (or resume after `stop`).
    pub fn play(&self) {
        let mut st = self.state.lock().unwrap();
        if st.grid.is_some() && st.b > st.a && st.clip.is_some() {
            st.playing = true;
            st.held = false;
            st.pos = 0;
            st.resync();
        }
    }

    pub fn playing(&self) -> bool {
        self.state.lock().unwrap().playing
    }

    /// Pause the loop where it is (silence), or play on from there.
    pub fn set_held(&self, on: bool) {
        let mut st = self.state.lock().unwrap();
        st.held = on && st.playing;
    }

    /// The loop is paused (see `set_held`).
    pub fn held(&self) -> bool {
        let st = self.state.lock().unwrap();
        st.playing && st.held
    }

    /// After a loop or a pause: the buffer playing on from it (see `go_live`).
    pub fn tail_playing(&self) -> bool {
        let st = self.state.lock().unwrap();
        !st.playing && st.tail.is_some()
    }

    /// The tail follows a loop (after a pause it's just the music going on).
    pub fn catching_up(&self) -> bool {
        self.tail_playing() && self.state.lock().unwrap().after_loop
    }

    // Pausing without a loop: what's heard is seconds behind the source, so a pause that
    // waited for the source's own silence to come through would be seconds late. Instead
    // the buffer is held where it's heard, and plays on from there: the tail, which skips
    // the silence in between.

    /// Pause what's heard, now. False if nothing is, or a loop plays (`set_held`).
    pub fn pause_live(&self) -> bool {
        let mut st = self.state.lock().unwrap();
        if st.playing {
            return false;
        }
        if st.tail.is_none() {
            let Some(at) = st.live else { return false };
            st.tail = Some(at);
            st.after_loop = false;
            st.tail_wait = false;
            st.scanned = at;
            st.slack = PAUSE_SLACK;
            st.loud = true;
        }
        st.rejoin = None;
        st.kept = None;
        st.held = true;
        true
    }

    /// Play on after `pause_live`. By buffer frame `rejoin` the source is playing again.
    pub fn resume_live(&self, rejoin: i64) {
        let mut st = self.state.lock().unwrap();
        if !st.playing {
            st.held = false;
            st.rejoin = Some(rejoin);
        }
    }

    /// Play on after `pause_live`, but not what was on its way: the music has been moved
    /// meanwhile. `from`: a buffer frame in the source's pause.
    pub fn resume_afresh(&self, from: i64, rejoin: i64) {
        let mut st = self.state.lock().unwrap();
        if !st.playing && st.held {
            st.held = false;
            st.tail = Some(st.tail.unwrap_or(from).max(from));
            st.scanned = from;
            st.rejoin = Some(rejoin);
        }
    }

    pub fn live_paused(&self) -> bool {
        let st = self.state.lock().unwrap();
        !st.playing && st.held && st.tail.is_some()
    }

    /// After a loop: the tail may turn into the live stream from frame `at` on.
    pub fn rejoin_from(&self, at: i64) {
        self.state.lock().unwrap().rejoin = Some(at);
    }

    /// The player, before it reads each block of `block` frames: its live stream is at
    /// buffer frame `live`, with `avail` frames of it waiting. How many of those to drop
    /// unheard: those that pass while a loop or the tail plays, or, when the tail has
    /// caught up with the live stream, up to where the tail is (and it's live again).
    pub fn follow(&self, live: i64, avail: usize, block: usize) -> usize {
        let mut st = self.state.lock().unwrap();
        st.live = Some(live);
        let looping = st.playing && st.grid.is_some() && self.loop_len(&st) >= 2 * XFADE;
        let tail = st.tail.filter(|_| !st.playing);
        if let (Some(c), Some(from)) = (tail, st.rejoin) {
            // (all in the live stream, with a block to look ahead in)
            let there = c >= live && c + 2 * block as i64 <= live + avail as i64;
            if !st.held && st.loud && !st.tail_wait && c >= from && there {
                st.tail = None;
                st.rejoin = None;
                (st.slack, st.owed) = (0, 0);
                st.live = Some(c);
                return (c - live) as usize;
            }
        }
        let mut drop = 0;
        if tail.is_some() && st.slack > 0 {
            let n = block.min(st.slack);
            st.slack -= n;
            st.owed += n;
        } else if looping || tail.is_some() {
            drop = if avail >= block { block } else { 0 };
        }
        // what it waited for in a pause, once that's over some other way
        if tail.is_none() && st.owed > 0 {
            let n = st.owed.min(avail.saturating_sub(drop + 2 * block));
            drop += n;
            (st.slack, st.owed) = (0, 0);
        }
        st.live = Some(live + drop as i64);
        drop
    }

    fn loop_len(&self, st: &State) -> usize {
        st.grid
            .as_ref()
            .map_or(0, |g| (g.beats[st.b] - g.beats[st.a]).round() as usize)
    }

    /// The next `n` frames of the loop (or of the tail after it) into `bass`, `band`
    /// (interleaved stereo) and `click` (mono), then move on by `advance` frames (the
    /// rest is the limiter's lookahead). Returns the buffer frame the block starts at,
    /// or None when the live stream should play.
    pub fn read(
        &self,
        bass: &mut [f32],
        band: &mut [f32],
        extras: &mut [Vec<f32>],
        click: &mut [f32],
        n: usize,
        advance: usize,
    ) -> Option<i64> {
        let mut st = self.state.lock().unwrap();
        if !st.held && st.loud {
            return self.read_on(&mut st, bass, band, extras, click, n, advance);
        }
        // Paused: silence, and it stays where it is. The first block fades out over what
        // came next, which is heard again when it plays on, fading in.
        if st.held && !st.loud {
            for i in 0..n {
                write(&[0.0; CH], i, bass, band, extras);
            }
            click[..n].fill(0.0);
            return st.position();
        }
        let out = st.held;
        st.loud = !out;
        let step = if out { 0 } else { advance };
        let at = self.read_on(&mut st, bass, band, extras, click, n, step)?;
        for i in 0..n {
            let up = ((i + 1) as f32 / FADE as f32).min(1.0);
            let g = if out { 1.0 - up } else { up };
            for x in [&mut *bass, &mut *band] {
                x[2 * i] *= g;
                x[2 * i + 1] *= g;
            }
            for e in extras.iter_mut().filter(|e| e.len() >= 2 * i + 2) {
                e[2 * i] *= g;
                e[2 * i + 1] *= g;
            }
            click[i] *= g;
        }
        Some(at)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_on(
        &self,
        st: &mut State,
        bass: &mut [f32],
        band: &mut [f32],
        extras: &mut [Vec<f32>],
        click: &mut [f32],
        n: usize,
        advance: usize,
    ) -> Option<i64> {
        if !st.playing && st.tail.is_some() {
            return Some(self.read_tail(st, bass, band, extras, click, n, advance));
        }
        let len = self.loop_len(st);
        if !st.playing || len < 2 * XFADE {
            // the live stream's block plays
            if let Some(f) = &mut st.live {
                *f += advance as i64;
            }
            return None;
        }
        if !st.plain() {
            return self.read_stretched(st, len, bass, band, extras, click, n, advance);
        }
        if st.stretch.is_some() {
            st.resync();
        }
        let g = st.grid.as_ref().unwrap();
        let start = g.beats[st.a].round() as i64;
        let ring = st.clip.as_ref()?;
        let first = start + st.pos as i64;
        click[..n].fill(0.0);
        for i in 0..n {
            let p = (st.pos + i) % len;
            let v = loop_frame(ring, start, len, p);
            write(&v, i, bass, band, extras);
        }
        if st.click {
            for k in st.a..st.b {
                let at = (g.beats[k] - g.beats[st.a]).round() as usize;
                let snd = &self.clicks[g.bar[k] as usize];
                for (i, c) in click[..n].iter_mut().enumerate() {
                    let p = (st.pos + i) % len;
                    if p >= at && p - at < snd.len() {
                        *c += snd[p - at];
                    }
                }
            }
        }
        st.pos = (st.pos + advance) % len;
        Some(first)
    }

    /// The loop at another speed or pitch: source frames from the loop position go
    /// through the stretcher in blocks into a FIFO, from which `n` frames are read and
    /// `advance` used up. The click is laid after stretching, at the beats' stretched
    /// times, so it stays a click.
    #[allow(clippy::too_many_arguments)]
    fn read_stretched(
        &self,
        st: &mut State,
        len: usize,
        bass: &mut [f32],
        band: &mut [f32],
        extras: &mut [Vec<f32>],
        click: &mut [f32],
        n: usize,
        advance: usize,
    ) -> Option<i64> {
        let speed = st.speed as f64;
        let factor = st.transpose();
        let g = st.grid.as_ref()?;
        let start = g.beats[st.a].round() as i64;
        let beats: Vec<(usize, bool)> = (st.a..st.b)
            .map(|k| ((g.beats[k] - g.beats[st.a]).round() as usize, g.bar[k]))
            .collect();
        let with_click = st.click;
        let State {
            clip,
            stretch,
            stretch_ch,
            fifo,
            frac,
            pos,
            ..
        } = st;
        let clip = clip.as_ref()?;
        // only the stored stems go through the stretcher (its cost is per channel)
        let nch = clip.ch;
        if stretch.is_none() || *stretch_ch != nch {
            let mut s = Stretch::new(nch, RATE as f32, false);
            s.set_transpose(factor);
            // pre-roll: the audio just before the position, so it starts at full level
            let pre = s.input_latency();
            let mut x = Vec::with_capacity(nch * pre);
            for k in 0..pre {
                let p = (*pos + len * (pre / len + 1) - pre + k) % len;
                x.extend_from_slice(&loop_frame(clip, start, len, p)[..nch]);
            }
            s.seek(&x, speed);
            *stretch = Some(s);
            *stretch_ch = nch;
            fifo.clear();
            *frac = 0.0;
        }
        let s = stretch.as_mut().unwrap();
        s.set_transpose(factor);
        let lag = s.input_latency() as f64 + s.output_latency() as f64 * speed;
        let mut input = Vec::new();
        let mut out = vec![0f32; nch * STRETCH_BLOCK];
        while fifo.len() / (nch + 1) < n {
            let want = STRETCH_BLOCK as f64 * speed + *frac;
            let k = want.floor() as usize;
            *frac = want - k as f64;
            let src0 = *pos as f64;
            input.clear();
            for j in 0..k {
                input.extend_from_slice(&loop_frame(clip, start, len, (*pos + j) % len)[..nch]);
            }
            *pos = (*pos + k) % len;
            s.process(&input, &mut out);
            for j in 0..STRETCH_BLOCK {
                // where in the loop this output frame comes from
                let src = (src0 - lag + j as f64 * speed).rem_euclid(len as f64);
                let mut c = 0f32;
                if with_click {
                    for &(at, bar) in &beats {
                        let d = (src - at as f64).rem_euclid(len as f64) / speed;
                        let snd = &self.clicks[bar as usize];
                        if (d as usize) < snd.len() {
                            c += snd[d as usize];
                        }
                    }
                }
                fifo.extend_from_slice(&out[nch * j..nch * j + nch]);
                fifo.push(c);
            }
        }
        let w = nch + 1;
        for i in 0..n {
            let f = &fifo[w * i..w * i + w];
            let v: Frame = std::array::from_fn(|c| if c < nch { f[c] } else { 0.0 });
            write(&v, i, bass, band, extras);
            click[i] = f[nch];
        }
        fifo.drain(..w * advance.min(fifo.len() / w));
        Some(start + *pos as i64)
    }

    /// Practice speed (0.25..2), transposition (semitones, ±12) and whether slowing
    /// down keeps the pitch. Applies to loops.
    pub fn set_speed(&self, speed: f32, semis: f32, keep_pitch: bool) {
        let mut st = self.state.lock().unwrap();
        st.speed = speed.clamp(0.25, 2.0);
        st.semis = semis.clamp(-12.0, 12.0);
        st.keep_pitch = keep_pitch;
    }

    /// The tail: the buffer from the cursor on, skipping stretches of silence (a
    /// paused source) once there is sound after them, and
    /// waiting (silence) where the buffer hasn't caught up.
    #[allow(clippy::too_many_arguments)]
    fn read_tail(
        &self,
        st: &mut State,
        bass: &mut [f32],
        band: &mut [f32],
        extras: &mut [Vec<f32>],
        click: &mut [f32],
        n: usize,
        advance: usize,
    ) -> i64 {
        let ring = self.ring.lock().unwrap();
        let total = ring.total as i64;
        let oldest = ring.oldest() as i64;
        let kept = st.kept.take();
        let mut c = st.tail.unwrap();
        if let Some(k) = kept.filter(|_| c < oldest) {
            // then on into the buffer, which has the rest of the pause
            let end = k.from as i64 + k.frames() as i64;
            let on = |f: i64| if f < end { f } else { f.max(oldest) };
            for i in 0..n {
                let f = on(c + i as i64);
                let v = if f < end { k.at(f) } else { ring.at(f) };
                write(&v, i, bass, band, extras);
            }
            click[..n].fill(0.0);
            let first = c;
            c = on(c + advance as i64);
            if c < end {
                st.kept = Some(k);
            }
            st.tail = Some(c);
            return first;
        }
        c = c.max(oldest);
        let first = c;
        click[..n].fill(0.0);
        // Caught up with the newest audio: blocks would play as they arrive, and any
        // unevenness in their arrival would be heard. Wait for a margin once instead.
        // (It has one when what's there lasts to when the next block is due, a block's
        // length after the last one came, and `TAIL_MARGIN` more.)
        if st.seen != total {
            (st.seen, st.since_push) = (total, 0);
        }
        let next = (ring.last_push as i64 - st.since_push).max(0);
        let margin = (next + TAIL_MARGIN as i64).max(n as i64);
        st.since_push += advance as i64;
        let ahead = total - c;
        if ahead < n as i64 {
            st.tail_wait = true;
        }
        if st.tail_wait && ahead < margin {
            st.tail = Some(c);
            for i in 0..n {
                write(&[0.0; CH], i, bass, band, extras);
            }
            return first;
        }
        st.tail_wait = false;
        for i in 0..n {
            if i == advance {
                st.tail = Some(c);
            }
            let mut v = if c < total { ring.at(c) } else { [0.0; CH] };
            if c < total && silent(&v) {
                // a silent stretch: where does it end?
                let mut j = st.scanned.max(c);
                while j < total && silent(&ring.at(j)) {
                    j += 1;
                }
                st.scanned = j;
                if j < total && j - c >= GAP_SKIP {
                    c = j; // sound again after a pause: jump over the pause
                    if total - c < margin {
                        // Too little of it yet to go on without a hole: wait here.
                        // (Before `advance`, the next block looks again.)
                        st.tail_wait = i < advance;
                        for k in i..n {
                            write(&[0.0; CH], k, bass, band, extras);
                        }
                        if i < advance {
                            st.tail = Some(c);
                        }
                        return first;
                    }
                    v = ring.at(c);
                } else if j >= total && j - c >= GAP_SKIP {
                    write(&[0.0; CH], i, bass, band, extras); // still paused: wait here
                    continue;
                }
            }
            write(&v, i, bass, band, extras);
            if c < total {
                c += 1;
            }
        }
        if advance >= n {
            st.tail = Some(c);
        }
        first
    }

    /// The loop with a bar of context either side, for drawing.
    pub fn view(&self, bins: usize) -> Option<View> {
        let st = self.state.lock().unwrap();
        let g = st.grid.as_ref()?;
        let (start, end) = (g.beats[st.a], g.beats[st.b]);
        // A bar either side (at least 15% of the loop), whether or not there is audio
        // there: the ends never sit at the edge of the view, where they're hard to grab.
        let bar = (end - start) / ((st.b - st.a) as f64 / g.meter as f64).max(1.0);
        let ctx = bar.max(0.15 * (end - start));
        let (from, to) = (start - ctx, end + ctx);
        let beats = g
            .beats
            .iter()
            .enumerate()
            .filter(|(_, &b)| b >= from && b <= to)
            .map(|(i, &b)| (b, g.bar[i], i))
            .collect();
        let ring = st.clip.as_ref()?;
        let span = (to - from).max(1.0);
        let peaks = (0..bins)
            .map(|k| {
                let f0 = (from + span * k as f64 / bins as f64) as i64;
                let f1 = (from + span * (k + 1) as f64 / bins as f64) as i64;
                // every 8th frame is plenty for a peak meter
                (f0..f1.max(f0 + 1))
                    .step_by(8)
                    .map(|f| {
                        let v = ring.at(f);
                        let m = mixed(&v);
                        m[0].abs().max(m[1].abs())
                    })
                    .fold(0f32, f32::max)
                    .min(1.0)
            })
            .collect();
        Some(View {
            playing: st.playing,
            finding: st.finding,
            bpm: st.loop_bpm(),
            meter: g.meter,
            bars: ((st.b - st.a) as f32 / g.meter as f32).round() as usize,
            from,
            to,
            start,
            end,
            playhead: start + st.pos as f64,
            a: st.a,
            b: st.b,
            beats,
            peaks,
        })
    }

    /// The loop in buffer frames, for a bookmark: (start, end, first bar line in it,
    /// beats per bar, bars, feel), or None without a loop.
    pub fn times(&self) -> Option<(f64, f64, f64, usize, usize, f32)> {
        let st = self.state.lock().unwrap();
        let g = st.grid.as_ref()?;
        let bar1 = (st.a..st.b)
            .find(|&i| g.bar[i])
            .map_or(g.beats[st.a], |i| g.beats[i]);
        let bars = ((st.b - st.a) as f32 / g.meter as f32).round().max(1.0) as usize;
        Some((
            g.beats[st.a],
            g.beats[st.b],
            bar1,
            g.meter,
            bars,
            st.settings.feel,
        ))
    }

    /// Put the loop's ends on the beats nearest frames `start` and `end`, and bar 1 on
    /// the beat nearest `bar1` (a recalled bookmark, after `find` laid the beats).
    pub fn set_times(&self, start: f64, end: f64, bar1: f64) {
        let mut st = self.state.lock().unwrap();
        let Some(g) = st.grid.as_mut() else { return };
        let near = |t: f64| {
            (0..g.beats.len())
                .min_by(|&i, &j| (g.beats[i] - t).abs().total_cmp(&(g.beats[j] - t).abs()))
                .unwrap_or(0)
        };
        let (a, b, one) = (near(start), near(end), near(bar1));
        let m = g.meter;
        for (k, f) in g.bar.iter_mut().enumerate() {
            *f = (k + m - one % m) % m == 0;
        }
        if a < b {
            st.a = a;
            st.b = b;
            st.pos = 0;
            st.resync();
        }
    }

    fn spans_music(&self, st: &State, a: usize, b: usize) -> bool {
        let Some(g) = st.grid.as_ref() else {
            return false;
        };
        let (from, to) = (g.beats[a].round() as i64, g.beats[b].round() as i64);
        !st.gaps.iter().any(|&(s, e)| s < to && e > from)
    }

    /// Frames [from, to) aren't continuous song audio.
    pub fn mark_gap(&self, from: i64, to: i64) {
        let oldest = self.ring.lock().unwrap().oldest() as i64;
        let mut st = self.state.lock().unwrap();
        st.gaps.retain(|&(_, e)| e >= oldest);
        // either order: a jump back gives the ends the other way round
        let (from, to) = (from.min(to), from.max(to));
        st.gaps.push((from, to.max(from + 1)));
    }

    /// Is [from, to) free of gaps?
    pub fn continuous(&self, from: i64, to: i64) -> bool {
        let st = self.state.lock().unwrap();
        !st.gaps.iter().any(|&(s, e)| s < to && e > from)
    }

    /// The last `n` frames pushed are the plain mix, not stems.
    pub fn mark_plain(&self, n: usize) {
        let (total, oldest) = {
            let r = self.ring.lock().unwrap();
            (r.total as i64, r.oldest() as i64)
        };
        let from = total - n as i64;
        let mut st = self.state.lock().unwrap();
        st.plain.retain(|&(_, e)| e >= oldest);
        match st.plain.last_mut() {
            Some(l) if l.1 >= from => l.1 = total,
            _ => st.plain.push((from, total)),
        }
    }

    /// Is what's playing now still the plain mix? (Then it plays as it is.)
    pub fn plain_now(&self) -> bool {
        let st = self.state.lock().unwrap();
        let f = match (st.playing, st.grid.as_ref(), st.tail) {
            (true, Some(g), _) => g.beats[st.a].round() as i64 + st.pos as i64,
            (false, _, Some(t)) => t,
            _ => return false,
        };
        st.plain.iter().any(|&(s, e)| s <= f && f < e)
    }

    /// The stretch to separate: the loop and a second either side (for the wrap's
    /// crossfade and small edits), or None without a loop. Unless `full` (a new
    /// model), only the next part of it that is still the plain mix.
    pub fn restem_range(&self, full: bool) -> Option<(i64, i64)> {
        let st = self.state.lock().unwrap();
        let g = st.grid.as_ref()?;
        st.clip.as_ref()?;
        let pad = RATE as f64;
        let (from, to) = (
            (g.beats[st.a] - pad).round() as i64,
            (g.beats[st.b] + pad).round() as i64,
        );
        if full {
            return Some((from, to));
        }
        st.plain
            .iter()
            .filter(|&&(s, e)| s < to && e > from)
            .map(|&(s, e)| (s.max(from), e.min(to)))
            .next()
    }

    /// `restem` separated [from, to): no longer plain.
    fn stems_done(&self, from: i64, to: i64) {
        let mut st = self.state.lock().unwrap();
        let old = std::mem::take(&mut st.plain);
        for (s, e) in old {
            if s < from {
                st.plain.push((s, e.min(from)));
            }
            if e > to {
                st.plain.push((s.max(to), e));
            }
        }
    }

    /// The original mix (target + band) of the loop's copy, `n` frames from `from`,
    /// interleaved stereo (silence outside the copy).
    pub fn clip_mix(&self, from: i64, n: usize) -> Vec<f32> {
        let st = self.state.lock().unwrap();
        let mut out = vec![0f32; 2 * n];
        if let Some(c) = st.clip.as_ref() {
            for i in 0..n {
                let v = c.at(from + i as i64);
                let m = mixed(&v);
                out[2 * i] = m[0];
                out[2 * i + 1] = m[1];
            }
        }
        out
    }

    /// Put re-separated stems into the loop's copy from frame `from` (what is outside
    /// the copy is dropped; `extras` none for a one-stem model).
    pub fn replace(&self, from: i64, bass: &[f32], band: &[f32], extras: &[&[f32]]) {
        // The buffer first: a copy taken from here on has it, and one taken before is
        // caught by `stem_gen`, or is already in place and gets written below.
        {
            let mut ring = self.ring.lock().unwrap();
            let need = (4 + 2 * extras.len()).clamp(CH_MIN, CH);
            if need > ring.ch {
                ring.data = widen(&ring.data, ring.ch, need);
                ring.ch = need;
            }
            let (lo, hi, cap, ch) = (ring.oldest() as i64, ring.total as i64, ring.cap, ring.ch);
            for i in 0..bass.len() / 2 {
                let f = from + i as i64;
                if f < lo || f >= hi {
                    continue;
                }
                let k = ch * (f as usize % cap);
                put(&mut ring.data[k..k + ch], bass, band, extras, i);
            }
        }
        let mut st = self.state.lock().unwrap();
        st.stem_gen += 1;
        let Some(c) = st.clip.as_mut() else { return };
        for i in 0..bass.len() / 2 {
            let k = from + i as i64 - c.from as i64;
            if k < 0 || k as usize >= c.frames() {
                continue;
            }
            // (stems the copy has no room for are dropped: it plays them as before)
            let k = c.ch * k as usize;
            let ch = c.ch;
            put(&mut c.data[k..k + ch], bass, band, extras, i);
        }
    }

    pub fn finding(&self) -> bool {
        self.state.lock().unwrap().finding
    }
}

/// Re-separate the loop (and a second either side) with `eng`, a newly loaded model:
/// a window of context before it, then hop by hop, as live. The streamer is reset
/// before and after, so the live stream starts clean. False without a loop.
pub fn restem<S: Separator>(l: &Looper, eng: &mut Streamer<S>, full: bool) -> Result<bool> {
    let Some((from, to)) = l.restem_range(full) else {
        return Ok(false);
    };
    let (hop, delay, warm) = (eng.hop, eng.delay(), eng.window());
    let s0 = from - warm as i64;
    // enough input that the output (delayed by `delay`) reaches `to`
    let need = (to - s0) as usize + delay;
    let n = need.div_ceil(hop) * hop;
    let mix = l.clip_mix(s0, n);
    eng.reset();
    let (mut bass, mut band) = (Vec::with_capacity(2 * n), Vec::with_capacity(2 * n));
    let mut extras: Vec<Vec<f32>> = Vec::new();
    for chunk in mix.chunks_exact(2 * hop) {
        let st = eng.process(chunk)?;
        bass.extend(st.bass);
        band.extend(st.band);
        extras.resize_with(extras.len().max(st.extra.len()), Vec::new);
        for (e, x) in extras.iter_mut().zip(st.extra) {
            e.extend(x);
        }
    }
    eng.reset();
    // output frame k is input frame s0 + k - delay
    let k0 = (from - s0) as usize + delay;
    let k1 = (to - s0) as usize + delay;
    let ex: Vec<&[f32]> = extras
        .iter()
        .map(|e| {
            if e.len() >= 2 * k1 {
                &e[2 * k0..2 * k1]
            } else {
                &[][..]
            }
        })
        .collect();
    l.replace(from, &bass[2 * k0..2 * k1], &band[2 * k0..2 * k1], &ex);
    l.stems_done(from, to);
    Ok(true)
}

#[allow(unused)]
const _: usize = FPS + HOP;

#[cfg(test)]
mod tests {
    use super::*;

    struct NoNet;
    impl BeatModel for NoNet {
        fn run(&mut self, _: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
            unreachable!()
        }
    }

    fn loop_on_a_grid() -> Looper {
        let l = Looper::new(Box::new(NoNet));
        {
            let mut st = l.state.lock().unwrap();
            st.grid = Some(Grid {
                beats: (0..40).map(|k| k as f64 * RATE as f64 / 2.0).collect(),
                bar: vec![false; 40],
                meter: 4,
                bpm: 120.0,
            });
            st.clip = Some(Clip {
                from: 0,
                data: vec![],
                ch: CH_MIN,
            });
            st.a = 8;
            st.b = 16;
            st.playing = true;
        }
        l
    }

    /// A loop that would reach back across a gap (the previous song) loses its
    /// first bars instead; with no whole bar clear of it, there is none.
    #[test]
    fn loops_keep_clear_of_gaps() {
        let s = RATE as f64;
        // a beat every 0.5 s, 4 to the bar: bars at 0, 2, 4, ... s
        let beats: Vec<f64> = (0..40).map(|k| k as f64 * s / 2.0).collect();
        let at = |t: f64| (t * s) as i64;
        // 4 bars ending at 15 s: beats 14 (7 s) ..= 30
        assert_eq!(clear_of_gaps(&beats, &[], 14, 30, 4), Some(14));
        assert_eq!(
            clear_of_gaps(&beats, &[(at(1.0), at(2.0))], 14, 30, 4),
            Some(14)
        );
        // the next song began at 9 s: from the bar at 11 s (beat 22)
        assert_eq!(
            clear_of_gaps(&beats, &[(at(8.5), at(9.0) + 1)], 14, 30, 4),
            Some(22)
        );
        // ... at 14 s: not one bar is clear
        assert_eq!(
            clear_of_gaps(&beats, &[(at(13.8), at(14.0))], 14, 30, 4),
            None
        );
    }

    /// A gap given end first (the frames jumped back) is the same gap.
    #[test]
    fn gap_either_way_round() {
        let l = Looper::new(Box::new(NoNet));
        l.mark_gap(5_000, 2_000);
        assert!(!l.continuous(3_000, 4_000));
        assert!(l.continuous(0, 2_000));
        assert!(l.continuous(5_000, 9_000));
    }

    /// Only what is still the plain mix is separated; a new model redoes it all.
    #[test]
    fn restem_only_what_is_plain() {
        let l = loop_on_a_grid();
        let s = RATE as i64;
        assert_eq!(l.restem_range(false), None);
        assert_eq!(l.restem_range(true), Some((3 * s, 9 * s)));
        l.state.lock().unwrap().plain = vec![(0, 5 * s), (8 * s, 20 * s)];
        assert!(l.plain_now(), "the loop starts at 4 s, in the plain part");
        assert_eq!(l.restem_range(false), Some((3 * s, 5 * s)));
        l.stems_done(3 * s, 5 * s);
        assert!(!l.plain_now());
        assert_eq!(l.restem_range(false), Some((8 * s, 9 * s)));
        l.stems_done(8 * s, 9 * s);
        assert_eq!(l.restem_range(false), None);
        assert_eq!(
            l.state.lock().unwrap().plain,
            vec![(0, 3 * s), (9 * s, 20 * s)]
        );
    }

    /// A loop can't be stretched or moved across audio that isn't continuous.
    #[test]
    fn edits_stop_at_gaps() {
        let l = loop_on_a_grid();
        let s = RATE as i64;
        l.state.lock().unwrap().clip = Some(Clip {
            from: 0,
            data: vec![1; CH_MIN * 20 * RATE],
            ch: CH_MIN,
        });
        l.mark_gap(2 * s, 3 * s);
        assert!(!l.continuous(0, 4 * s));
        assert!(l.continuous(3 * s, 8 * s));
        assert!(l.nudge(-2, 0), "4 s back to 3 s: clear of the gap");
        assert!(!l.nudge(-2, 0), "back to 2 s would touch it");
        assert!(l.nudge(0, 2));
    }

    /// Live after a loop: plays on from the loop, skips the pause, then the new audio.
    #[test]
    fn tail_skips_the_pause() {
        let l = Looper::new(Box::new(NoNet));
        // 1 s of music (value 0.5), 1 s of exact silence (paused), then 0.5 s of music (0.25)
        let mk = |n: usize, v: f32| vec![v; 2 * n];
        l.push(&mk(RATE, 0.5), &mk(RATE, 0.0), &[]);
        l.push(&mk(RATE, 0.0), &mk(RATE, 0.0), &[]);
        {
            let mut st = l.state.lock().unwrap();
            st.grid = Some(Grid {
                beats: vec![0.0, 1000.0, 2000.0],
                bar: vec![true; 3],
                meter: 1,
                bpm: 120.0,
            });
            st.a = 0;
            st.b = 2;
            st.playing = true;
            st.pos = 500;
        }
        l.go_live();
        let n = 4096;
        let (mut b, mut r, mut c) = (vec![0f32; 2 * n], vec![0f32; 2 * n], vec![0f32; n]);
        // up to the pause: the music after the loop
        assert_eq!(l.read(&mut b, &mut r, &mut [], &mut c, n, n), Some(500));
        assert!(b.iter().all(|&v| (v - 0.5).abs() < 1e-3));
        let mut played = n + 500;
        while played + n < RATE {
            l.read(&mut b, &mut r, &mut [], &mut c, n, n);
            played += n;
        }
        // reaching the pause with nothing after it yet: silence, waiting
        for _ in 0..3 {
            l.read(&mut b, &mut r, &mut [], &mut c, n, n);
        }
        assert!(b.iter().all(|&v| v == 0.0));
        // the source plays again: into it once there's enough to go on, the pause skipped
        // (what its stems have there cancels out: the mix is silent)
        l.push(&mk(RATE / 2, 0.01), &mk(RATE / 2, -0.01), &[]);
        l.read(&mut b, &mut r, &mut [], &mut c, n, n);
        assert!(b.iter().all(|&v| v == 0.0));
        l.push(&mk(RATE / 2, 0.25), &mk(RATE / 2, 0.0), &[]);
        // (as soon as it has `TAIL_MARGIN` in hand, not a whole arriving block)
        let mut waited = 0;
        let at = loop {
            let at = l.read(&mut b, &mut r, &mut [], &mut c, n, n).unwrap();
            if b.iter().any(|&v| v != 0.0) {
                break at;
            }
            waited += n;
            assert!(waited < 2 * RATE, "it never plays on");
        };
        assert!(at >= RATE as i64, "still before the pause: {at}");
        assert!(waited <= TAIL_MARGIN + n, "waited {waited} frames");
        assert!(
            b.iter().all(|&v| (v - 0.25).abs() < 1e-3),
            "first {:?}",
            &b[..4]
        );
    }

    /// Separated audio written while a copy was being analysed isn't lost.
    #[test]
    fn a_new_copy_has_what_was_separated_meanwhile() {
        let l = loop_on_a_grid();
        let n = RATE;
        l.push(&vec![0.0; 2 * n], &vec![0.5; 2 * n], &[]);
        let stale = l.snapshot();
        l.replace(100, &vec![0.25; 200], &vec![0.25; 200], &[]);
        assert_eq!(stale.at(150)[0], 0.0, "the old copy doesn't have it");
        let (st, _) = l.with_fresh_clip();
        let v = st.clip.as_ref().unwrap().at(150);
        assert!((v[0] - 0.25).abs() < 1e-3 && (v[2] - 0.25).abs() < 1e-3);
    }

    /// Back to live leaves no loop behind, while the music plays on from the buffer.
    #[test]
    fn going_live_forgets_the_loop() {
        let l = loop_on_a_grid();
        l.push(&vec![0.5; 2 * 8 * RATE], &vec![0.5; 2 * 8 * RATE], &[]);
        l.go_live();
        assert!(l.view(10).is_none() && l.times().is_none() && !l.playing());
        let (mut b, mut r, mut c) = (vec![0f32; 2048], vec![0f32; 2048], vec![0f32; 1024]);
        assert_eq!(
            l.read(&mut b, &mut r, &mut [], &mut c, 1024, 1024),
            Some(4 * RATE as i64)
        );
        assert!(b[0] > 0.0);
    }

    /// Going live and catching up with the newest audio: one wait for a margin, then
    /// blocks arriving at the rate they're played never run it dry.
    #[test]
    fn tail_keeps_a_margin() {
        let l = loop_on_a_grid();
        let block = RATE / 10;
        let mk = |n: usize| vec![0.5f32; 2 * n];
        l.push(&mk(5 * RATE), &mk(5 * RATE), &[]);
        {
            let mut st = l.state.lock().unwrap();
            st.playing = false;
            st.tail = Some(5 * RATE as i64);
        }
        let n = 1764;
        let adv = 882;
        let (mut b, mut r, mut c) = (vec![0f32; 2 * n], vec![0f32; 2 * n], vec![0f32; n]);
        let (mut silent, mut pending, mut started) = (0, 0usize, false);
        let mut gaps_after_start = 0;
        for _ in 0..400 {
            pending += adv;
            if pending >= block {
                l.push(&mk(block), &mk(block), &[]);
                pending -= block;
            }
            l.read(&mut b, &mut r, &mut [], &mut c, n, adv);
            if b[0] == 0.0 {
                silent += 1;
                gaps_after_start += started as usize;
            } else {
                started = true;
            }
        }
        assert!(started && silent > 0, "it waits once, then plays");
        assert_eq!(gaps_after_start, 0, "no stutter once playing");
    }

    #[test]
    fn ring_wraps() {
        let mut r = Ring::new(4);
        let x: Vec<f32> = (0..12).map(|i| i as f32 / 100.0).collect();
        r.push(&x, &x, &[]);
        assert_eq!(r.total, 6);
        assert_eq!(r.oldest(), 2);
        assert_eq!(r.at(1), [0.0; CH]);
        assert!((r.at(5)[0] - 0.10).abs() < 1e-3);
    }

    /// A model with more stems widens the buffer: the past keeps its stems, the new
    /// ones are silent there, and only what is stored is kept per frame.
    #[test]
    fn ring_widens_for_more_stems() {
        let mut r = Ring::new(8);
        let one = vec![0.25f32; 4];
        r.push(&one, &one, &[&one]);
        assert_eq!((r.ch, r.data.len()), (CH_MIN, CH_MIN * 8));
        let three = vec![0.5f32; 4];
        r.push(&three, &three, &[&three, &three, &three]);
        assert_eq!((r.ch, r.data.len()), (10, 10 * 8));
        let old = r.at(0);
        assert!((old[4] - 0.25).abs() < 1e-3 && old[6] == 0.0 && old[9] == 0.0);
        let new = r.at(2);
        assert!((new[9] - 0.5).abs() < 1e-3);
        assert!((mixed(&new)[0] - 2.5).abs() < 1e-3);
    }
}
