//! Sliding-window streaming on top of a fixed-window separator.
//!
//! Every `hop` samples we run the model on the most recent full window (all past
//! context, so the model never sees zero padding) and keep only a slice that sits
//! `lookahead` samples before the window's end, so each emitted sample had that much
//! future context. Consecutive slices are joined with a short linear crossfade.
//!
//!   window:  [ ........ past context ........ | out (hop) | lookahead ]
//!                                                         ^ xfade tail spills here
//!
//! Output is `lookahead` samples behind the input stream (`delay()`); in wall-clock
//! terms a sample waits up to `hop` more for its block to be computed, so live
//! latency is at least lookahead + hop + compute time + device buffering (a player that
//! waits for more than one hop before it starts adds that; src/pace.rs measures it).

use crate::model::Separator;
use anyhow::Result;

/// Below this (-80 dBFS) the input counts as silence and the model isn't run.
const SILENCE: f32 = 1e-4;

/// Stems a model can play besides its target. Every instrument at once is eight stems: bass,
/// vocals, drums, both guitars, both piano parts and the rest.
pub const MAX_EXTRAS: usize = 7;

/// Seconds of audio to give a model whose run takes `run` seconds: `least`, or enough more
/// that runs fit with some room, in steps of 0.1 s. Never over `most` (what the window
/// holds besides the lookahead); a run that doesn't fit in that can't keep up anyway.
pub fn hop_for(run: f32, least: f32, most: f32) -> f32 {
    let need = (run * 1.15 * 10.0).ceil() / 10.0;
    if need <= least || run >= most {
        least
    } else {
        need.min(most)
    }
}

/// One hop of output, unmixed: the bass and everything else ("band" = mix - bass),
/// each interleaved stereo. Levels are applied at playback, so a level change is
/// heard right away instead of after the model's lookahead and buffers.
///
/// A model that separates more than one stem per run (bass + vocals) puts the others
/// in `extra`, taken out of the band: bass + band + extra still sums to the mix.
pub struct Stems {
    pub bass: Vec<f32>,
    pub band: Vec<f32>,
    pub extra: Vec<Vec<f32>>,
}

impl Stems {
    /// `extra_gains[i]` applies to extra stem `i` (missing ones: 0).
    pub fn mix(&self, bass_gain: f32, band_gain: f32, extra_gains: &[f32]) -> Vec<f32> {
        let mut out: Vec<f32> = self
            .bass
            .iter()
            .zip(&self.band)
            .map(|(b, r)| bass_gain * b + band_gain * r)
            .collect();
        for (i, e) in self.extra.iter().enumerate() {
            let g = extra_gains.get(i).copied().unwrap_or(0.0);
            for (o, v) in out.iter_mut().zip(e) {
                *o += g * v;
            }
        }
        out
    }
}

pub struct Streamer<S: Separator> {
    sep: S,
    seg: usize,
    pub hop: usize,
    pub lookahead: usize,
    xfade: usize,
    stems: usize,
    win: Vec<f32>,  // planar [2, seg]
    tail: Vec<f32>, // [stems][2, xfade]: previous step's stems just past their slice
    have_tail: bool,
    ran: bool,
}

impl<S: Separator> Streamer<S> {
    pub fn new(sep: S, hop: usize, lookahead: usize, xfade: usize) -> Self {
        let seg = sep.window_len();
        let stems = sep.stems();
        assert!(
            hop > 0 && xfade <= lookahead,
            "crossfade must fit inside the lookahead"
        );
        assert!(
            hop + lookahead <= seg,
            "hop + lookahead must fit inside the model window ({seg})"
        );
        Streamer {
            sep,
            seg,
            hop,
            lookahead,
            xfade,
            stems,
            win: vec![0.0; 2 * seg],
            tail: vec![0.0; 2 * xfade * stems],
            have_tail: false,
            ran: false,
        }
    }

    /// Forget the stream so far, as if just created (before and after separating
    /// something else with the same model, e.g. a loop).
    pub fn reset(&mut self) {
        self.win.fill(0.0);
        self.tail.fill(0.0);
        self.have_tail = false;
    }

    /// Stems the model gives per run (the target, then any extra).
    #[allow(dead_code)] // the Android core asks; the desktop reads Stems.extra
    pub fn stems(&self) -> usize {
        self.stems
    }

    /// The model's window in frames: the context a sample needs before it.
    pub fn window(&self) -> usize {
        self.seg
    }

    /// Sample offset between input and output streams.
    pub fn delay(&self) -> usize {
        self.lookahead
    }

    /// Whether the last `process` needed the model (it doesn't for silence).
    pub fn ran(&self) -> bool {
        self.ran
    }

    /// Feed exactly `hop` interleaved stereo frames, get `hop` frames of stems back
    /// (delayed by `delay()`). Silence has to be fed too: it brings out the last
    /// `delay()` frames of what played before it.
    pub fn process(&mut self, input: &[f32]) -> Result<Stems> {
        let (seg, hop, xf, n) = (self.seg, self.hop, self.xfade, self.stems);
        assert_eq!(input.len(), 2 * hop);
        for ch in 0..2 {
            let w = &mut self.win[ch * seg..(ch + 1) * seg];
            w.copy_within(hop.., 0);
            for (i, s) in w[seg - hop..].iter_mut().enumerate() {
                *s = input[2 * i + ch];
            }
        }
        let start = seg - self.lookahead - hop;
        // Nothing playing: the stretch we emit (and the crossfade tail after it) is
        // silent, so its bass is silent too. Skip the model; it would keep the GPU busy
        // and the machine hot around the clock.
        let quiet = (0..2).all(|ch| {
            self.win[ch * seg + start..ch * seg + start + hop + xf]
                .iter()
                .all(|s| s.abs() < SILENCE)
        });
        self.ran = !quiet;
        let est = if quiet {
            vec![0f32; 2 * seg * n]
        } else {
            self.sep.separate(&self.win)?
        };

        // The mix itself is exact; only the split between stems is estimated, so
        // the band is what's left once every stem is taken out.
        let mut band = vec![0f32; 2 * hop];
        // Exact zeros for silence: the looper's tail finds a pause by them, to skip it.
        for ch in 0..if quiet { 0 } else { 2 } {
            let m = &self.win[ch * seg..(ch + 1) * seg];
            for i in 0..hop {
                band[2 * i + ch] = m[start + i];
            }
        }
        let mut stems = Vec::with_capacity(n);
        for k in 0..n {
            let mut out = vec![0f32; 2 * hop];
            for ch in 0..2 {
                let b = &est[(2 * k + ch) * seg..(2 * k + ch + 1) * seg];
                let tail = &mut self.tail[(2 * k + ch) * xf..(2 * k + ch + 1) * xf];
                for i in 0..hop {
                    let mut v = b[start + i];
                    if self.have_tail && i < xf {
                        let a = (i as f32 + 0.5) / xf as f32;
                        v = tail[i] * (1.0 - a) + v * a;
                    }
                    out[2 * i + ch] = v;
                    band[2 * i + ch] -= v;
                }
                tail.copy_from_slice(&b[start + hop..start + hop + xf]);
            }
            stems.push(out);
        }
        self.have_tail = true;
        let bass = stems.remove(0);
        Ok(Stems {
            bass,
            band,
            extra: stems,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Identity "separator": the stream must reproduce its input, delayed by delay().
    struct Ident(usize);
    impl Separator for Ident {
        fn window_len(&self) -> usize {
            self.0
        }
        fn separate(&mut self, mix: &[f32]) -> Result<Vec<f32>> {
            Ok(mix.to_vec())
        }
    }

    /// Counts model runs; returns the input as "bass".
    struct Counting(usize, usize);
    impl Separator for Counting {
        fn window_len(&self) -> usize {
            self.0
        }
        fn separate(&mut self, mix: &[f32]) -> Result<Vec<f32>> {
            self.1 += 1;
            Ok(mix.to_vec())
        }
    }

    #[test]
    fn silence_skips_the_model() {
        let (hop, la) = (100, 37);
        let mut s = Streamer::new(Counting(1000, 0), hop, la, 20);
        for _ in 0..30 {
            let out = s.process(&vec![0.0; 2 * hop]).unwrap();
            assert!(out.bass.iter().chain(&out.band).all(|v| *v == 0.0));
        }
        assert_eq!(s.sep.1, 0);
        // sound arriving wakes it up once it reaches the emitted slice
        let tone: Vec<f32> = (0..2 * hop).map(|i| (i as f32 * 0.3).sin()).collect();
        for _ in 0..5 {
            s.process(&tone).unwrap();
        }
        assert!(s.sep.1 > 0);
    }

    /// A song that stops dead is heard to its end, then exact silence with the model at
    /// rest, and none of it turns up again when the next one starts.
    #[test]
    fn an_ending_comes_out_in_the_silence_after_it() {
        let (hop, la) = (100, 150);
        let mut s = Streamer::new(Counting(1000, 0), hop, la, 20);
        let tone = |k: usize| 0.5 + 0.4 * (k as f32 * 0.37).sin();
        // sound for 4.3 hops, a pause, then more
        let sounds = |k: usize| !(430..1500).contains(&k);
        let n = 20 * hop;
        let x: Vec<f32> = (0..2 * n)
            .map(|i| if sounds(i / 2) { tone(i) } else { 0.0 })
            .collect();
        let (mut y, mut runs) = (Vec::new(), Vec::new());
        for c in x.chunks(2 * hop) {
            let st = s.process(c).unwrap();
            y.extend(st.mix(1.0, 1.0, &[]));
            runs.push(s.ran());
        }
        for i in 0..2 * (n - la) {
            assert!((y[i + 2 * la] - x[i]).abs() < 1e-6, "frame {}", i / 2);
        }
        let pause = 2 * (700 + la)..2 * (1500 + la);
        assert!(y[pause].iter().all(|v| *v == 0.0));
        assert!(runs[7..15].iter().all(|r| !r), "{runs:?}");
    }

    /// Two "stems": a quarter and half of the mix.
    struct Split(usize);
    impl Separator for Split {
        fn window_len(&self) -> usize {
            self.0
        }
        fn stems(&self) -> usize {
            2
        }
        fn separate(&mut self, mix: &[f32]) -> Result<Vec<f32>> {
            let mut out: Vec<f32> = mix.iter().map(|v| 0.25 * v).collect();
            out.extend(mix.iter().map(|v| 0.5 * v));
            Ok(out)
        }
    }

    #[test]
    fn two_stems_sum_to_the_mix() {
        let (hop, la) = (100, 37);
        let mut s = Streamer::new(Split(1000), hop, la, 20);
        let n = 20 * hop;
        let x: Vec<f32> = (0..2 * n).map(|i| (i as f32 * 0.37).sin()).collect();
        let (mut bass, mut vox, mut band) =
            (Vec::<f32>::new(), Vec::<f32>::new(), Vec::<f32>::new());
        for c in x.chunks(2 * hop) {
            let st = s.process(c).unwrap();
            assert_eq!(st.extra.len(), 1);
            bass.extend(st.bass);
            vox.extend(&st.extra[0]);
            band.extend(st.band);
        }
        let d = 2 * s.delay();
        for i in 0..(2 * n - d) {
            let x = x[i];
            assert!((bass[i + d] - 0.25 * x).abs() < 1e-5, "bass at {i}");
            assert!((vox[i + d] - 0.5 * x).abs() < 1e-5, "vocals at {i}");
            assert!((band[i + d] - 0.25 * x).abs() < 1e-5, "band at {i}");
        }
    }

    #[test]
    fn identity_is_delayed_copy() {
        let (hop, la) = (100, 37);
        let mut s = Streamer::new(Ident(1000), hop, la, 20);
        let n = 20 * hop;
        let x: Vec<f32> = (0..2 * n).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut y = Vec::new();
        for c in x.chunks(2 * hop) {
            y.extend(s.process(c).unwrap().bass);
        }
        let d = 2 * s.delay();
        for i in 0..(2 * n - d) {
            assert!((y[i + d] - x[i]).abs() < 1e-6, "mismatch at {i}");
        }
    }

    /// The models timed on an RTX 4060 (3 s window, 1.5 s of lookahead).
    #[test]
    fn the_hop_fits_the_run() {
        assert_eq!(hop_for(0.844, 1.0, 1.5), 1.0); // bass, vocals and the piano's two
        assert_eq!(hop_for(1.08, 1.0, 1.5), 1.3); // every instrument
        assert_eq!(hop_for(1.4, 1.0, 1.5), 1.5); // all there's room for
        assert_eq!(hop_for(2.1, 1.0, 1.5), 1.0); // on a CPU: no hop would do
        assert_eq!(hop_for(1.08, 2.0, 1.5), 2.0); // as asked (`wrap_hop` refuses it)
    }

    /// The Android app sizes its buffers by a copy of the number.
    #[test]
    fn android_has_the_same_limit() {
        let kt = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/android/app/src/main/kotlin/org/stemflow/app/Native.kt"
        );
        let kt = std::fs::read_to_string(kt).unwrap();
        assert!(kt.contains(&format!("const val MAX_EXTRAS = {MAX_EXTRAS}\n")));
    }
}
