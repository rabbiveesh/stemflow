//! Mono input and output, one pair per model, kept by the core so that every
//! platform has them (the loop panel's "mono" row, src/loopdeck/panel.rs).
//!
//! - Mono input: the separator hears `(L + R) / 2` on both channels. Bass comes
//!   through clearer, and htdemucs can miss bass that's panned off-centre (wide
//!   1950s-60s stereo) altogether. But a voice's wide reverb can't then be in the
//!   voice's stem: it stays in the band and is heard as an echo.
//! - Mono output: what's played is folded to mono. That cancels a hard-panned echo
//!   of what was removed, at the cost of width.
//!
//! Which is better depends on the model and the recording, so each model remembers
//! its own (in `mono` in the state folder: one `<in> <out> <model id>` line each,
//! 1 for mono).
//! Plain bass models start on mono input, the rest on stereo; output starts stereo.

use crate::model::Separator;
use anyhow::Result;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

static IN: AtomicBool = AtomicBool::new(false);
static OUT: AtomicBool = AtomicBool::new(false);
/// The model the two belong to ("" before one is chosen).
static MODEL: Mutex<String> = Mutex::new(String::new());

pub fn input() -> bool {
    IN.load(Ordering::Relaxed)
}

pub fn output() -> bool {
    OUT.load(Ordering::Relaxed)
}

/// Model `id` is the one playing: take up its pair, or `default` the first time.
pub fn select(id: &str, default: (bool, bool)) {
    let (i, o) = load()
        .into_iter()
        .find(|(m, _, _)| m == id)
        .map_or(default, |(_, i, o)| (i, o));
    *MODEL.lock().unwrap() = id.to_string();
    IN.store(i, Ordering::Relaxed);
    OUT.store(o, Ordering::Relaxed);
}

/// Set them for this run only (`stemflow file`), remembering nothing.
pub fn force(input: bool, output: bool) {
    MODEL.lock().unwrap().clear();
    IN.store(input, Ordering::Relaxed);
    OUT.store(output, Ordering::Relaxed);
}

/// Mono input on or off, remembered for the model playing.
pub fn set_input(on: bool) {
    IN.store(on, Ordering::Relaxed);
    save();
}

/// Mono output on or off, remembered for the model playing.
pub fn set_output(on: bool) {
    OUT.store(on, Ordering::Relaxed);
    save();
}

/// Fold interleaved stereo `out` to mono, if mono output is on.
pub fn fold_output(out: &mut [f32]) {
    if output() {
        for f in out.chunks_mut(2) {
            if let [l, r] = f {
                let m = 0.5 * (*l + *r);
                *l = m;
                *r = m;
            }
        }
    }
}

/// A separator whose input follows mono input (planar stereo: L then R).
pub struct Input<S>(pub S);

impl<S: Separator> Separator for Input<S> {
    fn window_len(&self) -> usize {
        self.0.window_len()
    }

    fn stems(&self) -> usize {
        self.0.stems()
    }

    fn valid_len(&self) -> usize {
        self.0.valid_len()
    }

    fn separate(&mut self, mix: &[f32]) -> Result<Vec<f32>> {
        if !input() {
            return self.0.separate(mix);
        }
        let (l, r) = mix.split_at(mix.len() / 2);
        let m: Vec<f32> = l.iter().zip(r).map(|(a, b)| 0.5 * (a + b)).collect();
        self.0.separate(&[&m[..], &m[..]].concat())
    }
}

fn file() -> Option<std::path::PathBuf> {
    Some(crate::bookmarks::state_dir()?.join("mono"))
}

fn load() -> Vec<(String, bool, bool)> {
    let Some(s) = file().and_then(|f| std::fs::read_to_string(f).ok()) else {
        return Vec::new();
    };
    s.lines()
        .filter_map(|l| {
            // the id last: it may have spaces
            let mut w = l.splitn(3, ' ');
            let (i, o, id) = (w.next()?, w.next()?, w.next()?.trim());
            (!id.is_empty()).then(|| (id.to_string(), i == "1", o == "1"))
        })
        .collect()
}

fn save() {
    let id = MODEL.lock().unwrap().clone();
    if id.is_empty() {
        return;
    }
    let Some(f) = file() else { return };
    let mut all = load();
    all.retain(|(m, _, _)| *m != id);
    all.push((id, input(), output()));
    let text: String = all
        .iter()
        .map(|(m, i, o)| format!("{} {} {m}\n", *i as u8, *o as u8))
        .collect();
    if let Some(d) = f.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let _ = std::fs::write(f, text);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_model_keeps_its_own() {
        crate::bookmarks::use_test_state_dir();
        select("test/mono_a", (true, false));
        assert!(input() && !output());
        set_output(true);
        select("test/mono b", (false, false));
        assert!(!input() && !output());
        set_input(true);
        select("test/mono_a", (false, false));
        assert!(input() && output(), "a's pair is remembered");
        select("test/mono b", (false, true));
        assert!(input() && !output(), "b's pair is remembered");

        let mut out = [1.0, 0.0, 0.2, 0.4];
        set_output(false);
        fold_output(&mut out);
        assert_eq!(out, [1.0, 0.0, 0.2, 0.4]);
        set_output(true);
        fold_output(&mut out);
        assert_eq!(out, [0.5, 0.5, 0.3, 0.3]);
    }
}
