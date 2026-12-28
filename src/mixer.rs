//! The mixer: a strip per instrument, and which instruments have one.
//!
//! An instrument is either split out (its own strip: level, mute, solo) or left in the
//! band. Nobody picks a model: splitting an instrument out runs a model that separates
//! it along with the ones already out (`pick`), and putting one back only folds its
//! stem into the band, at the band's level, at once and without loading anything.
//!
//! The panel (`MixPanel`) is declared here once, as the loop's is in
//! `loopdeck::panel`: the desktop UIs (macos/StemflowBar/Mix.swift,
//! gnome/stemflow@veesh/mix.js) draw it and send the lines it gives them. The tests
//! hold that every verb of `MixCommand` has a control and that every UI draws every
//! field. The Android app's Stems tab (MixPanel.kt) draws it too, less what its other
//! tabs already show.

use crate::control::{Control, MAX_LEVEL};
use crate::loopdeck::panel::{self, Item, Opt, Row, Style};
use crate::loopdeck::State;
use crate::models::{instrument_label, stem_label, Model, STEMS};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::Ordering;

/// The strip for everything that isn't split out.
pub const BAND: &str = "band";

/// What the strips are set to, beyond the levels the player reads (`Control`).
#[derive(Default)]
pub struct Mix {
    /// The running model's stems that are left in the band.
    folded: Vec<&'static str>,
    muted: Vec<&'static str>,
    /// While any is soloed, only those are heard.
    solo: Vec<&'static str>,
    /// Each strip's last level, for when a switch brings it back.
    levels: BTreeMap<&'static str, f32>,
    /// The instruments asked for, while the model that splits them loads.
    wanted: Option<Vec<&'static str>>,
    /// Models by last use, the newest first: of two that would do, the one last used.
    recent: Vec<String>,
    /// Something to say about the last change ("" for nothing).
    note: String,
}

impl Mix {
    /// Whether strip `s` is heard at all (else its level counts as 0).
    pub fn heard(&self, s: &str) -> bool {
        if self.solo.is_empty() {
            !self.muted.contains(&s)
        } else {
            self.solo.contains(&s)
        }
    }
    pub fn folded(&self, s: &str) -> bool {
        self.folded.contains(&s)
    }
}

#[derive(Clone, Debug, PartialEq, strum::EnumDiscriminants)]
#[strum_discriminants(name(MixVerb), derive(strum::EnumIter, strum::IntoStaticStr, Hash))]
#[strum_discriminants(strum(serialize_all = "snake_case"))]
pub enum MixCommand {
    /// A strip's level, 0..2 (1: as in the original).
    Level(&'static str, f32),
    Mute(&'static str, bool),
    Solo(&'static str, bool),
    /// Split an instrument out, or leave it in the band.
    Split(&'static str, bool),
    /// The original mix again: every level at 1, nothing muted or soloed.
    Full,
    /// Run this model, with all of its instruments out.
    Model(String),
    /// The beat click on the live stream.
    Click(bool),
}

fn strip(s: Option<&str>) -> Result<&'static str> {
    let s = s.context("which instrument?")?;
    if s == BAND {
        return Ok(BAND);
    }
    instrument(Some(s))
}

fn instrument(s: Option<&str>) -> Result<&'static str> {
    let s = s.context("which instrument?")?;
    STEMS
        .into_iter()
        .find(|&t| t == s)
        .with_context(|| format!("no instrument `{s}`"))
}

fn on(s: Option<&str>) -> Result<bool> {
    match s {
        Some("on") => Ok(true),
        Some("off") => Ok(false),
        _ => bail!("on or off?"),
    }
}

impl FromStr for MixCommand {
    type Err = anyhow::Error;

    /// `level <strip> <0..2>`, `mute <strip> on|off`, `solo <strip> on|off`,
    /// `split <instrument> on|off`, `full`, `model <id>`, `click on|off`.
    fn from_str(cmd: &str) -> Result<Self> {
        let mut w = cmd.split_whitespace();
        Ok(match w.next().context("mix what?")? {
            "level" => {
                let s = strip(w.next())?;
                let v: f32 = w
                    .next()
                    .context("which level?")?
                    .parse()
                    .context("not a number")?;
                if !v.is_finite() {
                    bail!("not a number");
                }
                MixCommand::Level(s, v)
            }
            "mute" => MixCommand::Mute(strip(w.next())?, on(w.next())?),
            "solo" => MixCommand::Solo(strip(w.next())?, on(w.next())?),
            "split" => MixCommand::Split(instrument(w.next())?, on(w.next())?),
            "full" => MixCommand::Full,
            // (an id can have spaces in it: a folder's name)
            "model" => {
                let id = cmd.trim().strip_prefix("model").unwrap_or("").trim();
                if id.is_empty() {
                    bail!("which model?");
                }
                MixCommand::Model(id.into())
            }
            "click" => MixCommand::Click(on(w.next())?),
            v => bail!("unknown mix command `{v}`"),
        })
    }
}

/// The instrument `s` is one of the parts of.
fn part_of(s: &str) -> Option<&'static str> {
    match s {
        "lead_guitar" | "rhythm_guitar" => Some("guitar"),
        "lead_piano" | "comp_piano" => Some("piano"),
        _ => None,
    }
}

/// One of them is part of the other, so no model splits both.
fn overlap(a: &str, b: &str) -> bool {
    part_of(a) == Some(b) || part_of(b) == Some(a)
}

/// The model to run for `want`: one that splits them all, with the fewest others
/// (more stems cost more), then the one used last (`recent`), then the first listed.
/// When none has them all, one with `must` and as many of the rest as there are.
fn pick<'a>(
    models: &'a [Model],
    want: &[&'static str],
    must: &str,
    recent: &[String],
) -> Option<&'a Model> {
    models
        .iter()
        .filter(|m| m.stems().contains(&must))
        .min_by_key(|m| {
            let stems = m.stems();
            (
                want.iter().filter(|w| !stems.contains(w)).count(),
                stems.len(),
                recent.iter().position(|r| *r == m.id).unwrap_or(usize::MAX),
            )
        })
}

/// "piano, bass and vocals"
fn and(v: &[&str]) -> String {
    let v: Vec<String> = v.iter().map(|s| stem_label(s)).collect();
    match v.split_last() {
        Some((last, rest)) if !rest.is_empty() => format!("{} and {last}", rest.join(", ")),
        Some((last, _)) => last.clone(),
        None => String::new(),
    }
}

impl Control {
    /// The running model's stems that have a strip, in its order.
    fn split_out(&self) -> Vec<&'static str> {
        let mix = self.mix.lock().unwrap();
        self.stems()
            .into_iter()
            .filter(|s| !mix.folded(s))
            .collect()
    }

    /// The strips: the instruments split out, then the band.
    pub fn strips(&self) -> Vec<&'static str> {
        let mut v = self.split_out();
        v.push(BAND);
        v
    }

    /// The strip that solo, "no bass" and the one-line balance act on: the target, or
    /// the first instrument that's out while the target is in the band.
    pub fn lead(&self) -> &'static str {
        self.strips()[0]
    }

    /// A strip's level as set, whether or not it's heard.
    pub fn strip_level(&self, s: &str) -> f32 {
        match self.stems().iter().position(|&t| t == s) {
            Some(i) => self.stem_levels()[i],
            None => self.levels().1,
        }
    }

    /// ...and as heard: 0 while muted, or while others are soloed.
    pub fn strip_heard(&self, s: &str) -> f32 {
        if self.mix.lock().unwrap().heard(s) {
            self.strip_level(s)
        } else {
            0.0
        }
    }

    pub fn set_strip_level(&self, s: &str, v: f32) {
        match self.stems().iter().position(|&t| t == s) {
            Some(i) => self.set_stem_level(i, v),
            None => self.set_levels(self.levels().0, v),
        }
    }

    /// Nothing muted, nothing soloed.
    pub fn clear_mutes(&self) {
        let mut mix = self.mix.lock().unwrap();
        mix.muted.clear();
        mix.solo.clear();
    }

    pub fn soloing(&self) -> bool {
        !self.mix.lock().unwrap().solo.is_empty()
    }

    /// Strips at 0 come up to 1, so taking the others out (or bringing them back)
    /// doesn't leave silence.
    fn raise(&self, strips: &[&'static str]) {
        for s in strips {
            if self.strip_level(s) == 0.0 {
                self.set_strip_level(s, 1.0);
            }
        }
    }

    /// Only strip `s`, by its solo; the others keep their levels for when it ends.
    pub fn solo_only(&self, s: &'static str) {
        self.raise(&[s]);
        self.mix.lock().unwrap().solo = vec![s];
    }

    /// Everything but strip `s`.
    pub fn mute_only(&self, s: &'static str) {
        let rest: Vec<_> = self.strips().into_iter().filter(|&t| t != s).collect();
        self.raise(&rest);
        let mut mix = self.mix.lock().unwrap();
        mix.solo.clear();
        mix.muted = vec![s];
    }

    pub fn full_mix(&self) {
        self.clear_mutes();
        for s in self.strips() {
            self.set_strip_level(s, 1.0);
        }
    }

    /// The hotkeys: solo the lead strip or take it out, or go back if it already is.
    pub fn toggle_snap(&self, name: &str) -> Option<()> {
        let lead = self.lead();
        let others: Vec<_> = self.strips().into_iter().filter(|&s| s != lead).collect();
        let silent = |v: &[&str]| v.iter().all(|s| self.strip_heard(s) == 0.0);
        // where it's back to: the mutes gone, and nothing left at 0 by a slider
        let (already, out) = match name {
            "solo" => (silent(&others) && !silent(&[lead]), others),
            "nobass" => (silent(&[lead]) && !silent(&others), vec![lead]),
            _ => return None,
        };
        if !already {
            return self.snap(name);
        }
        let soloed = self.soloing();
        {
            let mut mix = self.mix.lock().unwrap();
            mix.solo.clear();
            if !soloed {
                mix.muted.retain(|s| !out.contains(s));
            }
        }
        if silent(&out) {
            self.raise(&out);
            self.mix.lock().unwrap().muted.retain(|s| !out.contains(s));
        }
        Some(())
    }

    /// For the audio thread, after a switch: the strips for the new model's stems,
    /// with the levels they last had. `was`: the levels before it.
    pub fn switched_mix(&self, id: &str, was: &[(&'static str, f32)]) {
        // another switch is already waiting: what was asked for is its business
        let waiting = self.switch_waiting();
        let stems = self.stems();
        let mut mix = self.mix.lock().unwrap();
        mix.levels.extend(was.iter().copied());
        let want = if waiting {
            mix.wanted.clone()
        } else {
            mix.wanted.take()
        };
        mix.folded = match want {
            Some(w) => stems.iter().copied().filter(|s| !w.contains(s)).collect(),
            None => Vec::new(),
        };
        let gone = |s: &&'static str| *s == BAND || stems.contains(s);
        mix.muted.retain(gone);
        mix.solo.retain(gone);
        mix.recent.retain(|r| r != id);
        mix.recent.insert(0, id.to_string());
        mix.recent.truncate(16);
        let levels = mix.levels.clone();
        drop(mix);
        for (i, s) in stems.iter().enumerate() {
            self.set_stem_level(i, levels.get(s).copied().unwrap_or(1.0));
        }
    }

    /// The switch failed: what's out is what the old model has out.
    pub fn switch_failed_mix(&self) {
        if !self.switch_waiting() {
            let mut mix = self.mix.lock().unwrap();
            mix.wanted = None;
            mix.note.clear();
        }
    }

    /// The instruments that are out, or will be once the model loading has loaded.
    fn wanted(&self) -> Vec<&'static str> {
        let w = self.mix.lock().unwrap().wanted.clone();
        w.unwrap_or_else(|| self.split_out())
    }

    fn split(&self, s: &'static str, on: bool, models: &[Model]) -> Result<()> {
        let mut want = self.wanted();
        if want.contains(&s) == on {
            return Ok(());
        }
        let loading = self.mix.lock().unwrap().wanted.is_some();
        if !on {
            want.retain(|&w| w != s);
            let mut mix = self.mix.lock().unwrap();
            mix.muted.retain(|&m| m != s);
            mix.solo.retain(|&m| m != s);
            if loading {
                mix.wanted = Some(want);
            }
            drop(mix);
            if self.stems().contains(&s) {
                self.mix.lock().unwrap().folded.push(s);
            }
            return Ok(());
        }
        // the whole guitar and its lead and rhythm are the same notes: one or the other
        want.retain(|w| !overlap(w, s));
        want.push(s);
        // the running model has them all: its stem only has to come out of the band
        if !loading && self.stems().contains(&s) {
            self.mix.lock().unwrap().folded.retain(|&f| f != s);
            return Ok(());
        }
        let recent = self.mix.lock().unwrap().recent.clone();
        let m = pick(models, &want, s, &recent)
            .with_context(|| format!("No model here splits out {}", stem_label(s)))?;
        let (kept, lost): (Vec<&'static str>, Vec<&'static str>) =
            want.iter().partition(|w| m.stems().contains(w));
        {
            let mut mix = self.mix.lock().unwrap();
            mix.wanted = Some(kept);
            if !lost.is_empty() {
                mix.note = format!(
                    "No model splits {} yet: {} went back into the band",
                    and(&want),
                    and(&lost)
                );
            }
        }
        self.request_model(&m.id, &m.label);
        Ok(())
    }

    /// A `mix ...` command. `models`: what's in the models folder.
    pub fn mix_command(&self, cmd: &str, models: &[Model]) -> Result<()> {
        let c = cmd.parse::<MixCommand>()?;
        self.mix.lock().unwrap().note.clear();
        let need = |s: &'static str| {
            if self.strips().contains(&s) {
                Ok(())
            } else {
                bail!("{} is in the band", instrument_label(s))
            }
        };
        let set = |v: &mut Vec<&'static str>, s: &'static str, on: bool| {
            v.retain(|&x| x != s);
            if on {
                v.push(s);
            }
        };
        match c {
            MixCommand::Level(s, v) => {
                need(s)?;
                self.set_strip_level(s, v);
                // moving a muted strip's slider is wanting to hear it
                set(&mut self.mix.lock().unwrap().muted, s, false);
            }
            MixCommand::Mute(s, on) => {
                need(s)?;
                set(&mut self.mix.lock().unwrap().muted, s, on);
                if !on {
                    self.raise(&[s]);
                }
            }
            MixCommand::Solo(s, on) => {
                need(s)?;
                set(&mut self.mix.lock().unwrap().solo, s, on);
                if on {
                    self.raise(&[s]);
                }
            }
            MixCommand::Split(s, on) => {
                let usable: Vec<Model> =
                    models.iter().filter(|m| self.usable(m)).cloned().collect();
                self.split(s, on, &usable)?;
            }
            MixCommand::Full => self.full_mix(),
            MixCommand::Model(id) => {
                let m = models
                    .iter()
                    .find(|m| m.id == id)
                    .with_context(|| format!("no model `{id}`"))?;
                self.choose_model(m);
            }
            MixCommand::Click(on) => {
                self.set_beat_options(on, self.meter(), self.feel());
                if !on {
                    self.set_beats(String::new());
                }
            }
        }
        Ok(())
    }

    /// Run `m`, with all of its instruments out.
    pub fn choose_model(&self, m: &Model) {
        let running = m.id == self.model() && !self.switch_waiting();
        {
            let mut mix = self.mix.lock().unwrap();
            if running {
                mix.folded.clear();
                mix.wanted = None;
            } else {
                mix.wanted = Some(m.stems());
            }
        }
        if !running {
            self.request_model(&m.id, &m.label);
        }
    }

    /// Start with `m` and the mix as it was left.
    #[allow(dead_code)] // the Android core
    pub fn start(&self, m: &Model) {
        self.set_stems(m.target, &m.extras);
        self.set_model(&m.id);
        self.load_mix();
    }

    /// Nothing is running: the model asked for, if any, is the one to start with, at
    /// once.
    #[allow(dead_code)] // the Android core
    pub fn settle(&self, models: &[Model]) {
        if let Some(id) = self.take_request() {
            match models.iter().find(|m| m.id == id) {
                Some(m) => self.switched(&m.id, m.target, &m.extras),
                None => self.switch_failed(&id, &anyhow::anyhow!("it's gone")),
            }
        }
    }

    /// Every setting of the mix that outlives a run.
    pub fn save_mix(&self) {
        let now: Vec<_> = self
            .strips()
            .into_iter()
            .map(|s| (s, self.strip_level(s)))
            .collect();
        let mut mix = self.mix.lock().unwrap();
        mix.levels.extend(now);
        let saved = Saved {
            levels: mix
                .levels
                .iter()
                .map(|(k, v)| (k.to_string(), *v))
                .collect(),
            muted: mix.muted.iter().map(|s| s.to_string()).collect(),
            folded: mix.folded.iter().map(|s| s.to_string()).collect(),
            recent: mix.recent.clone(),
        };
        drop(mix);
        let Some(p) = file() else { return };
        if let Some(d) = p.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        if let Ok(j) = serde_json::to_string(&saved) {
            let _ = std::fs::write(p, j + "\n");
        }
    }

    /// Take up the mix as it was left, for the model's stems (already set).
    pub fn load_mix(&self) {
        let Some(saved) = file()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|s| serde_json::from_str::<Saved>(&s).ok())
        else {
            return;
        };
        let known = |v: &[String]| -> Vec<&'static str> {
            v.iter().filter_map(|s| strip(Some(s)).ok()).collect()
        };
        let stems = self.stems();
        let mut mix = self.mix.lock().unwrap();
        mix.levels = saved
            .levels
            .iter()
            .filter_map(|(k, v)| Some((strip(Some(k)).ok()?, *v)))
            .collect();
        mix.folded = known(&saved.folded);
        mix.folded.retain(|s| stems.contains(s));
        mix.muted = known(&saved.muted);
        let folded = mix.folded.clone();
        mix.muted
            .retain(|s| *s == BAND || stems.contains(s) && !folded.contains(s));
        mix.recent = saved.recent;
        let levels = mix.levels.clone();
        drop(mix);
        for s in stems.into_iter().chain([BAND]) {
            if let Some(&v) = levels.get(s) {
                self.set_strip_level(s, v);
            }
        }
    }

    /// The panel to show. `models`: what's in the models folder; `info`: the small print.
    pub fn mix_panel(&self, models: &[Model], info: &str) -> MixPanel {
        let deck = self.deck.get().map(|d| d.state());
        self.mix_panel_with(models, info, deck)
    }

    /// ...with the loop's state given.
    fn mix_panel_with(&self, models: &[Model], info: &str, deck: Option<State>) -> MixPanel {
        let out = self.wanted();
        let running = self.split_out();
        let line = |l: String| vec![l];
        let (note, muted, solo) = {
            let mix = self.mix.lock().unwrap();
            (mix.note.clone(), mix.muted.clone(), mix.solo.clone())
        };
        let mut strips: Vec<Strip> = STEMS
            .into_iter()
            .filter(|s| out.contains(s))
            .chain([BAND])
            .map(|s| {
                let level = self.strip_level(s);
                let (fill, bright) = crate::palette::stem(s);
                let is = |v: &[&str]| v.contains(&s);
                let flip = |on: bool| if on { "off" } else { "on" };
                Strip {
                    id: s,
                    label: if s == BAND {
                        "Band".into()
                    } else {
                        instrument_label(s)
                    },
                    loading: s != BAND && !running.contains(&s),
                    level,
                    text: format!("{}%", (level * 100.0).round()),
                    heard: if solo.is_empty() {
                        !is(&muted)
                    } else {
                        is(&solo)
                    },
                    send: format!("mix level {s} {{v}}"),
                    mute: Toggle {
                        on: is(&muted),
                        tip: format!("Mute {}", stem_label(s)),
                        send: line(format!("mix mute {s} {}", flip(is(&muted)))),
                    },
                    solo: Toggle {
                        on: is(&solo),
                        tip: format!("Hear only {}", stem_label(s)),
                        send: line(format!("mix solo {s} {}", flip(is(&solo)))),
                    },
                    fold: (s != BAND).then(|| Toggle {
                        on: true,
                        tip: format!("Put {} back into the band", stem_label(s)),
                        send: line(format!("mix split {s} off")),
                    }),
                    fill,
                    bright,
                }
            })
            .collect();
        // every stem's strip is as wide as the others': the band says what's in it
        if let Some(b) = strips.last_mut().filter(|_| out.is_empty()) {
            b.label = "Everything".into();
        }
        let usable: Vec<&Model> = models.iter().filter(|m| self.usable(m)).collect();
        let rest = STEMS
            .into_iter()
            .filter(|s| !out.contains(s) && !out.iter().any(|o| part_of(o) == Some(*s)))
            .filter(|s| self.stems().contains(s) || usable.iter().any(|m| m.stems().contains(s)))
            .map(|s| Rest {
                id: s,
                label: instrument_label(s),
                tip: format!("Split {} out of the band", stem_label(s)),
                send: line(format!("mix split {s} on")),
                bright: crate::palette::stem(s).1,
            })
            .collect();
        let status = self.status();
        let say = [status.as_str(), note.as_str()]
            .into_iter()
            .find(|s| !s.is_empty());
        let (title, artist) = match &deck {
            Some(d) if !d.title.is_empty() => (d.title.clone(), d.artist.clone()),
            _ => ("stemflow".into(), String::new()),
        };
        let full = self
            .strips()
            .iter()
            .all(|s| (self.strip_heard(s) - 1.0).abs() < 0.005);
        let mut p = MixPanel {
            title,
            subtitle: say.map_or(artist, str::to_string),
            notice: say.is_some(),
            behind: self.dropouts.load(Ordering::Relaxed) > 0,
            max: MAX_LEVEL,
            knee: 0.7,
            strips,
            rest_title: "In the band:".into(),
            rest,
            full: Action {
                label: "Full mix".into(),
                enabled: !full,
                send: line("mix full".into()),
            },
            transport_title: String::new(),
            transport: Vec::new(),
            loop_window: deck.is_some(),
            setup: self.setup(models, info, deck.as_ref()),
        };
        if let Some(d) = &deck {
            let l = panel::build(d, self.meter(), self.feel(), &[], &Default::default());
            let item = |row: &str, k: usize| {
                let r = l.rows.iter().find(|r| r.id == row);
                r.and_then(|r| r.items.get(k)).cloned()
            };
            if let Some(Item::Text { text, .. }) = item("info", 0) {
                p.transport_title = text;
            }
            // play or pause what's heard: the loop while there is one, else the player
            let play = item(if d.playing { "transport" } else { "strip" }, 0);
            p.transport.extend(play);
            p.transport.extend((0..4).filter_map(|k| item("grab", k)));
            p.transport.extend(item("transport", 2));
        }
        p
    }

    /// Behind the gear: set once and left alone.
    fn setup(&self, models: &[Model], info: &str, deck: Option<&State>) -> Vec<Row> {
        let row = |id, hidden, items| Row { id, hidden, items };
        let current = self.model();
        let mut rows = vec![row(
            "model",
            models.is_empty(),
            vec![Item::Choice {
                title: "Model".into(),
                options: models
                    .iter()
                    .map(|m| Opt {
                        label: m.label.clone(),
                        send: vec![format!("mix model {}", m.id)],
                    })
                    .collect(),
                selected: models.iter().position(|m| m.id == current),
            }],
        )];
        let beats = self.beats();
        rows.push(row(
            "click",
            deck.is_none(),
            vec![Item::Switch {
                label: if self.click() && !beats.is_empty() {
                    format!("Click on every beat · {beats}")
                } else {
                    "Click on every beat".into()
                },
                on: self.click(),
                send: vec![format!(
                    "mix click {}",
                    if self.click() { "off" } else { "on" }
                )],
                tip: "While live; a loop has its own in the loop window".into(),
            }],
        ));
        // the loop panel's own settings, which aren't about the loop playing
        if let Some(d) = deck {
            let l = panel::build(d, self.meter(), self.feel(), &[], &Default::default());
            rows.extend(
                l.rows
                    .into_iter()
                    .filter(|r| panel::SETUP_ROWS.contains(&r.id)),
            );
        }
        rows.push(row(
            "about",
            false,
            vec![Item::Text {
                text: info.into(),
                style: Style::Small,
            }],
        ));
        rows
    }
}

/// `mix` in the state folder.
#[derive(Serialize, Deserialize, Default)]
#[serde(default)]
struct Saved {
    levels: BTreeMap<String, f32>,
    muted: Vec<String>,
    folded: Vec<String>,
    recent: Vec<String>,
}

fn file() -> Option<PathBuf> {
    Some(crate::bookmarks::state_dir()?.join("mix.json"))
}

#[derive(Serialize, Debug, Clone, PartialEq)]
pub struct MixPanel {
    /// What's playing, and who by (or something to say: `notice`).
    pub title: String,
    pub subtitle: String,
    pub notice: bool,
    /// There were dropouts (the model fell behind, say): the icon turns yellow.
    pub behind: bool,
    /// The sliders run to `max`, with 1 at `knee` of their width.
    pub max: f32,
    pub knee: f32,
    pub strips: Vec<Strip>,
    /// What can be split out but isn't.
    pub rest_title: String,
    pub rest: Vec<Rest>,
    pub full: Action,
    /// Buttons: play/pause, loop the last bars, back to live.
    pub transport_title: String,
    pub transport: Vec<Item>,
    /// There's a loop window to open.
    pub loop_window: bool,
    /// Behind the gear.
    pub setup: Vec<Row>,
}

#[derive(Serialize, Debug, Clone, PartialEq)]
pub struct Strip {
    pub id: &'static str,
    pub label: String,
    /// Its model is on its way.
    pub loading: bool,
    pub level: f32,
    pub text: String,
    /// False: muted, or others are soloed.
    pub heard: bool,
    /// With `{v}` for the level.
    pub send: String,
    pub mute: Toggle,
    pub solo: Toggle,
    /// Back into the band (None: it is the band).
    pub fold: Option<Toggle>,
    pub fill: &'static str,
    pub bright: &'static str,
}

#[derive(Serialize, Debug, Clone, PartialEq)]
pub struct Toggle {
    pub on: bool,
    pub tip: String,
    pub send: Vec<String>,
}

#[derive(Serialize, Debug, Clone, PartialEq)]
pub struct Rest {
    pub id: &'static str,
    pub label: String,
    pub tip: String,
    pub send: Vec<String>,
    pub bright: &'static str,
}

#[derive(Serialize, Debug, Clone, PartialEq)]
pub struct Action {
    pub label: String,
    pub enabled: bool,
    pub send: Vec<String>,
}

impl MixPanel {
    pub fn json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "null".into())
    }
}

/// The small print: what's listened to, how far behind, whether the model keeps up, and
/// how often the music broke off.
pub fn info(ctl: &Control, app: &str) -> String {
    let drops = ctl.dropouts.load(Ordering::Relaxed);
    let mut s = format!(
        "{app} · {:.1} s behind · model {:.2} s of {:.1} s",
        ctl.lag(),
        ctl.compute_us.load(Ordering::Relaxed) as f64 / 1e6,
        ctl.hop()
    );
    if drops > 0 {
        let plural = if drops == 1 { "" } else { "s" };
        s.push_str(&format!(" · {drops} dropout{plural}"));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::path::Path;
    use std::sync::Arc;
    use strum::IntoEnumIterator;

    fn models(names: &[&str]) -> Vec<Model> {
        names
            .iter()
            .map(|n| crate::models::find_name(n).unwrap())
            .collect()
    }

    fn all() -> Vec<Model> {
        models(&[
            "bsrofo_sw_bass",
            "htdemucs_ft_bass",
            "bsrofo_sw_bass+vocals",
            "bsrofo_sw_bass+vocals+lead_guitar+rhythm_guitar",
            "bsrofo_sw_piano",
            "bsrofo_sw_vocals",
        ])
    }

    /// Bass, vocals and both guitars, all out, as on the Mac.
    fn four() -> Arc<Control> {
        crate::bookmarks::use_test_state_dir();
        let c = Control::new("bass", 1.0, 1.0);
        c.set_extras(&["vocals", "lead_guitar", "rhythm_guitar"]);
        c.set_model("bsrofo_sw_bass+vocals+lead_guitar+rhythm_guitar");
        c
    }

    /// What the audio thread does with a switch.
    fn load(c: &Control) -> String {
        let id = c.take_request().expect("a switch");
        let m = crate::models::find_name(&id).unwrap();
        c.switched(&id, m.target, &m.extras);
        id
    }

    fn gains(c: &Control) -> Vec<f32> {
        let g = c.all_gains();
        let mut v: Vec<f32> = [g.target, g.band].into_iter().chain(g.extras).collect();
        assert!(v[1 + c.stems().len()..].iter().all(|g| *g == 0.0));
        v.truncate(1 + c.stems().len());
        v
    }

    #[test]
    fn mute_and_solo() {
        let c = four();
        let go = |l: &str| c.mix_command(l, &[]).unwrap();
        go("level lead_guitar 2");
        go("mute vocals on");
        assert_eq!(c.describe(), "No vocals · lead guitar 200%");
        go("solo lead_guitar on");
        assert_eq!(c.describe(), "Lead guitar solo · 200%");
        go("solo band on"); // two at once
        assert_eq!(gains(&c)[..3], [0.0, 1.0, 0.0]);
        go("solo band off");
        go("solo lead_guitar off");
        assert_eq!(c.describe(), "No vocals · lead guitar 200%");
        go("level vocals 0.5"); // its slider brings it back
        assert_eq!(c.describe(), "Vocals 50% · lead guitar 200%");
        go("full");
        assert_eq!(c.describe(), "Full mix");
        assert!(c.mix_command("level piano 1", &[]).is_err());
        assert!(c.mix_command("level vocals nan", &[]).is_err());
    }

    /// An instrument put back plays with the band, at once and with no model loading.
    #[test]
    fn into_the_band_and_out() {
        let c = four();
        let go = |l: &str| c.mix_command(l, &all()).unwrap();
        go("mute vocals on");
        go("split vocals off");
        go("level band 0");
        assert_eq!(c.strips(), ["bass", "lead_guitar", "rhythm_guitar", "band"]);
        assert_eq!(gains(&c), [1.0, 0.0, 0.0, 1.0, 1.0]);
        go("split vocals on");
        assert_eq!(gains(&c), [1.0, 0.0, 1.0, 1.0, 1.0]);
        assert!(!c.switch_waiting());
        // even the target: solo and the balance then act on the next instrument
        go("split bass off");
        c.snap("solo").unwrap();
        assert_eq!(c.describe(), "Vocals solo");
        // with nothing out there's only the band
        for s in ["vocals", "lead_guitar", "rhythm_guitar"] {
            go(&format!("split {s} off"));
        }
        go("full");
        assert_eq!((c.strips(), gains(&c)), (vec![BAND], vec![1.0; 5]));
        assert_eq!(c.describe(), "Full mix");
    }

    #[test]
    fn picks_a_model() {
        crate::bookmarks::use_test_state_dir();
        let c = Control::new("bass", 0.5, 0.8);
        c.set_model("bsrofo_sw_bass");
        let go = |l: &str| c.mix_command(l, &all()).unwrap();
        go("split vocals on");
        assert_eq!(c.strips(), ["bass", "band"]); // not yet
        let p = c.mix_panel(&all(), "");
        let s: Vec<_> = p.strips.iter().map(|s| (s.id, s.loading)).collect();
        assert_eq!(s, [("bass", false), ("vocals", true), (BAND, false)]);
        assert_eq!(load(&c), "bsrofo_sw_bass+vocals");
        assert_eq!(c.stem_levels(), [0.5, 1.0]);
        assert_eq!(c.levels().1, 0.8);
        // a superset, with the stem nobody asked for left in the band
        go("split lead_guitar on");
        go("split vocals off"); // while it loads
        go("level bass 0.7");
        assert_eq!(load(&c), "bsrofo_sw_bass+vocals+lead_guitar+rhythm_guitar");
        assert_eq!(c.strips(), ["bass", "lead_guitar", "band"]);
        assert_eq!(c.strip_level("bass"), 0.7);
        // two asked for before the first has loaded
        c.mix_command("model bsrofo_sw_bass", &all()).unwrap();
        load(&c);
        go("split vocals on");
        let first = c.take_request().unwrap();
        go("split rhythm_guitar on");
        c.switched(&first, "bass", &["vocals"]);
        assert!(c.status().starts_with("Loading"));
        load(&c);
        assert_eq!(c.strips(), ["bass", "vocals", "rhythm_guitar", "band"]);
        // no model has them all: the new one wins, and it says what went back
        go("split piano on");
        assert_eq!(load(&c), "bsrofo_sw_piano");
        assert_eq!(c.strips(), ["piano", "band"]);
        let p = c.mix_panel(&all(), "");
        assert!(p.notice);
        assert_eq!(
            p.subtitle,
            "No model splits bass, vocals, rhythm guitar and piano yet: bass, vocals and \
             rhythm guitar went back into the band"
        );
        assert!(c.mix_command("split drums on", &all()).is_err());
        // a failed switch leaves what was out
        go("split vocals on");
        let id = c.take_request().unwrap();
        c.switch_failed(&id, &anyhow::anyhow!("no memory"));
        assert_eq!(c.mix_panel(&all(), "").strips.len(), 2);
    }

    /// The one with every instrument: picked when nothing smaller has what's asked for, and
    /// a whole instrument is never out along with its parts.
    #[test]
    fn everything_at_once() {
        crate::bookmarks::use_test_state_dir();
        let big =
            "bsrofo_sw_bass+vocals+drums+lead_guitar+rhythm_guitar+lead_piano+comp_piano+other";
        let mut have = all();
        have.extend(models(&["bsrofo_sw_guitar", "bsrofo_sw_drums", big]));
        let c = Control::new("bass", 1.0, 1.0);
        c.set_model("bsrofo_sw_bass");
        let go = |l: &str| c.mix_command(l, &have).unwrap();
        go("split lead_guitar on");
        assert_eq!(load(&c), "bsrofo_sw_bass+vocals+lead_guitar+rhythm_guitar");
        go("split lead_piano on");
        assert_eq!(load(&c), big);
        assert_eq!(c.strips(), ["bass", "lead_guitar", "lead_piano", BAND]);
        // from here every stem comes out at once
        for s in ["vocals", "drums", "rhythm_guitar", "comp_piano", "other"] {
            go(&format!("split {s} on"));
            assert!(!c.switch_waiting(), "{s}");
        }
        assert_eq!((c.strips().len(), gains(&c)), (9, vec![1.0; 9]));
        // nothing's left to split: not the whole guitar, whose parts are out
        assert!(c.mix_panel(&have, "").rest.is_empty());
        go("mute comp_piano on");
        assert_eq!(c.describe(), "No piano chords");
        // the whole one in place of its parts, which isn't losing them
        let c = four();
        c.mix_command("split bass off", &have).unwrap();
        c.mix_command("split vocals off", &have).unwrap();
        c.mix_command("split guitar on", &have).unwrap();
        assert_eq!(load(&c), "bsrofo_sw_guitar");
        assert_eq!(c.strips(), ["guitar", BAND]);
        assert!(!c.mix_panel(&have, "").notice);
    }

    /// Of two models with the same stems, the one last used; none that can't keep up.
    #[test]
    fn prefers_the_last_used() {
        crate::bookmarks::use_test_state_dir();
        let c = Control::new("vocals", 1.0, 1.0);
        c.set_model("bsrofo_sw_vocals");
        let two = models(&["bsrofo_sw_bass", "htdemucs_ft_bass", "bsrofo_sw_vocals"]);
        let go = |l: &str| c.mix_command(l, &two).unwrap();
        go("split vocals off");
        go("split bass on");
        assert_eq!(load(&c), "bsrofo_sw_bass");
        go("model htdemucs_ft_bass");
        load(&c);
        go("model bsrofo_sw_vocals");
        load(&c);
        go("split vocals off");
        go("split bass on");
        assert_eq!(load(&c), "htdemucs_ft_bass");
        let _ = c.keeps_up.set(Box::new(|m| m.target != "vocals"));
        assert!(c.mix_command("split vocals on", &two).is_err());
        assert!(c.mix_panel(&two, "").rest.is_empty());
    }

    #[test]
    fn hotkeys_go_back() {
        let c = four();
        c.mix_command("level lead_guitar 0.4", &[]).unwrap();
        c.mix_command("mute rhythm_guitar on", &[]).unwrap();
        let was = c.describe();
        c.toggle_snap("solo").unwrap();
        assert_eq!((c.describe().as_str(), c.balance()), ("Bass solo", -1.0));
        c.toggle_snap("solo").unwrap();
        assert_eq!(c.describe(), was);
        c.toggle_snap("nobass").unwrap();
        assert_eq!(c.strip_heard("bass"), 0.0);
        c.toggle_snap("nobass").unwrap();
        assert_eq!(c.strip_heard("bass"), 1.0);
        // from a solo made with the sliders (how a first run starts): the full mix
        let c = Control::new("bass", 1.0, 0.0);
        c.toggle_snap("solo").unwrap();
        assert_eq!(c.describe(), "Full mix");
        // sliding out of a solo fades everything in together
        let c = four();
        c.snap("solo").unwrap();
        c.set_balance(c.balance() + 0.25);
        assert_eq!(c.stem_levels(), [1.0, 0.25, 0.25, 0.25]);
        assert_eq!(c.levels().1, 0.25);
    }

    #[test]
    fn remembered() {
        let saved = Saved {
            levels: [("bass".to_string(), 1.5), ("band".to_string(), 0.3)].into(),
            muted: vec!["vocals".into(), "kazoo".into()],
            folded: vec!["lead_guitar".into(), "piano".into()],
            recent: vec!["x".into()],
        };
        let j = serde_json::to_string(&saved).unwrap();
        let back: Saved = serde_json::from_str(&j).unwrap();
        assert_eq!(back.levels, saved.levels);
        // a file from another version: what it has
        let old: Saved = serde_json::from_str(r#"{"levels":{"bass":1},"later":3}"#).unwrap();
        assert!(old.levels.len() == 1 && old.muted.is_empty());
    }

    fn panels() -> Vec<MixPanel> {
        let mut v = Vec::new();
        for soloed in [false, true] {
            let c = four();
            if soloed {
                c.mix_command("solo bass on", &[]).unwrap();
                c.mix_command("mute vocals on", &[]).unwrap();
                c.mix_command("click on", &[]).unwrap();
            }
            c.mix_command("split vocals off", &all()).unwrap();
            v.push(c.mix_panel(&all(), "spotify"));
        }
        v
    }

    /// Every line in a panel's JSON: `send` and what's in it.
    fn lines(v: &serde_json::Value, out: &mut Vec<String>) {
        match v {
            serde_json::Value::Object(m) => {
                for (k, v) in m {
                    match v {
                        serde_json::Value::String(s) if k == "send" => out.push(s.clone()),
                        serde_json::Value::Array(a) if k == "send" => {
                            out.extend(a.iter().map(|s| s.as_str().unwrap().to_string()))
                        }
                        v => lines(v, out),
                    }
                }
            }
            serde_json::Value::Array(a) => a.iter().for_each(|v| lines(v, out)),
            _ => {}
        }
    }

    #[test]
    fn every_command_has_a_control() {
        let mut seen = HashSet::new();
        for p in panels() {
            let mut ls = Vec::new();
            lines(&serde_json::to_value(&p).unwrap(), &mut ls);
            for l in ls {
                let l = l.replace("{v}", "0.8");
                let Some(c) = l.strip_prefix("mix ") else {
                    assert!(l.starts_with("loop "), "{l}");
                    continue;
                };
                let c: MixCommand = c.parse().unwrap_or_else(|e| panic!("{l}: {e}"));
                seen.insert(MixVerb::from(&c));
            }
        }
        for v in MixVerb::iter() {
            assert!(seen.contains(&v), "no control sends {v:?}");
        }
    }

    /// What the UIs are tried out with, without audio or models: `tools/ui-demo.json`,
    /// for `Stemflow --snapshot` on the Mac and tools/ui-demo.py on Linux.
    #[test]
    fn demo_is_current() {
        let c = four();
        for l in [
            "level vocals 0.35",
            "level lead_guitar 1.6",
            "mute rhythm_guitar on",
        ] {
            c.mix_command(l, &all()).unwrap();
        }
        c.compute_us.store(330_000, Ordering::Relaxed);
        c.set_lag(3.6);
        c.set_hop(1.0);
        let info = &info(&c, "spotify");
        let scene = |st: &State, marks: &[crate::bookmarks::Bookmark], sync| {
            serde_json::json!({
                "mix": c.mix_panel_with(&all(), info, Some(st.clone())),
                "loop": panel::build(st, 4, 1.0, marks, &sync),
            })
        };
        let (states, marks) = (panel::demo::states(), panel::demo::marks());
        let (live, looping) = (&states[1], &states[5]);
        // the loop drawn: 4 bars of 4 with a bar either side, from its beat 10 to 26
        let beats: Vec<_> = (0..25)
            .map(|k| (k * 100, (k % 4 == 0) as u8, k + 6))
            .collect();
        let peaks: Vec<f32> = (0..240)
            .map(|k| {
                let t = k as f32 / 10.0;
                let v = (1.0 - t.fract()) * (0.55 + 0.4 * (t * 1.7).sin().abs());
                (v * 1000.0).round() / 1000.0
            })
            .collect();
        let view = serde_json::json!({
            "playing": true, "bpm": 72.0, "meter": 4, "bars": 4, "a": 10, "b": 26, "to": 2400,
            "start": 400, "end": 2000, "playhead": 910, "beats": beats, "peaks": peaks,
        });
        let want = serde_json::json!({
            "live": scene(live, &[], panel::demo::pairing()), "looping": scene(looping, &marks, panel::demo::synced()), "view": view,
        });
        let want = serde_json::to_string_pretty(&want).unwrap() + "\n";
        let f = Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/ui-demo.json");
        if std::fs::read_to_string(&f).ok().as_deref() != Some(want.as_str()) {
            std::fs::write(&f, want).unwrap();
            panic!("regenerated tools/ui-demo.json: commit it");
        }
    }

    /// Slow runs that nobody heard aren't dropouts.
    #[test]
    fn the_small_print_counts_silences() {
        let c = four();
        c.set_lag(3.62);
        c.overruns.store(7, Ordering::Relaxed);
        assert_eq!(
            info(&c, "spotify"),
            "spotify · 3.6 s behind · model 0.00 s of 1.0 s"
        );
        assert!(!c.mix_panel(&all(), "").behind);
        c.dropouts.store(1, Ordering::Relaxed);
        assert!(info(&c, "spotify").ends_with(" · 1 dropout"));
        assert!(c.mix_panel(&all(), "").behind);
        c.dropouts.store(2, Ordering::Relaxed);
        assert!(info(&c, "spotify").ends_with(" · 2 dropouts"));
    }

    /// The gear's settings and the loop's buttons, in every kind they come in.
    #[test]
    fn gnome_draws_the_settings() {
        let js = std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("gnome/stemflow@veesh/mix.js"),
        )
        .unwrap();
        for st in panel::demo::states() {
            let p = four().mix_panel_with(&all(), "", Some(st));
            for i in p.setup.iter().flat_map(|r| &r.items) {
                let k = panel::Kind::from(i).name();
                assert!(js.contains(&format!("case '{k}':")), "mix.js: no `{k}`");
            }
            let all_buttons = p.transport.iter().all(|i| matches!(i, Item::Button { .. }));
            assert!(all_buttons && p.transport.len() == 6);
        }
    }

    /// The Android app, off: a model asked for is there at once, with its strips at the
    /// levels they had, and a start takes the mix up again.
    #[test]
    fn off_and_started_again() {
        let c = four();
        c.mix_command("level bass 1.5", &all()).unwrap();
        c.mix_command("split piano on", &all()).unwrap();
        c.settle(&all());
        assert_eq!(
            (c.model().as_str(), c.status().as_str()),
            ("bsrofo_sw_piano", "")
        );
        assert_eq!(c.strips(), ["piano", BAND]);
        assert!(!c.switch_waiting());
        c.choose_model(&all()[0]);
        c.settle(&all());
        assert_eq!(c.strip_level("bass"), 1.5);
        // one that's gone by then: the old one stays
        c.choose_model(&all()[4]);
        c.settle(&[]);
        assert_eq!(c.model(), "bsrofo_sw_bass");
        assert_eq!(c.strips(), ["bass", BAND]);

        let d = Control::new("bass", 1.0, 0.0);
        c.set_hop(1.0);
        d.start(&all()[3]);
        assert_eq!(
            d.stems(),
            ["bass", "vocals", "lead_guitar", "rhythm_guitar"]
        );
        assert_eq!(d.model(), all()[3].id);
    }

    /// Every UI reads every field of the panel, so none leaves a control out.
    #[test]
    fn platforms_draw_every_field() {
        fn keys(v: &serde_json::Value, out: &mut HashSet<String>) {
            match v {
                serde_json::Value::Object(m) => {
                    for (k, v) in m {
                        out.insert(k.clone());
                        // rows of items: drawn as the loop panel's are, tested there
                        if k != "setup" && k != "transport" {
                            keys(v, out);
                        }
                    }
                }
                serde_json::Value::Array(a) => a.iter().for_each(|v| keys(v, out)),
                _ => {}
            }
        }
        let mut want = HashSet::new();
        for p in panels() {
            keys(&serde_json::to_value(&p).unwrap(), &mut want);
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let read = |p: &str| std::fs::read_to_string(root.join(p)).unwrap();
        let swift = read("macos/StemflowBar/Mix.swift");
        let js = read("gnome/stemflow@veesh/mix.js");
        let phone = read("android/app/src/main/kotlin/org/stemflow/app/MixPanel.kt");
        // the phone's now-playing strip and Loops tab have the song and the loop, and
        // its settings say when the model falls behind
        let elsewhere = [
            "title",
            "artist",
            "behind",
            "transport",
            "transport_title",
            "loop_window",
        ];
        for k in &want {
            if !elsewhere.contains(&k.as_str()) {
                assert!(phone.contains(&format!("\"{k}\"")), "MixPanel.kt: no `{k}`");
            }
            assert!(swift.contains(&format!("\"{k}\"")), "Mix.swift: no `{k}`");
            assert!(js.contains(&format!(".{k}")), "mix.js: no `{k}`");
        }
    }
}
