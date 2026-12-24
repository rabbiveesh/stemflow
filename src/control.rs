//! Live mix control: one "balance" value, shared between the audio threads and the
//! D-Bus service (`org.stemflow.Control` on the session bus) that the GNOME
//! extension and hotkeys talk to.
//!
//! Balance runs from -1 to +1 on one line:
//!   -1 = bass solo, band fades in as it rises;  0 = the original mix;
//!   +1 = no bass (play-along), bass fades out as it rises.
//! "Bass" is really the target stem: with another one (`--target vocals` for karaoke,
//! `other` for the horns, ...) the same line runs from that stem solo to none of it. The D-Bus property names stay `Bass` and
//! `Band`; `Target` says which stem `Bass` means.
//! Each half is scaled by *perceived* loudness: 50% sounds half as loud (-10 dB),
//! so the useful quiet range isn't crammed into the bottom of the slider.
//! Any level can also be boosted past full, up to `MAX_LEVEL` (200% = twice as loud,
//! +10 dB); the player's limiter keeps the louder mix from clipping.
//!
//! A model with more stems (`bsrofo_sw_bass+vocals`, `..._bass+vocals+lead_guitar+rhythm_guitar`)
//! adds a level for each of them (D-Bus `Stems` lists every stem the model plays, the
//! target first; `StemLevels` their levels, the target's included): the target, each extra
//! stem and the band (everything else) are then plain levels, and "Band" no longer includes
//! the extras. `Second`/`SecondLevel` are the first extra, for UIs that know only two. The
//! one-line balance still moves the target against the band only.
//!
//! On top of the levels, `crate::mixer` mutes and solos, and leaves some of the model's
//! stems in the band.

#[cfg(target_os = "linux")]
use anyhow::Result;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Highest level: 2.0 sounds twice as loud as the original (+10 dB).
pub const MAX_LEVEL: f32 = 2.0;

pub use crate::stream::MAX_EXTRAS;

/// Every gain the player mixes with: the target, the band, then each extra stem (0 for
/// the ones the model doesn't have).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gains {
    pub target: f32,
    pub band: f32,
    pub extras: [f32; MAX_EXTRAS],
}

impl Gains {
    /// Only the band (the plain, unseparated mix plays from the band's place).
    pub const PLAIN: Gains = Gains {
        target: 0.0,
        band: 1.0,
        extras: [0.0; MAX_EXTRAS],
    };
}

/// Perceived loudness (0.5 = half as loud, 2 = twice as loud) to amplitude: 10 dB per
/// doubling, i.e. gain = p^(log2(10)/2) ≈ p^1.66.
pub fn loudness_to_gain(p: f32) -> f32 {
    let p = p.clamp(0.0, MAX_LEVEL);
    if p == 0.0 {
        0.0
    } else {
        p.powf(std::f32::consts::LOG2_10 / 2.0)
    }
}

/// The truth is two perceived loudnesses: bass and band. The one-slider
/// "balance" is a view onto them; advanced mode sets each directly.
#[derive(Default)]
pub struct Control {
    /// Which stem "bass" refers to (one of `models::STEMS`). Changes when
    /// the menu switches to a model with another target.
    target: Mutex<&'static str>,
    /// The running model's id, the one the menu asked for (until the audio thread
    /// picks it up), and what happened to the last switch ("" when nothing to say).
    model: Mutex<String>,
    want: Mutex<Option<String>>,
    status: Mutex<String>,
    /// Bumped when the audio thread changes something, so the D-Bus side re-announces.
    generation: AtomicU64,
    bass: AtomicU32,
    band: AtomicU32,
    /// Mutes, solos, and the stems left in the band (`crate::mixer`).
    pub mix: Mutex<crate::mixer::Mix>,
    /// Whether a model can keep up here (unset: they all can). The mixer only picks
    /// ones that do.
    #[allow(clippy::type_complexity)]
    pub keeps_up: std::sync::OnceLock<Box<dyn Fn(&crate::models::Model) -> bool + Send + Sync>>,
    /// A multi-stem model's other stems ("vocals", ...) and their loudness.
    extras: Mutex<Vec<&'static str>>,
    extra_levels: [AtomicU32; MAX_EXTRAS],
    /// Latest model run time in microseconds, and how many runs overran the hop.
    pub compute_us: AtomicU64,
    pub overruns: AtomicU64,
    /// Beat click (src/beats.rs): on/off, beats per bar (0 = auto), feel (0.5 half
    /// time, 1, 2 double time), and what the tracker last found ("" = nothing yet).
    click: AtomicBool,
    meter: AtomicU32,
    feel: AtomicU32,
    beats: Mutex<String>,
    /// Looping, when there's a beat model for it.
    pub deck: std::sync::OnceLock<Arc<crate::loopdeck::Deck>>,
}

fn level(v: f32, max: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, max)
    } else {
        1.0
    }
}

impl Control {
    pub fn new(target: &'static str, bass: f32, band: f32) -> Arc<Self> {
        let c = Control {
            target: Mutex::new(target),
            ..Default::default()
        };
        c.set_levels(bass, band);
        for i in 0..MAX_EXTRAS {
            c.set_extra_level(i, 1.0);
        }
        Arc::new(c)
    }
    /// Something the UIs show changed (from another thread): re-announce it.
    pub fn touch(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

    /// The beat options as the looper takes them.
    pub fn beat_settings(&self) -> crate::beats::Settings {
        crate::beats::Settings {
            meter: self.meter() as usize,
            feel: self.feel(),
            ..Default::default()
        }
    }

    /// A `loop ...` command (`loopdeck::Command`). The meter and feel are the
    /// beat options (the click's too): set here, and the loop's bars follow.
    pub fn loop_command(&self, cmd: &str) -> anyhow::Result<()> {
        use crate::loopdeck::Command;
        let c = cmd.parse::<Command>()?;
        // mono in and out are the core's (crate::mono), deck or not
        if let Command::MonoIn(v) | Command::MonoOut(v) = c {
            if matches!(c, Command::MonoIn(_)) {
                crate::mono::set_input(v);
            } else {
                crate::mono::set_output(v);
            }
            self.touch();
            return Ok(());
        }
        let d = self
            .deck
            .get()
            .ok_or_else(|| anyhow::anyhow!("no looping: no beat model"))?;
        match c {
            Command::Meter(m) => self.set_beat_options(self.click(), m, self.feel()),
            Command::Feel(f) => self.set_beat_options(self.click(), self.meter(), f),
            _ => d.command(cmd, self.beat_settings())?,
        }
        self.touch();
        Ok(())
    }

    /// A line a panel sends: `loop ...` or `mix ...`.
    pub fn line(&self, line: &str, models: &std::path::Path) -> anyhow::Result<()> {
        match line.trim().split_once(char::is_whitespace) {
            Some(("loop", c)) => self.loop_command(c),
            Some(("mix", c)) => self.mix_command(c, &crate::models::scan(models)),
            _ => anyhow::bail!("not a loop or mix command: `{line}`"),
        }
    }

    /// The loop panel (`loopdeck::panel`) as JSON, or `null` without looping.
    pub fn loop_panel(&self) -> String {
        self.deck.get().map_or_else(
            || "null".into(),
            |d| {
                crate::loopdeck::panel::build(
                    &d.state(),
                    self.meter(),
                    self.feel(),
                    &crate::bookmarks::all(),
                )
                .json()
            },
        )
    }

    /// The loop for drawing (`loopdeck::Deck::view_json`), or `null`.
    pub fn loop_view(&self, bins: usize) -> String {
        self.deck
            .get()
            .map_or_else(|| "null".into(), |d| d.view_json(bins))
    }

    /// The loop's state as JSON, or `null` without looping.
    pub fn loop_json(&self) -> String {
        self.deck
            .get()
            .map_or_else(|| "null".into(), |d| d.state().json())
    }

    pub fn target(&self) -> &'static str {
        *self.target.lock().unwrap()
    }
    /// The running model's stems besides the target, in its order (at most `MAX_EXTRAS`).
    pub fn extras(&self) -> Vec<&'static str> {
        self.extras.lock().unwrap().clone()
    }
    pub fn set_extras(&self, extras: &[&'static str]) {
        *self.extras.lock().unwrap() = extras.iter().copied().take(MAX_EXTRAS).collect();
    }
    pub fn extra_level(&self, i: usize) -> f32 {
        self.extra_levels
            .get(i)
            .map_or(0.0, |a| f32::from_bits(a.load(Ordering::Relaxed)))
    }
    pub fn set_extra_level(&self, i: usize, v: f32) {
        if let Some(a) = self.extra_levels.get(i) {
            a.store(level(v, MAX_LEVEL).to_bits(), Ordering::Relaxed);
        }
    }
    /// Every stem the model plays, the target first.
    pub fn stems(&self) -> Vec<&'static str> {
        let mut v = vec![self.target()];
        v.extend(self.extras());
        v
    }
    /// Their levels, in the same order.
    pub fn stem_levels(&self) -> Vec<f32> {
        let mut v = vec![self.levels().0];
        v.extend((0..self.extras().len()).map(|i| self.extra_level(i)));
        v
    }
    /// Set stem `i` of `stems()` (0 = the target).
    pub fn set_stem_level(&self, i: usize, v: f32) {
        match i {
            0 => self.set_levels(v, self.levels().1),
            i => self.set_extra_level(i - 1, v),
        }
    }
    /// The first extra stem (a two-stem model's "vocals"), for UIs that know only two.
    pub fn second(&self) -> Option<&'static str> {
        self.extras().first().copied()
    }
    pub fn second_level(&self) -> f32 {
        self.extra_level(0)
    }
    pub fn set_second_level(&self, v: f32) {
        self.set_extra_level(0, v)
    }
    pub fn click(&self) -> bool {
        self.click.load(Ordering::Relaxed)
    }
    pub fn meter(&self) -> u32 {
        self.meter.load(Ordering::Relaxed)
    }
    pub fn feel(&self) -> f32 {
        match f32::from_bits(self.feel.load(Ordering::Relaxed)) {
            f if f == 0.5 || f == 2.0 => f,
            _ => 1.0,
        }
    }
    pub fn set_beat_options(&self, click: bool, meter: u32, feel: f32) {
        let old = (self.meter(), self.feel());
        self.click.store(click, Ordering::Relaxed);
        self.meter.store(meter.min(12), Ordering::Relaxed);
        let feel = if feel == 0.5 || feel == 2.0 {
            feel
        } else {
            1.0
        };
        self.feel.store(feel.to_bits(), Ordering::Relaxed);
        save_beat_options(self);
        // A loop playing takes the new bars too.
        if old != (self.meter(), self.feel()) {
            if let Some(d) = self.deck.get() {
                d.redecode(self.beat_settings());
            }
        }
    }
    pub fn beats(&self) -> String {
        self.beats.lock().unwrap().clone()
    }
    /// For the beat thread: tempo and meter found, announced over D-Bus when it changes.
    pub fn set_beats(&self, s: String) {
        let mut b = self.beats.lock().unwrap();
        if *b != s {
            *b = s;
            drop(b);
            self.generation.fetch_add(1, Ordering::Relaxed);
        }
    }
    pub fn model(&self) -> String {
        self.model.lock().unwrap().clone()
    }
    pub fn set_model(&self, id: &str) {
        *self.model.lock().unwrap() = id.to_string();
    }
    pub fn status(&self) -> String {
        self.status.lock().unwrap().clone()
    }
    fn set_status(&self, s: String) {
        *self.status.lock().unwrap() = s;
        self.generation.fetch_add(1, Ordering::Relaxed);
    }
    /// Ask the audio thread to switch to model `id` at its next hop.
    pub fn request_model(&self, id: &str, label: &str) {
        *self.want.lock().unwrap() = Some(id.to_string());
        self.set_status(format!("Loading {label}…"));
    }
    /// A switch asked for that the audio thread hasn't taken yet.
    pub fn switch_waiting(&self) -> bool {
        self.want.lock().unwrap().is_some()
    }
    /// Whether the mixer may pick `m` (`keeps_up`).
    pub fn usable(&self, m: &crate::models::Model) -> bool {
        self.keeps_up.get().is_none_or(|f| f(m))
    }
    /// For the audio thread: a pending switch, if any.
    pub fn take_request(&self) -> Option<String> {
        self.want.lock().unwrap().take()
    }
    /// For the audio thread: the switch to `id` worked. Its stems have the levels last
    /// used for them.
    pub fn switched(&self, id: &str, target: &'static str, extras: &[&'static str]) {
        self.set_model(id);
        save_model(id);
        let was: Vec<_> = self.stems().into_iter().zip(self.stem_levels()).collect();
        *self.target.lock().unwrap() = target;
        self.set_extras(extras);
        self.switched_mix(id, &was);
        save_levels(self);
        if !self.switch_waiting() {
            self.set_status(String::new());
        }
    }
    /// For the audio thread: the switch failed (and it went back to `self.model()`).
    pub fn switch_failed(&self, id: &str, err: &anyhow::Error) {
        self.switch_failed_mix();
        self.set_status(format!("Couldn't load {id}: {err:#}"));
    }
    /// (bass, band) perceived loudness.
    pub fn levels(&self) -> (f32, f32) {
        (
            f32::from_bits(self.bass.load(Ordering::Relaxed)),
            f32::from_bits(self.band.load(Ordering::Relaxed)),
        )
    }
    pub fn set_levels(&self, bass: f32, band: f32) {
        self.bass
            .store(level(bass, MAX_LEVEL).to_bits(), Ordering::Relaxed);
        self.band
            .store(level(band, MAX_LEVEL).to_bits(), Ordering::Relaxed);
    }
    /// Every gain the player mixes with, as amplitudes (extras the model doesn't have
    /// are 0): the levels, less what's muted; a stem left in the band plays at its level.
    pub fn all_gains(&self) -> Gains {
        let (levels, stems) = (self.stem_levels(), self.stems());
        let mix = self.mix.lock().unwrap();
        let heard = |s: &str, v: f32| {
            if mix.heard(s) {
                loudness_to_gain(v)
            } else {
                0.0
            }
        };
        let band = heard(crate::mixer::BAND, self.levels().1);
        let gain = |i: usize| {
            if mix.folded(stems[i]) {
                band
            } else {
                heard(stems[i], levels[i])
            }
        };
        let mut extras = [0.0; MAX_EXTRAS];
        for i in 1..stems.len() {
            extras[i - 1] = gain(i);
        }
        Gains {
            target: gain(0),
            band,
            extras,
        }
    }
    /// Jump to a named mix ("solo", "full", "nobass", "novocals"); `None` if unknown.
    /// "nobass" takes the lead strip out (`Control::lead`), whatever it is, so the
    /// hotkey works in karaoke too; "novocals" the vocals if they're split out, else
    /// (as "remove" always does) the first extra stem, or the lead.
    pub fn snap(&self, name: &str) -> Option<()> {
        let strips = self.strips();
        let lead = strips[0];
        let second = *strips[..strips.len() - 1].get(1).unwrap_or(&lead);
        match name {
            "solo" => self.solo_only(lead),
            "full" => self.full_mix(),
            "nobass" => self.mute_only(lead),
            "remove" => self.mute_only(second),
            "novocals" => self.mute_only(if strips.contains(&"vocals") {
                "vocals"
            } else {
                second
            }),
            _ => return None,
        }
        Some(())
    }
    /// Balance in [-1, 1]. When both are below full (advanced mode), the quieter one
    /// decides which half of the slider it shows on.
    pub fn balance(&self) -> f32 {
        let lead = self.strip_heard(self.lead());
        let band = self.strip_heard(crate::mixer::BAND);
        if band <= lead {
            band.min(1.0) - 1.0
        } else {
            1.0 - lead.min(1.0)
        }
    }
    pub fn set_balance(&self, b: f32) {
        let b = if b.is_finite() {
            b.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let strips = self.strips();
        let lead = strips[0];
        let level = self.strip_level(lead);
        if b <= 0.0 {
            // sliding out of a solo: everything fades in, not only the band
            if self.soloing() {
                for s in &strips[1..] {
                    self.set_strip_level(s, 1.0 + b);
                }
            }
            // keep any boost while the band fades
            self.set_strip_level(lead, level.max(1.0));
            self.set_strip_level(crate::mixer::BAND, 1.0 + b);
        } else {
            self.set_strip_level(lead, 1.0 - b);
            self.set_strip_level(crate::mixer::BAND, 1.0);
        }
        self.clear_mutes();
    }
    /// What's heard, in words: the solo, else whatever isn't at 100%.
    pub fn describe(&self) -> String {
        let parts: Vec<(String, i32)> = self
            .strips()
            .into_iter()
            .map(|s| {
                let p = (self.strip_heard(s) * 100.0).round() as i32;
                (crate::models::stem_label(s), p)
            })
            .collect();
        let cap = crate::models::cap;
        let playing: Vec<_> = parts.iter().filter(|(_, p)| *p > 0).collect();
        // (one instrument out and only the band heard: "No bass" says it better)
        let band_only = |n: &str| parts.len() == 2 && n == crate::mixer::BAND;
        if let Some((name, p)) = match playing.as_slice() {
            [one] if parts.len() > 1 && !band_only(&one.0) => Some(one),
            _ => None,
        } {
            return match *p {
                100 => format!("{} solo", cap(name)),
                p => format!("{} solo · {p}%", cap(name)),
            };
        }
        let rest: Vec<String> = parts
            .iter()
            .filter(|(_, p)| *p != 100)
            .map(|(name, p)| match p {
                0 => format!("no {name}"),
                p => format!("{name} {p}%"),
            })
            .collect();
        if rest.is_empty() {
            "Full mix".into()
        } else {
            cap(&rest.join(" · "))
        }
    }
}

fn beats_file() -> Option<PathBuf> {
    Some(crate::bookmarks::state_dir()?.join("beats"))
}

/// Click on/off, meter and feel, as "click meter feel" (e.g. "1 0 1").
pub fn load_beat_options(ctl: &Control) {
    let Some(s) = beats_file().and_then(|p| std::fs::read_to_string(p).ok()) else {
        return;
    };
    let v: Vec<&str> = s.split_whitespace().collect();
    if v.len() == 3 {
        ctl.click.store(v[0] == "1", Ordering::Relaxed);
        ctl.meter
            .store(v[1].parse().unwrap_or(0), Ordering::Relaxed);
        ctl.feel.store(
            v[2].parse::<f32>().unwrap_or(1.0).to_bits(),
            Ordering::Relaxed,
        );
    }
}

fn save_beat_options(ctl: &Control) {
    let Some(p) = beats_file() else { return };
    if let Some(d) = p.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let _ = std::fs::write(
        p,
        format!("{} {} {}\n", ctl.click() as u8, ctl.meter(), ctl.feel()),
    );
}

fn model_file() -> Option<PathBuf> {
    Some(crate::bookmarks::state_dir()?.join("model"))
}

/// The model id last switched to from the menu.
pub fn load_model() -> Option<String> {
    let s = std::fs::read_to_string(model_file()?).ok()?;
    Some(s.trim().to_string()).filter(|s| !s.is_empty())
}

fn save_model(id: &str) {
    if let Some(p) = model_file() {
        let _ = std::fs::create_dir_all(p.parent().unwrap());
        let _ = std::fs::write(p, format!("{id}\n"));
    }
}

pub fn save_levels(ctl: &Control) {
    ctl.save_mix();
}

#[cfg(target_os = "linux")]
struct Service {
    ctl: Arc<Control>,
    models: PathBuf,
    app: String,
    latency: f64,
    hop: f64,
}

#[cfg(target_os = "linux")]
impl Service {
    async fn changed(&self, em: &zbus::object_server::SignalEmitter<'_>) {
        save_levels(&self.ctl);
        self.announce(em).await;
    }
    async fn announce(&self, em: &zbus::object_server::SignalEmitter<'_>) {
        let _ = self.target_changed(em).await;
        let _ = self.model_changed(em).await;
        let _ = self.status_changed(em).await;
        let _ = self.balance_changed(em).await;
        let _ = self.bass_changed(em).await;
        let _ = self.band_changed(em).await;
        let _ = self.second_changed(em).await;
        let _ = self.second_level_changed(em).await;
        let _ = self.stems_changed(em).await;
        let _ = self.stem_levels_changed(em).await;
        let _ = self.description_changed(em).await;
        let _ = self.click_changed(em).await;
        let _ = self.meter_changed(em).await;
        let _ = self.feel_changed(em).await;
        let _ = self.beats_changed(em).await;
        let _ = self.loop_state_changed(em).await;
    }
}

#[cfg(target_os = "linux")]
#[zbus::interface(name = "org.stemflow.Control")]
impl Service {
    /// One-slider view: -1 = bass solo, 0 = full mix, +1 = no bass.
    #[zbus(property)]
    fn balance(&self) -> f64 {
        self.ctl.balance() as f64
    }
    #[zbus(property)]
    async fn set_balance(
        &mut self,
        b: f64,
        #[zbus(signal_emitter)] em: zbus::object_server::SignalEmitter<'_>,
    ) {
        self.ctl.set_balance(b as f32);
        self.changed(&em).await;
    }
    /// Bass loudness, 0..2 (0.5 sounds half as loud, above 1 is a boost).
    #[zbus(property)]
    fn bass(&self) -> f64 {
        self.ctl.levels().0 as f64
    }
    #[zbus(property)]
    async fn set_bass(
        &mut self,
        v: f64,
        #[zbus(signal_emitter)] em: zbus::object_server::SignalEmitter<'_>,
    ) {
        let (_, band) = self.ctl.levels();
        self.ctl.set_levels(v as f32, band);
        self.changed(&em).await;
    }
    /// Band (everything not split out) loudness, 0..2.
    #[zbus(property)]
    fn band(&self) -> f64 {
        self.ctl.levels().1 as f64
    }
    #[zbus(property)]
    async fn set_band(
        &mut self,
        v: f64,
        #[zbus(signal_emitter)] em: zbus::object_server::SignalEmitter<'_>,
    ) {
        let (bass, _) = self.ctl.levels();
        self.ctl.set_levels(bass, v as f32);
        self.changed(&em).await;
    }
    /// A two-stem model's second stem ("vocals"), or "" for a one-stem model.
    #[zbus(property)]
    fn second(&self) -> String {
        self.ctl.second().unwrap_or("").to_string()
    }
    /// The second stem's loudness, 0..2 (0 = taken out).
    #[zbus(property)]
    fn second_level(&self) -> f64 {
        self.ctl.second_level() as f64
    }
    #[zbus(property)]
    async fn set_second_level(
        &mut self,
        v: f64,
        #[zbus(signal_emitter)] em: zbus::object_server::SignalEmitter<'_>,
    ) {
        self.ctl.set_second_level(v as f32);
        self.changed(&em).await;
    }
    /// Every stem the running model plays, the target first ("bass", "vocals", ...).
    #[zbus(property)]
    fn stems(&self) -> Vec<String> {
        self.ctl.stems().iter().map(|s| s.to_string()).collect()
    }
    /// The levels of `Stems`, in the same order, each 0..2.
    #[zbus(property)]
    fn stem_levels(&self) -> Vec<f64> {
        self.ctl.stem_levels().iter().map(|&v| v as f64).collect()
    }
    /// Set one stem's level: `i` indexes `Stems` (0 = the target).
    async fn set_stem_level(
        &mut self,
        i: u32,
        v: f64,
        #[zbus(signal_emitter)] em: zbus::object_server::SignalEmitter<'_>,
    ) {
        self.ctl.set_stem_level(i as usize, v as f32);
        self.changed(&em).await;
    }
    /// Human-readable state, e.g. "Band 15%".
    #[zbus(property)]
    fn description(&self) -> String {
        self.ctl.describe()
    }
    /// Which stem `Bass`, solo and remove refer to: "bass", "vocals" (karaoke), "other", ...
    #[zbus(property)]
    fn target(&self) -> String {
        self.ctl.target().to_string()
    }
    /// Every model in the models folder as (id, label), rescanned on each read so new
    /// exports show up without restarting anything.
    #[zbus(property(emits_changed_signal = "false"))]
    fn models(&self) -> Vec<(String, String)> {
        crate::models::scan(&self.models)
            .into_iter()
            .map(|m| (m.id, m.label))
            .collect()
    }
    /// Every model as (id, label, stem key, stem label): what the Stem picker files it
    /// under ("bass+vocals", "Bass + vocals"), so no UI keeps its own list of stems.
    #[zbus(property(emits_changed_signal = "false"))]
    fn model_info(&self) -> Vec<(String, String, String, String)> {
        crate::models::scan(&self.models)
            .into_iter()
            .map(|m| {
                let k = m.stem_key();
                let kl = crate::models::stem_key_label(&k);
                (m.id, m.label, k, kl)
            })
            .collect()
    }
    /// The running model's id. Setting it switches models live (a few seconds of
    /// silence while the new one loads); `Status` says how it went.
    #[zbus(property)]
    fn model(&self) -> String {
        self.ctl.model()
    }
    #[zbus(property)]
    async fn set_model(&mut self, id: String) -> zbus::fdo::Result<()> {
        let m = crate::models::find(&self.models, &id)
            .ok_or_else(|| zbus::fdo::Error::InvalidArgs(format!("no model `{id}`")))?;
        self.ctl.choose_model(&m);
        Ok(())
    }
    /// "Loading …" during a switch, an error if one failed, else empty.
    #[zbus(property)]
    fn status(&self) -> String {
        self.ctl.status()
    }
    #[zbus(property)]
    fn app(&self) -> String {
        self.app.clone()
    }
    /// Seconds from the source to the speakers (excluding device buffers).
    #[zbus(property)]
    fn latency(&self) -> f64 {
        self.latency
    }
    /// Seconds the last model run took; it must stay under `Hop` to keep up.
    #[zbus(property(emits_changed_signal = "false"))]
    fn compute(&self) -> f64 {
        self.ctl.compute_us.load(Ordering::Relaxed) as f64 / 1e6
    }
    #[zbus(property)]
    fn hop(&self) -> f64 {
        self.hop
    }
    #[zbus(property(emits_changed_signal = "false"))]
    fn overruns(&self) -> u64 {
        self.ctl.overruns.load(Ordering::Relaxed)
    }

    /// Beat click: a click on every beat mixed into the output, higher on bar lines.
    #[zbus(property)]
    fn click(&self) -> bool {
        self.ctl.click()
    }
    #[zbus(property)]
    async fn set_click(
        &mut self,
        on: bool,
        #[zbus(signal_emitter)] em: zbus::object_server::SignalEmitter<'_>,
    ) {
        self.ctl
            .set_beat_options(on, self.ctl.meter(), self.ctl.feel());
        if !on {
            self.ctl.set_beats(String::new());
        }
        self.announce(&em).await;
    }
    /// Beats per bar for the bar lines; 0 = let the tracker choose (3-7).
    #[zbus(property)]
    fn meter(&self) -> u32 {
        self.ctl.meter()
    }
    #[zbus(property)]
    async fn set_meter(
        &mut self,
        m: u32,
        #[zbus(signal_emitter)] em: zbus::object_server::SignalEmitter<'_>,
    ) {
        self.ctl
            .set_beat_options(self.ctl.click(), m, self.ctl.feel());
        self.announce(&em).await;
    }
    /// 1 = the beat as decoded, 0.5 = half time, 2 = double time.
    #[zbus(property)]
    fn feel(&self) -> f64 {
        self.ctl.feel() as f64
    }
    #[zbus(property)]
    async fn set_feel(
        &mut self,
        f: f64,
        #[zbus(signal_emitter)] em: zbus::object_server::SignalEmitter<'_>,
    ) {
        self.ctl
            .set_beat_options(self.ctl.click(), self.ctl.meter(), f as f32);
        self.announce(&em).await;
    }
    /// What the tracker last found, e.g. "158 bpm · 4/bar"; "" while there's nothing.
    #[zbus(property)]
    fn beats(&self) -> String {
        self.ctl.beats()
    }

    /// The loop, as JSON (`loopdeck::State`), or `null` without looping. Changes are
    /// announced; the playhead isn't (read it while showing it).
    #[zbus(property)]
    fn loop_state(&self) -> String {
        self.ctl.loop_json()
    }

    /// A loop command: `4` (loop the last 4 bars, or resize), `live`, `again`,
    /// `move <da> <db>`, `shift <beats>`, `click on|off`, `speed <x>`, `pitch <st>`.
    async fn r#loop(
        &mut self,
        cmd: String,
        #[zbus(signal_emitter)] em: zbus::object_server::SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        self.ctl
            .loop_command(&cmd)
            .map_err(|e| zbus::fdo::Error::InvalidArgs(format!("{e:#}")))?;
        let _ = self.loop_state_changed(&em).await;
        Ok(())
    }

    /// The loop for drawing (`loopdeck::Deck::view_json`) with `bins` peaks, or
    /// `null`. Read it while showing it; it isn't announced.
    fn loop_view(&self, bins: u32) -> String {
        self.ctl.loop_view(bins as usize)
    }

    /// The saved loops as a JSON array (`bookmarks::list_json`).
    fn loop_bookmarks(&self) -> String {
        crate::bookmarks::list_json()
    }

    /// The loop panel, as JSON (`loopdeck::panel`): what the extension shows. It
    /// changes when LoopState does.
    fn loop_panel(&self) -> String {
        self.ctl.loop_panel()
    }

    /// Any line a panel's control sends, as the control socket takes it: `loop ...` or
    /// `mix ...` (`crate::mixer::MixCommand`).
    async fn send(
        &mut self,
        line: String,
        #[zbus(signal_emitter)] em: zbus::object_server::SignalEmitter<'_>,
    ) -> zbus::fdo::Result<()> {
        self.ctl
            .line(&line, &self.models)
            .map_err(|e| zbus::fdo::Error::InvalidArgs(format!("{e:#}")))?;
        self.changed(&em).await;
        Ok(())
    }

    /// The mixer panel, as JSON (`crate::mixer`): what the extension's menu shows.
    /// Read it while showing it; any property's change may change it.
    fn mix_panel(&self) -> String {
        let info = crate::mixer::info(&self.ctl, &self.app, self.latency, self.hop);
        self.ctl
            .mix_panel(&crate::models::scan(&self.models), &info)
            .json()
    }

    /// The hotkeys: "solo" or "nobass", or back if it's already so. Returns the balance.
    async fn toggle(
        &mut self,
        name: String,
        #[zbus(signal_emitter)] em: zbus::object_server::SignalEmitter<'_>,
    ) -> zbus::fdo::Result<f64> {
        self.ctl
            .toggle_snap(&name)
            .ok_or_else(|| zbus::fdo::Error::InvalidArgs(format!("unknown snap `{name}`")))?;
        self.changed(&em).await;
        Ok(self.ctl.balance() as f64)
    }

    /// Move the one-slider balance by `step` (e.g. ±0.1); returns the new balance.
    async fn nudge(
        &mut self,
        step: f64,
        #[zbus(signal_emitter)] em: zbus::object_server::SignalEmitter<'_>,
    ) -> f64 {
        self.ctl.set_balance(self.ctl.balance() + step as f32);
        self.changed(&em).await;
        self.ctl.balance() as f64
    }

    /// Jump to "solo", "full", "nobass" or "novocals" (`Control::snap`); returns the
    /// new balance.
    async fn snap(
        &mut self,
        name: String,
        #[zbus(signal_emitter)] em: zbus::object_server::SignalEmitter<'_>,
    ) -> zbus::fdo::Result<f64> {
        self.ctl
            .snap(&name)
            .ok_or_else(|| zbus::fdo::Error::InvalidArgs(format!("unknown snap `{name}`")))?;
        self.changed(&em).await;
        Ok(self.ctl.balance() as f64)
    }
}

#[cfg(target_os = "linux")]
/// Claim `org.stemflow.Control` on the session bus. Keep the returned connection
/// alive for as long as the service should exist.
pub fn serve(
    ctl: Arc<Control>,
    models: PathBuf,
    app: &str,
    latency: f64,
    hop: f64,
) -> Result<zbus::blocking::Connection> {
    let svc = Service {
        ctl: ctl.clone(),
        models,
        app: app.to_string(),
        latency,
        hop,
    };
    let conn = zbus::blocking::connection::Builder::session()?
        .name("org.stemflow.Control")?
        .serve_at("/org/stemflow/Control", svc)?
        .build()?;
    // Re-announce whatever the audio thread changes (model switches, new target).
    let c = conn.clone();
    std::thread::spawn(move || {
        let mut seen = ctl.generation.load(Ordering::Relaxed);
        loop {
            std::thread::sleep(std::time::Duration::from_millis(100));
            let g = ctl.generation.load(Ordering::Relaxed);
            if g == seen {
                continue;
            }
            seen = g;
            let Ok(iface) = c
                .object_server()
                .interface::<_, Service>("/org/stemflow/Control")
            else {
                return;
            };
            let svc = iface.get();
            zbus::block_on(svc.announce(iface.signal_emitter()));
        }
    });
    Ok(conn)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn balance_scale() {
        let c = Control::new("bass", 1.0, 1.0);
        for (b, want) in [(-1.0, (1.0, 0.0)), (0.0, (1.0, 1.0)), (1.0, (0.0, 1.0))] {
            c.set_balance(b);
            let g = c.all_gains();
            assert_eq!((g.target, g.band), want);
            assert_eq!(c.balance(), b);
        }
        // half as loud = -10 dB
        c.set_balance(-0.5);
        let band = c.all_gains().band;
        assert!((20.0 * band.log10() + 10.0).abs() < 0.01, "{band}");
        c.set_balance(-0.85);
        assert_eq!(c.describe(), "Band 15%");
        c.set_balance(0.7);
        assert_eq!(c.describe(), "Bass 30%");
        c.set_levels(0.5, 0.2);
        assert_eq!(c.describe(), "Bass 50% · band 20%");
        let k = Control::new("vocals", 1.0, 1.0);
        k.set_balance(1.0);
        assert_eq!(k.describe(), "No vocals");
        k.set_balance(-1.0);
        assert_eq!(k.describe(), "Vocals solo");
        // boost: twice as loud = +10 dB, kept while the band fades, capped at 200%
        c.set_levels(2.0, 1.0);
        assert!((20.0 * c.all_gains().target.log10() - 10.0).abs() < 0.01);
        assert_eq!((c.balance(), c.describe().as_str()), (0.0, "Bass 200%"));
        c.set_balance(-1.0);
        assert_eq!(c.describe(), "Bass solo · 200%");
        c.set_levels(5.0, 1.0);
        assert_eq!(c.levels().0, MAX_LEVEL);
    }

    #[test]
    fn second_stem() {
        let c = Control::new("bass", 1.0, 1.0);
        c.set_extras(&["vocals"]);
        let g3 = |c: &Control| {
            let g = c.all_gains();
            (g.target, g.band, g.extras[0])
        };
        assert_eq!(
            (g3(&c), c.describe().as_str()),
            ((1.0, 1.0, 1.0), "Full mix")
        );
        for (snap, gains, text) in [
            ("novocals", (1.0, 1.0, 0.0), "No vocals"),
            ("solo", (1.0, 0.0, 0.0), "Bass solo"),
            ("nobass", (0.0, 1.0, 1.0), "No bass"),
            ("full", (1.0, 1.0, 1.0), "Full mix"),
        ] {
            c.snap(snap).unwrap();
            assert_eq!((g3(&c), c.describe().as_str()), (gains, text), "{snap}");
        }
        // three independent levels
        c.set_levels(0.4, 1.0);
        c.set_second_level(0.0);
        assert_eq!(c.describe(), "Bass 40% · no vocals");
        c.set_levels(0.0, 0.0);
        c.set_second_level(1.0);
        assert_eq!(c.describe(), "Vocals solo");
        c.set_levels(2.0, 0.5);
        assert_eq!(c.describe(), "Bass 200% · band 50%");
        // one stem: "novocals" is the old remove-the-target hotkey
        let k = Control::new("vocals", 1.0, 1.0);
        k.snap("novocals").unwrap();
        assert_eq!(k.describe(), "No vocals");
    }

    #[test]
    fn four_stems() {
        let c = Control::new("bass", 1.0, 1.0);
        c.set_extras(&["vocals", "lead_guitar", "rhythm_guitar"]);
        assert_eq!(
            c.stems(),
            ["bass", "vocals", "lead_guitar", "rhythm_guitar"]
        );
        assert_eq!(c.describe(), "Full mix");
        // "novocals" finds the vocals among the extras; the rest stay
        c.snap("novocals").unwrap();
        let g = c.all_gains();
        assert_eq!((g.target, g.extras), (1.0, [0.0, 1.0, 1.0]));
        assert_eq!(c.describe(), "No vocals");
        c.snap("full").unwrap();
        c.set_stem_level(2, 0.0);
        assert_eq!(c.describe(), "No lead guitar");
        c.set_levels(0.0, 0.0);
        c.set_stem_level(1, 0.0);
        c.set_stem_level(2, 1.0);
        c.set_stem_level(3, 0.0);
        assert_eq!(c.describe(), "Lead guitar solo");
        let g = c.all_gains();
        assert_eq!((g.target, g.band, g.extras), (0.0, 0.0, [0.0, 1.0, 0.0]));
        // a two-stem model leaves the unused extras silent
        c.set_extras(&["vocals"]);
        assert_eq!(c.all_gains().extras[1..], [0.0, 0.0]);
    }
}
