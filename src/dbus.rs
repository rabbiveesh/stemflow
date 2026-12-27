//! The mix over D-Bus (`org.stemflow.Control` on the session bus): what the GNOME
//! extension and the hotkeys talk to.

use crate::control::{save_levels, Control};
use anyhow::Result;
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;

struct Service {
    ctl: Arc<Control>,
    models: PathBuf,
    app: String,
    hop: f64,
}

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
    /// Seconds from the source to the speakers (measured; without the hardware's own delay).
    #[zbus(property(emits_changed_signal = "false"))]
    fn latency(&self) -> f64 {
        self.ctl.lag()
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
    /// Silences heard in the middle of the music.
    #[zbus(property(emits_changed_signal = "false"))]
    fn dropouts(&self) -> u64 {
        self.ctl.dropouts.load(Ordering::Relaxed)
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

    /// The message for a panel's `loop share ...` line (`crate::share`).
    fn loop_share(&self, line: &str) -> zbus::fdo::Result<String> {
        let what = line.trim().trim_start_matches("loop share").trim();
        crate::share::message(what).map_err(|e| zbus::fdo::Error::InvalidArgs(format!("{e:#}")))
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
        let info = crate::mixer::info(&self.ctl, &self.app, self.hop);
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

/// Claim `org.stemflow.Control` on the session bus. Keep the returned connection
/// alive for as long as the service should exist.
pub fn serve(
    ctl: Arc<Control>,
    models: PathBuf,
    app: &str,
    hop: f64,
) -> Result<zbus::blocking::Connection> {
    let svc = Service {
        ctl: ctl.clone(),
        models,
        app: app.to_string(),
        hop,
    };
    let conn = zbus::blocking::connection::Builder::session()?
        .name("org.stemflow.Control")?
        .serve_at("/org/stemflow/Control", svc)?
        .build()?;
    // Re-announce whatever the audio thread changes (model switches, new target).
    let c = conn.clone();
    std::thread::spawn(move || {
        let mut seen = ctl.generation();
        loop {
            std::thread::sleep(std::time::Duration::from_millis(100));
            let g = ctl.generation();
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
