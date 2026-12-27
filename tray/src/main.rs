//! stemflow's tray app for Windows, the counterpart of the Mac's menu bar app
//! (macos/StemflowBar) and the GNOME extension (gnome/stemflow@veesh).
//!
//! Talks to `stemflow live` over its control socket and starts and stops it. All the
//! audio logic, the levels and what the panels hold live in stemflow; this draws them.
//! The icon opens the mixer; the loop has a window of its own.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod engine;
mod icon;
mod looper;
mod mix;
#[allow(dead_code)] // the whole palette, used or not
mod palette;
mod panel;
mod platform;
#[cfg(test)]
mod tests;
mod ui;

use eframe::egui::{self, Align2, ViewportBuilder, ViewportCommand, ViewportId};
use engine::{Engine, Job, Open, Seen};
use icon::Look;
use platform::{Event, Key, Platform};
use std::sync::atomic::Ordering::Relaxed;
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use ui::{Act, AskFor};

/// A hotkey's step on the line from solo to no bass.
const STEP: &str = "0.1";
/// How long a message stays on screen.
const NOTE: Duration = Duration::from_millis(1500);

fn loop_window() -> ViewportId {
    ViewportId::from_hash_of("loop")
}

fn note_window() -> ViewportId {
    ViewportId::from_hash_of("note")
}

/// What the panel and the loop window share.
struct Shared {
    seen: Arc<Mutex<Seen>>,
    open: Arc<Open>,
    jobs: Sender<Job>,
    looper: Mutex<looper::LoopUi>,
    ask: Mutex<Option<AskFor>>,
    quit: std::sync::atomic::AtomicBool,
}

impl Shared {
    fn look(&self) -> Look {
        let s = self.seen.lock().unwrap();
        match &s.state {
            Some(j) => {
                let behind = s.mix.as_ref().is_some_and(|p| p.behind);
                if behind || j["overruns"].as_u64().unwrap_or(0) > 0 {
                    Look::Behind
                } else {
                    Look::On
                }
            }
            None if s.starting.is_some() => Look::Starting,
            None => Look::Off,
        }
    }

    fn job(&self, j: Job) {
        let _ = self.jobs.send(j);
    }

    fn act(&self, ctx: &egui::Context, a: Act) {
        match a {
            Act::Send(l) => self.job(Job::Send(l)),
            Act::Slide(k, l) => self.job(Job::Slide(k, l)),
            Act::Copy(l) => self.job(Job::Copy(l)),
            Act::Ask(a) => *self.ask.lock().unwrap() = Some(a),
            Act::Toggle => self.job(Job::Toggle),
            Act::LoopWindow => self.show_loop(ctx, !self.open.loops.load(Relaxed)),
            Act::OpenLog => platform::open(&engine::log_file(0)),
            Act::LogFolder => platform::open(&engine::state_dir()),
            Act::Quit => {
                self.quit.store(true, Relaxed);
                ctx.request_repaint_of(ViewportId::ROOT);
            }
            Act::Settings => {} // the panel's own
        }
    }

    fn show_loop(&self, ctx: &egui::Context, on: bool) {
        self.open.loops.store(on, Relaxed);
        self.job(Job::Look);
        ctx.request_repaint_of(ViewportId::ROOT);
    }

    /// The loop window's contents.
    fn draw_loop(&self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        let mut acts = Vec::new();
        {
            let mut s = self.seen.lock().unwrap();
            let copy = s.copy.take();
            let why = match &s.state {
                None => "stemflow is off",
                Some(j) if j["loop"].is_null() => "No looping: there is no beat model",
                Some(_) => "",
            };
            let st = &mut self.looper.lock().unwrap();
            if let Some((line, text)) = copy {
                ctx.copy_text(text);
                st.copied = Some((line, Instant::now()));
            }
            looper::draw(ui, s.loops.as_ref(), why, s.pic.as_ref(), st, &mut acts);
            self.open.bins.store(st.bins, Relaxed);
            let title = looper::title(s.loops.as_ref());
            if ctx.input(|i| i.viewport().title.as_ref() != Some(&title)) {
                ctx.send_viewport_cmd(ViewportCommand::Title(title));
            }
        }
        let mut ask = self.ask.lock().unwrap();
        if let Some(done) = ask.as_mut().and_then(|a| looper::ask(&ctx, a)) {
            *ask = None;
            acts.extend(done.map(Act::Send));
        }
        drop(ask);
        let close = egui::KeyboardShortcut::new(egui::Modifiers::CTRL, egui::Key::W);
        if ctx.input_mut(|i| i.viewport().close_requested() || i.consume_shortcut(&close)) {
            self.show_loop(&ctx, false);
        }
        for a in acts {
            self.act(&ctx, a);
        }
    }

    /// The message: where the mix is after a hotkey.
    fn draw_note(&self, ui: &mut egui::Ui) {
        let all = ui.max_rect();
        ui.painter().rect_filled(all, 0.0, palette::GROUND);
        let Some(n) = self.seen.lock().unwrap().note.clone() else {
            return;
        };
        let mid = all.center() - egui::vec2(0.0, if n.level.is_some() { 12.0 } else { 0.0 });
        let g = ui::fit(
            ui,
            &n.text,
            ui::bold(14.5),
            palette::INK,
            all.width() - 24.0,
        );
        ui.painter().galley(mid - g.size() / 2.0, g, palette::INK);
        if let Some(v) = n.level {
            let bar = egui::Rect::from_center_size(
                all.center() + egui::vec2(0.0, 16.0),
                egui::vec2(all.width() - 48.0, 5.0),
            );
            ui.painter().rect_filled(bar, 2.5, palette::TRACK);
            let to = egui::vec2(bar.width() * v.clamp(0.0, 1.0), bar.height());
            ui.painter()
                .rect_filled(egui::Rect::from_min_size(bar.min, to), 2.5, palette::GREEN);
        }
    }
}

struct App {
    shared: Arc<Shared>,
    platform: Platform,
    events: Receiver<Event>,
    mix: mix::MixUi,
    clef: Option<(Look, egui::TextureHandle)>,
    /// The panel shows, for the icon at this place (in pixels).
    shown: Option<egui::Pos2>,
    /// It has had the keyboard since it opened, so losing it closes it.
    focused: bool,
    closed: Instant,
    height: f32,
    /// The loop window and the message as last put up.
    others: (bool, bool),
}

impl App {
    fn new(cc: &eframe::CreationContext) -> Result<Self, Box<dyn std::error::Error + Send + Sync>> {
        ui::style(&cc.egui_ctx);
        let (jobs, inbox) = std::sync::mpsc::channel();
        let (seen, open) = (Arc::<Mutex<Seen>>::default(), Arc::<Open>::default());
        let ctx = cc.egui_ctx.clone();
        let watching = open.clone();
        Engine::start(seen.clone(), open.clone(), inbox, move || {
            ctx.request_repaint_of(ViewportId::ROOT);
            if watching.loops.load(Relaxed) {
                ctx.request_repaint_of(loop_window());
            }
        });
        let (tell, events) = std::sync::mpsc::channel();
        let ctx = cc.egui_ctx.clone();
        let platform = Platform::new(move |e| {
            let _ = tell.send(e);
            ctx.request_repaint_of(ViewportId::ROOT);
        })?;
        if !platform.taken.is_empty() {
            let text = format!("Another program has {}", platform.taken.join(", "));
            seen.lock().unwrap().note = Some(engine::Note {
                text,
                level: None,
                at: Instant::now(),
            });
        }
        let shared = Shared {
            seen,
            open,
            jobs,
            looper: Mutex::default(),
            ask: Mutex::default(),
            quit: false.into(),
        };
        Ok(App {
            shared: Arc::new(shared),
            platform,
            events,
            mix: mix::MixUi::default(),
            clef: None,
            shown: None,
            focused: false,
            closed: Instant::now() - Duration::from_secs(9),
            height: 200.0,
            others: (false, false),
        })
    }

    fn event(&mut self, ctx: &egui::Context, e: Event) {
        let sh = &self.shared;
        match e {
            Event::Icon(x, y) => {
                // the press that took the keyboard from the open panel has closed it
                if self.shown.is_some() || self.closed.elapsed() < Duration::from_millis(400) {
                    self.hide(ctx);
                } else {
                    self.show(ctx, egui::pos2(x as f32, y as f32));
                }
            }
            Event::Hotkey(k) => sh.job(match k {
                Key::Left => Job::Show(format!("nudge -{STEP}")),
                Key::Right => Job::Show(format!("nudge {STEP}")),
                Key::Solo => Job::Show("toggle solo".into()),
                Key::NoBass => Job::Show("toggle nobass".into()),
                Key::Running => Job::Toggle,
                Key::Loop => Job::ToggleLoop,
            }),
            Event::Toggle => sh.job(Job::Toggle),
            Event::OpenLog => sh.act(ctx, Act::OpenLog),
            Event::Quit => sh.act(ctx, Act::Quit),
        }
    }

    fn show(&mut self, ctx: &egui::Context, icon: egui::Pos2) {
        self.shown = Some(icon);
        self.focused = false;
        self.mix.settings = false;
        self.shared.open.panel.store(true, Relaxed);
        self.shared.job(Job::Look);
        self.place(ctx);
        ctx.send_viewport_cmd(ViewportCommand::Visible(true));
        ctx.send_viewport_cmd(ViewportCommand::Focus);
    }

    fn hide(&mut self, ctx: &egui::Context) {
        self.shown = None;
        self.closed = Instant::now();
        self.shared.open.panel.store(false, Relaxed);
        ctx.send_viewport_cmd(ViewportCommand::Visible(false));
    }

    /// The panel at its size, by the icon.
    fn place(&self, ctx: &egui::Context) {
        let size = egui::vec2(mix::WIDTH, self.height);
        ctx.send_viewport_cmd(ViewportCommand::InnerSize(size));
        let Some(icon) = self.shown else { return };
        let Some(area) = platform::work_area(f64::from(icon.x), f64::from(icon.y)) else {
            return;
        };
        let k = ctx.pixels_per_point();
        let at = platform::beside(icon, size * k, area, 8.0 * k);
        ctx.send_viewport_cmd(ViewportCommand::OuterPosition((at.to_vec2() / k).to_pos2()));
    }

    fn quit(&self) -> ! {
        let (done, wait) = std::sync::mpsc::channel();
        self.shared.job(Job::Quit(done));
        let _ = wait.recv_timeout(Duration::from_secs(12));
        std::process::exit(0)
    }
}

impl eframe::App for App {
    fn logic(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        while let Ok(e) = self.events.try_recv() {
            self.event(ctx, e);
        }
        if self.shared.quit.load(Relaxed) {
            self.quit();
        }
        self.platform.look(self.shared.look());
        // The other windows come and go with a pass of this one, which hidden gets none.
        let left = self
            .shared
            .seen
            .lock()
            .unwrap()
            .note
            .as_ref()
            .map(|n| NOTE.saturating_sub(n.at.elapsed()));
        let left = left.filter(|l| !l.is_zero());
        if let Some(l) = left {
            ctx.request_repaint_after(l);
        }
        let want = (self.shared.open.loops.load(Relaxed), left.is_some());
        if want != self.others {
            self.others = want;
            ctx.send_viewport_cmd(ViewportCommand::RequestPaintWhileHidden);
        }
        if want.1 {
            ctx.request_repaint_of(note_window());
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let look = self.shared.look();
        if self.clef.as_ref().is_none_or(|(l, _)| *l != look) {
            let t = ctx.load_texture("clef", icon::image(look, 96), egui::TextureOptions::LINEAR);
            self.clef = Some((look, t));
        }
        let mut acts = Vec::new();
        let height = {
            let s = self.shared.seen.lock().unwrap();
            let say = match (&s.state, &s.starting) {
                (Some(_), _) if s.mismatch => {
                    "This stemflow and its tray app are different versions: build both, then switch it off and on".into()
                }
                (Some(_), _) => String::new(),
                (None, Some((since, model))) => {
                    let model = if model.is_empty() { "the model" } else { model };
                    format!("Loading {model}… {} s", since.elapsed().as_secs())
                }
                (None, None) if s.error.is_empty() => "Off: press the clef to start".into(),
                (None, None) => s.error.clone(),
            };
            let show = match &s.mix {
                Some(p) if s.state.is_some() => mix::Show::Mixer(p),
                _ => mix::Show::Say(&say),
            };
            let clef = &self.clef.as_ref().expect("just loaded").1;
            mix::draw(ui, show, clef, self.others.0, &mut self.mix, &mut acts)
        };
        for a in acts {
            match a {
                Act::Settings => self.mix.settings = !self.mix.settings,
                a => {
                    let away = a == Act::LoopWindow && !self.shared.open.loops.load(Relaxed);
                    self.shared.act(&ctx, a);
                    if away {
                        self.hide(&ctx);
                    }
                }
            }
        }
        if (height - self.height).abs() > 0.5 {
            self.height = height;
            self.place(&ctx);
        }
        if self.shown.is_some() {
            let has = ctx.input(|i| i.viewport().focused) == Some(true);
            let esc = ctx.input(|i| i.key_pressed(egui::Key::Escape));
            if self.focused && !has || esc {
                self.hide(&ctx);
            }
            self.focused |= has;
        }

        if self.others.0 {
            let b = ViewportBuilder::default()
                .with_title("stemflow loop")
                .with_icon(window_icon())
                .with_inner_size(looper::SIZE)
                .with_min_inner_size(looper::MIN);
            let sh = self.shared.clone();
            ctx.show_viewport_deferred(loop_window(), b, move |ui, _| sh.draw_loop(ui));
        }
        if self.others.1 {
            let size = egui::vec2(260.0, 76.0);
            let mut b = ViewportBuilder::default()
                .with_title("stemflow")
                .with_inner_size(size)
                .with_decorations(false)
                .with_resizable(false)
                .with_taskbar(false)
                .with_always_on_top()
                .with_active(false)
                .with_mouse_passthrough(true);
            if let Some(a) = platform::work_area(0.0, 0.0) {
                let k = ctx.pixels_per_point();
                let at = Align2::CENTER_BOTTOM
                    .align_size_within_rect(size * k, a)
                    .min;
                b = b.with_position(egui::pos2(at.x / k, at.y / k - 90.0));
            }
            let sh = self.shared.clone();
            ctx.show_viewport_deferred(note_window(), b, move |ui, _| sh.draw_note(ui));
        }
    }
}

fn window_icon() -> Arc<egui::IconData> {
    static ICON: std::sync::OnceLock<Arc<egui::IconData>> = std::sync::OnceLock::new();
    let make = || {
        let rgba = icon::rgba(Look::On, 64, palette::SOFT);
        Arc::new(egui::IconData {
            rgba,
            width: 64,
            height: 64,
        })
    };
    ICON.get_or_init(make).clone()
}

fn main() -> eframe::Result {
    if !platform::only_one() {
        return Ok(());
    }
    let viewport = ViewportBuilder::default()
        .with_title("stemflow")
        .with_icon(window_icon())
        .with_inner_size([mix::WIDTH, 200.0])
        .with_decorations(false)
        .with_resizable(false)
        .with_taskbar(false)
        .with_always_on_top()
        .with_visible(false);
    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        "stemflow",
        options,
        Box::new(|cc| Ok(Box::new(App::new(cc)?))),
    )
}
