//! The controls both windows are made of, in the brand's colours (palette.rs).

use crate::palette as plum;
use crate::panel::{Ask, Item};
use eframe::egui::{
    self, Align2, Color32, CursorIcon, FontFamily, FontId, Rect, Response, Role, Sense, Stroke, Ui,
    WidgetInfo,
};

/// What the person did, for the app to carry out.
#[derive(Debug, Clone, PartialEq)]
pub enum Act {
    Send(Vec<String>),
    /// A slider moving: only the last line for `key` counts.
    Slide(String, String),
    /// Put the answer to this line on the clipboard.
    Copy(String),
    /// Send these once there's a name.
    Ask(AskFor),
    Toggle,
    Settings,
    LoopWindow,
    OpenLog,
    LogFolder,
    Quit,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AskFor {
    pub title: String,
    pub text: String,
    pub ok: String,
    pub value: String,
    pub lines: Vec<String>,
}

impl AskFor {
    pub fn new(a: &Ask, lines: &[String]) -> Self {
        AskFor {
            title: a.title.clone(),
            text: a.text.clone(),
            ok: a.ok.clone(),
            value: a.value.clone(),
            lines: lines.to_vec(),
        }
    }
}

pub fn hex(s: &str) -> Color32 {
    Color32::from_hex(s).unwrap_or(plum::BAND)
}

pub fn font(size: f32) -> FontId {
    FontId::proportional(size)
}

pub fn bold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name("bold".into()))
}

/// `s` cut to `width` with an ellipsis.
pub fn fit(
    ui: &Ui,
    s: &str,
    font: FontId,
    color: Color32,
    width: f32,
) -> std::sync::Arc<egui::Galley> {
    let mut job = egui::text::LayoutJob::simple_singleline(s.into(), font, color);
    job.wrap = egui::text::TextWrapping::truncate_at_width(width.max(0.0));
    ui.painter().layout_job(job)
}

/// One line of text in `rect`, cut if it's longer; the whole of it on hover.
pub fn line(ui: &mut Ui, rect: Rect, s: &str, font: FontId, color: Color32) {
    let g = fit(ui, s, font, color, rect.width());
    let cut = g.elided;
    let y = rect.center().y - g.size().y / 2.0;
    ui.painter().galley(egui::pos2(rect.left(), y), g, color);
    let r = ui.interact(rect, ui.scope_id().with(("line", s)), Sense::hover());
    r.widget_info(|| WidgetInfo::labeled(Role::Label, true, s));
    if cut {
        r.on_hover_text(s);
    }
}

/// The next line of the column, `h` high.
pub fn row(ui: &mut Ui, h: f32) -> Rect {
    ui.allocate_exact_size(egui::vec2(ui.available_width(), h), Sense::hover())
        .0
}

/// `rect` shared out by `weights`, `gap` apart.
pub fn share(rect: Rect, weights: &[f32], gap: f32) -> Vec<Rect> {
    let room = rect.width() - gap * weights.len().saturating_sub(1) as f32;
    let sum: f32 = weights.iter().sum();
    let mut x = rect.left();
    weights
        .iter()
        .map(|w| {
            let w = room * w / sum;
            let r = Rect::from_min_size(egui::pos2(x, rect.top()), egui::vec2(w, rect.height()));
            x += w + gap;
            r
        })
        .collect()
}

/// A flat rounded button.
pub struct Btn<'a> {
    pub label: &'a str,
    pub enabled: bool,
    pub on: Option<bool>,
    pub fill: Color32,
    pub ink: Color32,
    pub radius: f32,
    pub font: FontId,
    pub left: bool,
    pub tip: &'a str,
    /// Drawn in place of the label.
    pub sign: Option<Sign>,
}

/// Small pictures, drawn: Windows' fonts and egui's don't share these characters.
#[derive(Clone, Copy, PartialEq)]
pub enum Sign {
    Back,
    Forward,
    Gear,
    Pencil,
    Bin,
    Copy,
    Tick,
}

pub fn sign(ui: &Ui, s: Sign, c: egui::Pos2, ink: Color32) {
    let p = ui.painter();
    let v = |x: f32, y: f32| c + egui::vec2(x, y);
    let thin = Stroke::new(1.4, ink);
    let path = |at: Vec<egui::Pos2>| egui::Shape::line(at, thin);
    match s {
        Sign::Back | Sign::Forward => {
            let k = if s == Sign::Back { -1.0 } else { 1.0 };
            let at = vec![v(-3.5 * k, -4.5), v(4.0 * k, 0.0), v(-3.5 * k, 4.5)];
            p.add(egui::Shape::convex_polygon(at, ink, Stroke::NONE));
        }
        Sign::Gear => {
            p.circle_stroke(c, 5.0, Stroke::new(2.0, ink));
            for k in 0..8 {
                let d = egui::Vec2::angled(k as f32 * std::f32::consts::TAU / 8.0);
                p.line_segment([c + d * 5.5, c + d * 8.0], Stroke::new(2.4, ink));
            }
            p.circle_filled(c, 1.6, ink);
        }
        Sign::Pencil => {
            let at = vec![
                v(-5.0, 5.0),
                v(-4.2, 1.8),
                v(2.4, -4.8),
                v(4.8, -2.4),
                v(-1.8, 4.2),
                v(-5.0, 5.0),
            ];
            p.add(path(at));
        }
        Sign::Copy => {
            let one = |a, b| egui::Rect::from_min_max(a, b);
            let inside = egui::StrokeKind::Middle;
            p.rect_stroke(one(v(-2.0, -2.0), v(5.0, 5.5)), 1.5, thin, inside);
            p.add(path(vec![v(-4.5, 2.5), v(-4.5, -5.0), v(2.5, -5.0)]));
        }
        Sign::Tick => {
            p.add(path(vec![v(-4.5, 0.5), v(-1.0, 4.0), v(5.0, -4.0)]));
        }
        Sign::Bin => {
            p.add(path(vec![
                v(-4.0, -3.0),
                v(-3.2, 5.0),
                v(3.2, 5.0),
                v(4.0, -3.0),
            ]));
            p.add(path(vec![v(-5.5, -3.0), v(5.5, -3.0)]));
            p.add(path(vec![
                v(-1.8, -3.0),
                v(-1.8, -5.0),
                v(1.8, -5.0),
                v(1.8, -3.0),
            ]));
        }
    }
}

impl<'a> Btn<'a> {
    pub fn new(label: &'a str) -> Self {
        Btn {
            label,
            enabled: true,
            on: None,
            fill: plum::BUTTON,
            ink: plum::INK,
            radius: 6.0,
            font: font(12.0),
            left: false,
            tip: "",
            sign: None,
        }
    }

    /// On is green, `accent` (Live) orange.
    pub fn lit(mut self, on: Option<bool>, accent: bool) -> Self {
        self.on = on;
        let fill = match (on, accent) {
            (Some(true), _) => Some(plum::GREEN),
            (_, true) if self.enabled => Some(plum::LIVE),
            _ => None,
        };
        if let Some(f) = fill {
            (self.fill, self.ink) = (f, plum::DARK);
        }
        self
    }

    pub fn width(&self, ui: &Ui) -> f32 {
        let g = ui
            .painter()
            .layout_no_wrap(self.label.into(), self.font.clone(), self.ink);
        g.size().x.ceil() + 16.0
    }

    pub fn show(
        self,
        ui: &mut Ui,
        rect: Rect,
        id: impl std::hash::Hash + std::fmt::Debug,
    ) -> Response {
        let sense = if self.enabled {
            Sense::click()
        } else {
            Sense::hover()
        };
        let r = ui.interact(rect, ui.scope_id().with(id), sense);
        let name = if self.tip.is_empty() {
            self.label
        } else {
            self.tip
        };
        r.widget_info(|| match self.on {
            Some(on) => WidgetInfo::selected(Role::Button, self.enabled, on, name),
            None => WidgetInfo::labeled(Role::Button, self.enabled, name),
        });
        let p = ui.painter();
        p.rect_filled(
            rect,
            self.radius,
            if self.enabled { self.fill } else { plum::DIM },
        );
        let glow = match (self.enabled, r.is_pointer_button_down_on(), r.hovered()) {
            (true, true, _) => 40,
            (true, _, true) => 18,
            _ => 0,
        };
        if glow > 0 {
            p.rect_filled(rect, self.radius, Color32::from_white_alpha(glow));
        }
        focus_ring(ui, &r, rect, self.radius);
        let ink = if self.enabled { self.ink } else { plum::FAINT };
        if let Some(s) = self.sign {
            sign(ui, s, rect.center(), ink);
        } else {
            let g = fit(
                ui,
                self.label,
                self.font,
                ink,
                rect.width() - if self.left { 14.0 } else { 6.0 },
            );
            let x = if self.left {
                rect.left() + 7.0
            } else {
                rect.center().x - g.size().x / 2.0
            };
            let at = egui::pos2(x, rect.center().y - g.size().y / 2.0);
            ui.painter().galley(at, g, ink);
        }
        if self.tip.is_empty() {
            r
        } else {
            r.on_hover_text(self.tip)
        }
    }
}

pub fn focus_ring(ui: &Ui, r: &Response, rect: Rect, radius: f32) {
    if r.has_focus() {
        let s = Stroke::new(1.5, plum::WATER);
        ui.painter()
            .rect_stroke(rect, radius, s, egui::StrokeKind::Outside);
    }
}

/// A panel's buttons side by side over the whole of `rect`, each at least as wide as its
/// text where there's room.
pub fn buttons(ui: &mut Ui, rect: Rect, items: &[Item], id: &str, acts: &mut Vec<Act>) {
    let made: Vec<_> = items
        .iter()
        .filter_map(|i| match i {
            Item::Button {
                label,
                send,
                enabled,
                on,
                ask,
                accent,
            } => {
                let mut b = Btn::new(label);
                b.enabled = *enabled;
                Some((b.lit(*on, *accent), send, ask))
            }
            _ => None,
        })
        .collect();
    let weights: Vec<f32> = made.iter().map(|(b, ..)| b.width(ui)).collect();
    for ((k, (b, send, ask)), r) in made.into_iter().enumerate().zip(share(rect, &weights, 5.0)) {
        if b.show(ui, r, (id, k)).clicked() {
            acts.push(match ask {
                Some(a) => Act::Ask(AskFor::new(a, send)),
                None => Act::Send(send.clone()),
            });
        }
    }
}

/// A line that's switched on or off by pressing it, with a tick when it's on.
pub fn tick(ui: &mut Ui, label: &str, on: bool, tip: &str) -> Response {
    let rect = row(ui, 26.0);
    let r = ui.interact(rect, ui.scope_id().with(("tick", label)), Sense::click());
    r.widget_info(|| WidgetInfo::selected(Role::CheckBox, true, on, label));
    let p = ui.painter();
    if r.hovered() {
        p.rect_filled(rect, 6.0, plum::DIM);
    }
    let c = egui::pos2(rect.left() + 14.0, rect.center().y);
    let mark = Rect::from_center_size(c, egui::vec2(14.0, 14.0));
    p.rect_filled(mark, 4.0, if on { plum::GREEN } else { plum::TRACK });
    if on {
        let s = Stroke::new(2.0, plum::DARK);
        let (a, b, d) = (
            c + egui::vec2(-3.5, 0.0),
            c + egui::vec2(-1.0, 3.0),
            c + egui::vec2(4.0, -3.0),
        );
        p.line_segment([a, b], s);
        p.line_segment([b, d], s);
    }
    focus_ring(ui, &r, rect, 6.0);
    let text = Rect::from_min_max(egui::pos2(rect.left() + 30.0, rect.top()), rect.max);
    let g = fit(ui, label, font(12.5), plum::INK, text.width() - 4.0);
    let at = egui::pos2(text.left(), text.center().y - g.size().y / 2.0);
    ui.painter().galley(at, g, plum::INK);
    if tip.is_empty() {
        r
    } else {
        r.on_hover_text(tip)
    }
}

/// The loop window's speed and pitch: label, slider, value. Gives the new value.
#[allow(clippy::too_many_arguments)]
pub fn slider(
    ui: &mut Ui,
    rect: Rect,
    label: &str,
    range: (f64, f64),
    step: f64,
    snap: Option<f64>,
    value: f64,
    text: &str,
) -> Option<f64> {
    let (lo, hi) = range;
    let step = step.max(1e-6);
    let mid = Rect::from_min_max(
        egui::pos2(rect.left() + 52.0, rect.top()),
        egui::pos2(rect.right() - 52.0, rect.bottom()),
    );
    let p = ui.painter();
    p.text(
        rect.left_center(),
        Align2::LEFT_CENTER,
        label,
        font(12.5),
        plum::INK,
    );
    p.text(
        rect.right_center(),
        Align2::RIGHT_CENTER,
        text,
        font(12.5),
        plum::INK,
    );
    let r = ui.interact(
        mid,
        ui.scope_id().with(("slider", label)),
        Sense::click_and_drag(),
    );
    r.widget_info(|| WidgetInfo::slider(true, value, label));
    let track = Rect::from_center_size(mid.center(), egui::vec2(mid.width(), 4.0));
    let x = track.left() + ((value - lo) / (hi - lo).max(1e-9)) as f32 * track.width();
    let p = ui.painter();
    p.rect_filled(track, 2.0, plum::TRACK);
    p.rect_filled(
        Rect::from_min_max(track.min, egui::pos2(x, track.bottom())),
        2.0,
        plum::GREEN,
    );
    p.circle_filled(egui::pos2(x, track.center().y), 7.0, plum::INK);
    focus_ring(ui, &r, mid, 6.0);
    let to = |v: f64| {
        let v = ((v / step).round() * step).clamp(lo, hi);
        match snap {
            Some(s) if (v - s).abs() < 2.0 * step => s,
            _ => v,
        }
    };
    if let Some(at) = r.interact_pointer_pos() {
        let v =
            to(lo + f64::from((at.x - track.left()) / track.width()).clamp(0.0, 1.0) * (hi - lo));
        return (v != value).then_some(v);
    }
    let keys = arrows(ui, &r);
    // (a step off the snap has to clear it)
    (keys != 0.0)
        .then(|| (value + keys * step * if snap == Some(value) { 2.0 } else { 1.0 }).clamp(lo, hi))
}

/// Left and right pressed on a focused control: -1, 0 or 1.
pub fn arrows(ui: &Ui, r: &Response) -> f64 {
    if !r.has_focus() {
        return 0.0;
    }
    ui.memory_mut(|m| {
        m.set_focus_lock_filter(
            r.id,
            egui::EventFilter {
                horizontal_arrows: true,
                ..Default::default()
            },
        )
    });
    ui.input(|i| {
        f64::from(i.key_pressed(egui::Key::ArrowRight))
            - f64::from(i.key_pressed(egui::Key::ArrowLeft))
    })
}

pub fn hand(r: &Response, ui: &Ui, c: CursorIcon) {
    if r.hovered() || r.dragged() {
        ui.ctx().set_cursor_icon(c);
    }
}

/// The look, and Windows' own font.
pub fn style(ctx: &egui::Context) {
    let mut f = egui::FontDefinitions::default();
    let mut bold = f.families[&FontFamily::Proportional].clone();
    for (name, file, list) in [
        ("segoe", "segoeui.ttf", None),
        ("segoe-bold", "seguisb.ttf", Some(&mut bold)),
    ] {
        let dir = std::env::var("SystemRoot").unwrap_or_else(|_| "C:\\Windows".into());
        if let Ok(b) = std::fs::read(std::path::Path::new(&dir).join("Fonts").join(file)) {
            f.font_data.insert(
                name.into(),
                std::sync::Arc::new(egui::FontData::from_owned(b)),
            );
            let list = match list {
                Some(l) => l,
                None => f.families.get_mut(&FontFamily::Proportional).unwrap(),
            };
            list.insert(0, name.into());
        }
    }
    f.families.insert(FontFamily::Name("bold".into()), bold);
    ctx.set_fonts(f);
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(|s| {
        let v = &mut s.visuals;
        v.panel_fill = plum::GROUND;
        v.window_fill = plum::GROUND;
        v.window_stroke = Stroke::new(1.0, plum::PRESSED);
        v.extreme_bg_color = plum::DARK;
        v.override_text_color = Some(plum::INK);
        v.selection.bg_fill = plum::WATER_DEEP;
        v.selection.stroke = Stroke::new(1.0, plum::WATER);
        s.interaction.tooltip_delay = 0.6;
    });
}
