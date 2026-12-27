//! The tray icon's panel: the mixer stemflow declares (`mix panel`, src/mixer.rs), drawn.
//! A strip per instrument that's split out, what's left in the band to split out, the
//! loop's buttons, and the settings behind the gear. The texts, colours and the lines
//! the controls send all come from stemflow.

use crate::palette as plum;
use crate::panel::{Item, MixPanel, Strip, Style, Toggle};
use crate::ui::{self, bold, font, hex, Act, Btn};
use eframe::egui::{
    self, Align2, Color32, CursorIcon, Rect, Response, Role, Sense, TextureHandle, Ui, WidgetInfo,
};
use std::collections::HashMap;
use std::time::{Duration, Instant};

pub const WIDTH: f32 = 340.0;
/// How long what stemflow says of a level just moved may be older than the move.
const FRESH: Duration = Duration::from_millis(400);

#[derive(Default)]
pub struct MixUi {
    /// Strips being moved: where to, and when.
    held: HashMap<String, (f64, Instant)>,
    /// The settings show in place of the mixer.
    pub settings: bool,
}

/// What there is to show.
pub enum Show<'a> {
    Mixer(&'a MixPanel),
    /// Not running, or not the mixer yet: what there is to say about it.
    Say(&'a str),
}

/// Draws the panel; the height it needs.
pub fn draw(
    ui: &mut Ui,
    show: Show,
    clef: &TextureHandle,
    window_open: bool,
    st: &mut MixUi,
    acts: &mut Vec<Act>,
) -> f32 {
    ui.painter().rect_filled(ui.max_rect(), 0.0, plum::GROUND);
    let frame = egui::Frame::new().inner_margin(egui::Margin::symmetric(14, 12));
    let r = frame.show(ui, |ui| {
        ui.spacing_mut().item_spacing = egui::vec2(5.0, 5.0);
        let p = match show {
            Show::Mixer(p) => {
                head(ui, &p.title, &p.subtitle, p.notice, clef, st, acts);
                Some(p)
            }
            Show::Say(s) => {
                head(ui, "stemflow", s, false, clef, st, acts);
                None
            }
        };
        if st.settings {
            settings(ui, p, st, acts);
        } else if let Some(p) = p {
            mixer(ui, p, window_open, st, acts);
        }
    });
    r.response.rect.height()
}

fn head(
    ui: &mut Ui,
    title: &str,
    sub: &str,
    notice: bool,
    clef: &TextureHandle,
    st: &mut MixUi,
    acts: &mut Vec<Act>,
) {
    let width = ui.available_width() - 72.0;
    // the song's artist is one line; something to say gets all it needs
    let ink = if notice { plum::LIVE } else { plum::SOFT };
    let one = notice || title == "stemflow";
    let job = |max| {
        let mut j = egui::text::LayoutJob::simple(sub.into(), font(11.5), ink, width);
        (j.wrap.max_rows, j.wrap.break_anywhere) = (max, false);
        j
    };
    let g = ui.painter().layout_job(job(if one { 4 } else { 1 }));
    let h = if sub.is_empty() { 0.0 } else { g.size().y };
    let rect = ui::row(ui, (20.0 + h).max(32.0));
    let top = rect.center().y - (20.0 + h) / 2.0;
    let text = Rect::from_min_size(egui::pos2(rect.left() + 38.0, top), egui::vec2(width, 20.0));
    ui::line(ui, text, title, bold(13.5), plum::INK);
    ui.painter().galley(text.left_bottom(), g, ink);

    let at = Rect::from_center_size(
        egui::pos2(rect.left() + 15.0, rect.center().y),
        egui::Vec2::splat(30.0),
    );
    let r = ui.interact(at, ui.scope_id().with("clef"), Sense::click());
    r.widget_info(|| WidgetInfo::labeled(Role::Button, true, "Start or stop stemflow"));
    if r.hovered() {
        ui.painter().rect_filled(at, 6.0, plum::DIM);
    }
    let uv = Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
    ui.painter()
        .image(clef.id(), at.shrink(2.0), uv, Color32::WHITE);
    ui::focus_ring(ui, &r, at, 6.0);
    if r.on_hover_text("Start or stop stemflow").clicked() {
        acts.push(Act::Toggle);
    }

    let at = Rect::from_center_size(
        egui::pos2(rect.right() - 13.0, rect.center().y),
        egui::Vec2::splat(26.0),
    );
    let r = ui.interact(at, ui.scope_id().with("gear"), Sense::click());
    r.widget_info(|| WidgetInfo::selected(Role::Button, true, st.settings, "Settings"));
    if r.hovered() || st.settings {
        ui.painter()
            .rect_filled(at, 6.0, if st.settings { plum::BUTTON } else { plum::DIM });
    }
    let c = if st.settings { plum::INK } else { plum::SOFT };
    ui::sign(ui, ui::Sign::Gear, at.center(), c);
    ui::focus_ring(ui, &r, at, 6.0);
    if r.on_hover_text("Model, mono, beat click, log, quit")
        .clicked()
    {
        acts.push(Act::Settings);
    }
    ui.add_space(3.0);
}

fn mixer(ui: &mut Ui, p: &MixPanel, window_open: bool, st: &mut MixUi, acts: &mut Vec<Act>) {
    for s in &p.strips {
        strip(ui, s, p, st, acts);
    }
    if !p.rest.is_empty() {
        ui.add_space(3.0);
        rest(ui, p, acts);
    }
    if !p.transport.is_empty() {
        ui.add_space(3.0);
        let r = ui::row(ui, 15.0);
        ui::line(ui, r, &p.transport_title, font(11.5), plum::SOFT);
        let r = ui::row(ui, 24.0);
        ui::buttons(ui, r, &p.transport, "transport", acts);
    }
    ui.add_space(3.0);
    let r = ui::row(ui, 24.0);
    let mut full = Btn::new(&p.full.label);
    full.enabled = p.full.enabled;
    let open = Btn::new(if window_open {
        "Hide the loop window"
    } else {
        "Show the loop window"
    });
    let widths = if p.loop_window {
        vec![full.width(ui), open.width(ui)]
    } else {
        vec![1.0]
    };
    let at = ui::share(r, &widths, 6.0);
    if full.show(ui, at[0], "full").clicked() {
        acts.push(Act::Send(p.full.send.clone()));
    }
    if p.loop_window && open.show(ui, at[1], "loop window").clicked() {
        acts.push(Act::LoopWindow);
    }
}

/// ● back into the band, the level, mute, solo.
fn strip(ui: &mut Ui, s: &Strip, p: &MixPanel, st: &mut MixUi, acts: &mut Vec<Act>) {
    let rect = ui::row(ui, 25.0);
    let bright = hex(&s.bright);
    let square = |right: f32| {
        Rect::from_min_max(
            egui::pos2(right - 25.0, rect.top()),
            egui::pos2(right, rect.bottom()),
        )
    };
    // the band keeps the dot's room, so the bars line up
    if let Some(f) = &s.fold {
        let at = Rect::from_min_size(rect.min, egui::vec2(20.0, rect.height()));
        let r = ui.interact(at, ui.scope_id().with(("fold", &s.id)), Sense::click());
        r.widget_info(|| WidgetInfo::selected(Role::Button, true, f.on, &f.tip));
        let c = if r.is_pointer_button_down_on() {
            bright.gamma_multiply(0.5)
        } else {
            bright
        };
        let mid = egui::pos2(rect.left() + 9.0, rect.center().y);
        if f.on {
            ui.painter().circle_filled(mid, 6.0, c);
        } else {
            ui.painter()
                .circle_stroke(mid, 6.0, egui::Stroke::new(1.0, c));
        }
        ui::focus_ring(
            ui,
            &r,
            Rect::from_center_size(mid, egui::Vec2::splat(14.0)),
            7.0,
        );
        if r.on_hover_text(&f.tip).clicked() {
            acts.push(Act::Send(f.send.clone()));
        }
    }
    let mut key = |ui: &mut Ui, at: Rect, label: &str, t: &Toggle| {
        let mut b = Btn::new(label);
        b.on = Some(t.on);
        (b.fill, b.ink) = if t.on {
            (bright, plum::DARK)
        } else {
            (plum::DIM, plum::SOFT)
        };
        (b.font, b.tip) = (bold(11.5), &t.tip);
        if b.show(ui, at, (label, &s.id)).clicked() {
            acts.push(Act::Send(t.send.clone()));
        }
    };
    key(ui, square(rect.right() - 30.0), "M", &s.mute);
    key(ui, square(rect.right()), "S", &s.solo);
    let bar = Rect::from_min_max(
        egui::pos2(rect.left() + 24.0, rect.top()),
        egui::pos2(rect.right() - 60.0, rect.bottom()),
    );
    level(ui, bar, s, p, st, acts);
}

/// An instrument's level: one thick bar with its name and its % inside. It runs to
/// `max`, with the original level (1) at a notch, `knee` of the way along.
fn level(ui: &mut Ui, rect: Rect, s: &Strip, p: &MixPanel, st: &mut MixUi, acts: &mut Vec<Act>) {
    let sense = if s.loading {
        Sense::hover()
    } else {
        Sense::click_and_drag()
    };
    let r = ui.interact(rect, ui.scope_id().with(("level", &s.id)), sense);
    let moved = st.held.get(&s.id).copied();
    let mine = moved.filter(|(_, at)| r.dragged() || at.elapsed() < FRESH);
    let mut v = mine.map_or(s.level, |(v, _)| v);
    if let Some(to) = change(ui, &r, rect, v, p) {
        v = to.clamp(0.0, p.max);
        st.held.insert(s.id.clone(), (v, Instant::now()));
        acts.push(Act::Slide(
            s.id.clone(),
            s.send.replace("{v}", &format!("{v:.3}")),
        ));
    }
    let text = if mine.is_some() || v != s.level {
        format!("{}%", (v * 100.0).round())
    } else {
        s.text.clone()
    };
    r.widget_info(|| WidgetInfo::slider(!s.loading, v * 100.0, &s.label));
    ui::hand(
        &r,
        ui,
        if s.loading {
            CursorIcon::Default
        } else {
            CursorIcon::ResizeHorizontal
        },
    );

    let lit = s.heard && !s.loading;
    let faint = if lit { 1.0 } else { 0.4 };
    let k = p.knee;
    let along = if v <= 1.0 {
        v * k
    } else {
        k + (v - 1.0) / (p.max - 1.0) * (1.0 - k)
    };
    let x = rect.left() + along as f32 * rect.width();
    let q = ui.painter();
    q.rect_filled(rect, 7.0, plum::TRACK);
    // (cut from a whole bar, so that a low level keeps the rounded corner)
    let cut = q.with_clip_rect(
        Rect::from_min_max(rect.min, egui::pos2(x, rect.bottom())).intersect(q.clip_rect()),
    );
    cut.rect_filled(rect, 7.0, hex(&s.fill).gamma_multiply(faint));
    let edge = Rect::from_min_max(
        egui::pos2(x - 2.0, rect.top()),
        egui::pos2(x, rect.bottom()),
    );
    if v > 0.0 {
        let edge = q.with_clip_rect(edge.intersect(q.clip_rect()));
        edge.rect_filled(rect, 7.0, hex(&s.bright).gamma_multiply(faint));
    }
    // the original level
    let n = (rect.left() + k as f32 * rect.width()).round();
    for y in [rect.top(), rect.bottom() - 4.0] {
        let notch = Rect::from_min_size(egui::pos2(n, y), egui::vec2(1.0, 4.0));
        q.rect_filled(notch, 0.0, Color32::from_white_alpha(90));
    }
    let ink = if lit {
        plum::INK
    } else {
        plum::INK.gamma_multiply(0.55)
    };
    let c = rect.center().y;
    let text = if s.loading { "loading…" } else { &text };
    let z = q.text(
        egui::pos2(rect.right() - 9.0, c),
        Align2::RIGHT_CENTER,
        text,
        font(11.5),
        ink,
    );
    let room = z.left() - rect.left() - 15.0;
    let g = ui::fit(ui, &s.label, font(12.5), ink, room);
    let at = egui::pos2(rect.left() + 9.0, c - g.size().y / 2.0);
    ui.painter().galley(at, g, ink);
    ui::focus_ring(ui, &r, rect, 7.0);
}

/// Where the bar was moved to: by a drag, the wheel or the arrow keys.
fn change(ui: &Ui, r: &Response, rect: Rect, v: f64, p: &MixPanel) -> Option<f64> {
    if !r.sense.interactive() {
        return None;
    }
    if let Some(at) = r.interact_pointer_pos() {
        let x = f64::from((at.x - rect.left()) / rect.width()).clamp(0.0, 1.0);
        // it catches at the original level
        let to = if (x - p.knee).abs() < 0.02 {
            1.0
        } else if x < p.knee {
            x / p.knee
        } else {
            1.0 + (x - p.knee) / (1.0 - p.knee) * (p.max - 1.0)
        };
        return (to != v).then_some(to);
    }
    let wheel = if r.hovered() {
        ui.input(|i| f64::from(i.smooth_scroll_delta().y)) * 0.002
    } else {
        0.0
    };
    let d = wheel + 0.05 * ui::arrows(ui, r);
    (d != 0.0).then_some(v + d)
}

/// "In the band:" and a chip for each, as many to a line as fit.
fn rest(ui: &mut Ui, p: &MixPanel, acts: &mut Vec<Act>) {
    let width = ui.available_width();
    let lead = ui
        .painter()
        .layout_no_wrap(p.rest_title.clone(), font(11.5), plum::SOFT);
    let mut at = ui::row(ui, 22.0);
    let mut x = lead.size().x + 6.0;
    let y = at.center().y - lead.size().y / 2.0;
    ui.painter()
        .galley(egui::pos2(at.left(), y), lead, plum::SOFT);
    for r in &p.rest {
        let label = format!("+ {}", r.label);
        let mut b = Btn::new(&label);
        (b.fill, b.ink, b.radius, b.tip) = (plum::DIM, hex(&r.bright), 11.0, &r.tip);
        let w = b.width(ui).min(width);
        if x > 0.0 && x + w > width {
            at = ui::row(ui, 22.0);
            x = 0.0;
        }
        let place = Rect::from_min_size(egui::pos2(at.left() + x, at.top()), egui::vec2(w, 22.0));
        if b.show(ui, place, ("rest", &r.id)).clicked() {
            acts.push(Act::Send(r.send.clone()));
        }
        x += w + 5.0;
    }
}

/// Behind the gear: the panel's settings, then the app's own.
fn settings(ui: &mut Ui, p: Option<&MixPanel>, st: &mut MixUi, acts: &mut Vec<Act>) {
    let rows = p.map_or(&[][..], |p| &p.setup);
    for item in rows.iter().filter(|r| !r.hidden).flat_map(|r| &r.items) {
        match item {
            Item::Text { text, style } => {
                let r = ui::row(ui, 18.0);
                let (f, c) = match style {
                    Style::Title => (bold(12.5), plum::INK),
                    Style::Normal => (font(12.5), plum::INK),
                    Style::Small => (font(11.5), plum::SOFT),
                };
                ui::line(ui, r, text, f, c);
            }
            Item::Button {
                label, send, on, ..
            } => {
                if ui::tick(ui, label, *on == Some(true), "").clicked() {
                    acts.push(Act::Send(send.clone()));
                }
            }
            Item::Switch {
                label,
                on,
                send,
                tip,
            } => {
                if ui::tick(ui, label, *on, tip).clicked() {
                    acts.push(Act::Send(send.clone()));
                }
            }
            Item::Choice {
                title,
                options,
                selected,
            } => {
                let r = ui::row(ui, 18.0);
                ui::line(ui, r, title, font(11.5), plum::SOFT);
                for (k, o) in options.iter().enumerate() {
                    let r = ui::row(ui, 24.0);
                    let mut b = Btn::new(&o.label).lit(Some(*selected == Some(k)), false);
                    b.left = true;
                    if *selected != Some(k) {
                        b.fill = plum::DIM;
                    }
                    if b.show(ui, r, ("choice", title, k)).clicked() {
                        acts.push(Act::Send(o.send.clone()));
                    }
                }
                ui.add_space(3.0);
            }
            // not settings: only in the loop window
            Item::Share { .. }
            | Item::Qr { .. }
            | Item::Scan { .. }
            | Item::Nudge { .. }
            | Item::Slider { .. }
            | Item::LoopView { .. }
            | Item::Bookmarks { .. } => {}
        }
    }
    ui.add_space(3.0);
    let r = ui::row(ui, 24.0);
    let own = [
        ("Open log", Act::OpenLog),
        ("Earlier logs", Act::LogFolder),
        ("Quit stemflow", Act::Quit),
    ];
    let made = own.map(|(label, act)| (Btn::new(label), act));
    let widths: Vec<f32> = made.iter().map(|(b, _)| b.width(ui)).collect();
    for ((b, act), at) in made.into_iter().zip(ui::share(r, &widths, 5.0)) {
        let id = b.label;
        if b.show(ui, at, id).clicked() {
            st.settings = false;
            acts.push(act);
        }
    }
}
