//! The loop window: the loop panel stemflow declares (`loop panel`,
//! src/loopdeck/panel.rs), drawn, and the loop itself, from `loop view`. A window rather
//! than part of the panel, so that it can stay open while you play.

use crate::palette as plum;
use crate::panel::{Item, LoopPanel, LoopPic, Row, Style};
use crate::ui::{self, bold, font, Act, AskFor, Btn, Sign};
use eframe::egui::{self, Align2, Color32, CursorIcon, Rect, Role, Sense, Ui, WidgetInfo};
use std::time::{Duration, Instant};

pub const SIZE: egui::Vec2 = egui::vec2(830.0, 440.0);
pub const MIN: egui::Vec2 = egui::vec2(780.0, 400.0);
const SIDE: f32 = 250.0;
const QR: f32 = 145.0;
/// How long a copy button says it has copied.
const COPIED: Duration = Duration::from_millis(1500);

#[derive(Default)]
pub struct LoopUi {
    search: String,
    /// The end being dragged (false: the start), and the beat it's at.
    drag: Option<(bool, i64)>,
    /// Held still on a beat since then.
    held: Option<(Instant, i64)>,
    /// The line whose answer was just put on the clipboard.
    pub copied: Option<(String, Instant)>,
    /// How many bars of the waveform fit.
    pub bins: u32,
}

/// Where a row goes, by its id. One that isn't known goes under the rest, so a row
/// added in Rust is never missing.
#[derive(PartialEq, Clone, Copy)]
enum Place {
    /// The window's title, the line on top, the "Bars" menu, the column on the right.
    Title,
    Top,
    Hint,
    Bars,
    Side,
    /// A line of the middle: rows with the same number share it.
    Line(u8),
    /// A setting: behind the panel's gear (panel.rs SETUP_ROWS).
    Setup,
}

fn place(id: &str) -> Place {
    match id {
        "now" => Place::Title,
        "info" | "strip" => Place::Top,
        "hint" => Place::Hint,
        "beat" | "actions" => Place::Bars,
        "view" => Place::Line(0),
        "grab" | "transport" => Place::Line(1),
        "units" | "edit" => Place::Line(2),
        "speed" => Place::Line(3),
        "pitch" => Place::Line(4),
        "chips" => Place::Line(5),
        "bookmarks" | "share" | "sync" | "qr" | "scan" | "pair" | "unpair" => Place::Side,
        "stems_only" | "mono" => Place::Setup,
        _ => Place::Line(6),
    }
}

/// The window's title: what's playing.
pub fn title(p: Option<&LoopPanel>) -> String {
    let now = p.and_then(|p| p.rows.iter().find(|r| place(&r.id) == Place::Title));
    match now.and_then(|r| r.items.first()) {
        Some(Item::Text { text, .. }) if !text.is_empty() => text.clone(),
        _ => "stemflow loop".into(),
    }
}

/// Whether there's a loop to draw.
pub fn has_loop(p: Option<&LoopPanel>) -> bool {
    p.is_some_and(|p| p.rows.iter().any(|r| r.id == "view" && !r.hidden))
}

/// `why`: what to say when there's no panel.
pub fn draw(
    ui: &mut Ui,
    p: Option<&LoopPanel>,
    why: &str,
    pic: Option<&LoopPic>,
    st: &mut LoopUi,
    acts: &mut Vec<Act>,
) {
    let all = ui.max_rect();
    ui.painter().rect_filled(all, 0.0, plum::GROUND);
    let Some(p) = p.filter(|p| !p.rows.is_empty()) else {
        ui.painter().text(
            all.center(),
            Align2::CENTER_CENTER,
            why,
            font(13.0),
            plum::SOFT,
        );
        return;
    };
    let shown = |at: Place| {
        p.rows
            .iter()
            .filter(move |r| !r.hidden && place(&r.id) == at)
    };

    let side = Rect::from_min_max(egui::pos2(all.right() - SIDE, all.top()), all.max);
    ui.painter().rect_filled(side, 0.0, plum::SIDE);
    ui.scope_builder(
        egui::UiBuilder::new().max_rect(side.shrink2(egui::vec2(12.0, 12.0))),
        |ui| {
            ui.spacing_mut().item_spacing = egui::vec2(6.0, 8.0);
            // the saved loops take the room the other rows leave
            let tall = |r: &Row| match r.items.first() {
                Some(Item::Qr { .. }) => QR,
                Some(Item::Text { .. }) => 16.0,
                _ => 24.0,
            };
            let saved = |r: &Row| matches!(r.items.first(), Some(Item::Bookmarks { .. }));
            let rest: f32 = shown(Place::Side)
                .filter(|r| !saved(r))
                .map(|r| tall(r) + 8.0)
                .sum();
            let list = ui.available_height() - rest;
            for r in shown(Place::Side) {
                if saved(r) {
                    let at = ui::row(ui, list);
                    ui.scope_builder(egui::UiBuilder::new().max_rect(at), |ui| {
                        bookmarks(ui, &r.items[0], st, acts);
                    });
                } else {
                    let at = ui::row(ui, tall(r));
                    middle(ui, at, &[r], None, st, acts);
                }
            }
        },
    );

    let body = Rect::from_min_max(
        all.min + egui::vec2(16.0, 14.0),
        egui::pos2(side.left() - 16.0, all.bottom() - 16.0),
    );
    ui.scope_builder(egui::UiBuilder::new().max_rect(body), |ui| {
        ui.spacing_mut().item_spacing = egui::vec2(6.0, 8.0);
        top(ui, &p.rows, acts);
        for r in shown(Place::Hint) {
            let at = ui::row(ui, 15.0);
            texts(ui, at, r);
        }
        ui.spacing_mut().item_spacing.y = 12.0;
        // the loop view takes the room the other lines leave
        let lines: Vec<(u8, Vec<&Row>)> = (0..=6)
            .map(|n| (n, shown(Place::Line(n)).collect::<Vec<_>>()))
            .filter(|(_, r)| !r.is_empty())
            .collect();
        let tall = |n: u8| if n == 2 { 38.0 } else { 26.0 };
        let rest: f32 = lines
            .iter()
            .filter(|l| l.0 != 0)
            .map(|l| tall(l.0) + 12.0)
            .sum();
        let view = (ui.available_height() - rest).max(110.0);
        for (n, rows) in lines {
            let at = ui::row(ui, if n == 0 { view } else { tall(n) });
            middle(ui, at, &rows, pic, st, acts);
        }
    });
}

fn texts(ui: &mut Ui, at: Rect, r: &Row) {
    for i in &r.items {
        if let Item::Text { text, style } = i {
            let (f, c) = match style {
                Style::Title => (bold(13.5), plum::INK),
                Style::Normal => (font(13.0), plum::INK),
                Style::Small => (font(12.0), plum::SOFT),
            };
            ui::line(ui, at, text, f, c);
        }
    }
}

/// The text takes the room, the buttons stay at the right.
fn top(ui: &mut Ui, rows: &[Row], acts: &mut Vec<Act>) {
    let at = ui::row(ui, 26.0);
    let mut right = at.right();
    let here = |p: Place| rows.iter().filter(move |r| !r.hidden && place(&r.id) == p);
    if here(Place::Bars).next().is_some() {
        let mut b = Btn::new("Bars");
        b.tip = "When the bar lines are off";
        let w = b.width(ui);
        let r = Rect::from_min_max(
            egui::pos2(right - w, at.top()),
            egui::pos2(right, at.bottom()),
        );
        let r = b.show(ui, r, "bars");
        egui::Popup::menu(&r)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .align(egui::RectAlign::BOTTOM_END)
            .frame(egui::Frame::popup(ui.style()).inner_margin(12))
            .width(360.0)
            .show(|ui| {
                ui.spacing_mut().item_spacing.y = 8.0;
                for r in here(Place::Bars) {
                    let buttons = r.items.iter().all(|i| matches!(i, Item::Button { .. }));
                    if buttons {
                        let at = ui::row(ui, 26.0);
                        ui::buttons(ui, at, &r.items, &r.id, acts);
                    } else {
                        for i in &r.items {
                            let at = ui::row(ui, 26.0);
                            choice(ui, at, i, true, acts);
                        }
                    }
                }
            });
        right -= w + 8.0;
    }
    let of = |b: bool| {
        here(Place::Top)
            .filter(move |r| r.items.iter().all(|i| matches!(i, Item::Button { .. })) == b)
    };
    for r in of(true) {
        let w: f32 = r
            .items
            .iter()
            .map(|i| match i {
                Item::Button { label, .. } => Btn::new(label).width(ui) + 5.0,
                _ => 0.0,
            })
            .sum::<f32>()
            - 5.0;
        let place = Rect::from_min_max(
            egui::pos2(right - w, at.top()),
            egui::pos2(right, at.bottom()),
        );
        ui::buttons(ui, place, &r.items, &r.id, acts);
        right -= w + 8.0;
    }
    for r in of(false) {
        texts(
            ui,
            Rect::from_min_max(at.min, egui::pos2(right, at.bottom())),
            r,
        );
    }
}

/// A line of the middle: its rows side by side, choices as wide as they are and the rest
/// sharing what's left.
fn middle(
    ui: &mut Ui,
    at: Rect,
    rows: &[&Row],
    pic: Option<&LoopPic>,
    st: &mut LoopUi,
    acts: &mut Vec<Act>,
) {
    let own: Vec<Option<f32>> = rows
        .iter()
        .map(|r| match r.items.first() {
            Some(i @ Item::Choice { .. }) => Some(choice(ui, at, i, false, acts)),
            _ => None,
        })
        .collect();
    let gaps = 16.0 * (rows.len() - 1) as f32;
    let taken: f32 = own.iter().flatten().sum();
    let left = own.iter().filter(|w| w.is_none()).count().max(1) as f32;
    let each = (at.width() - gaps - taken) / left;
    let mut x = at.left();
    for (r, w) in rows.iter().zip(own) {
        let w = w.unwrap_or(each);
        let at = Rect::from_min_size(egui::pos2(x, at.top()), egui::vec2(w, at.height()));
        x += w + 16.0;
        if r.items.iter().all(|i| matches!(i, Item::Button { .. })) {
            ui::buttons(ui, at, &r.items, &r.id, acts);
            continue;
        }
        for (i, at) in r
            .items
            .iter()
            .zip(ui::share(at, &vec![1.0; r.items.len()], 6.0))
        {
            item(ui, at, i, pic, st, acts);
        }
    }
}

fn item(
    ui: &mut Ui,
    at: Rect,
    i: &Item,
    pic: Option<&LoopPic>,
    st: &mut LoopUi,
    acts: &mut Vec<Act>,
) {
    match i {
        Item::Text { .. } => texts(
            ui,
            at,
            &Row {
                id: String::new(),
                hidden: false,
                items: vec![i.clone()],
            },
        ),
        Item::Button { .. } => ui::buttons(ui, at, std::slice::from_ref(i), "one", acts),
        Item::Switch {
            label,
            on,
            send,
            tip,
        } => {
            let r = ui.scope_builder(egui::UiBuilder::new().max_rect(at), |ui| {
                ui::tick(ui, label, *on, tip)
            });
            if r.inner.clicked() {
                acts.push(Act::Send(send.clone()));
            }
        }
        Item::Choice { .. } => {
            // side by side at the bottom of a taller line
            let low = Rect::from_min_max(egui::pos2(at.left(), at.bottom() - 24.0), at.max);
            choice(ui, low, i, true, acts);
        }
        Item::Nudge {
            label,
            note,
            back,
            forward,
        } => {
            let mid = egui::pos2(at.center().x, at.top() + 5.0);
            ui.painter()
                .text(mid, Align2::CENTER_CENTER, label, bold(9.5), plum::SOFT);
            let low = Rect::from_min_max(egui::pos2(at.left(), at.bottom() - 24.0), at.max);
            for ((k, send, way), at) in [
                (Sign::Back, back, "earlier"),
                (Sign::Forward, forward, "later"),
            ]
            .into_iter()
            .zip(ui::share(low, &[1.0, 1.0], 4.0))
            {
                let tip = format!("{label} {way}: {note}");
                let mut b = Btn::new("");
                (b.tip, b.sign) = (&tip, Some(k));
                if b.show(ui, at, (label, way)).clicked() {
                    acts.push(Act::Send(send.clone()));
                }
            }
        }
        Item::Slider {
            label,
            min,
            max,
            step,
            snap,
            value,
            text,
            send,
        } => {
            if let Some(v) = ui::slider(ui, at, label, (*min, *max), *step, *snap, *value, text) {
                let v = if *step >= 1.0 {
                    format!("{v:.0}")
                } else {
                    format!("{v:.2}")
                };
                acts.push(Act::Slide(label.clone(), send.replace("{v}", &v)));
            }
        }
        Item::LoopView { edges, bar1 } => view(ui, at, pic, edges, bar1, st, acts),
        Item::Share {
            label,
            send,
            enabled,
        } => {
            let done = just_copied(ui, st, send);
            let mut b = Btn::new(if done { "Copied" } else { label });
            b.enabled = *enabled;
            b.tip = "Copy a message with the loops, to send";
            if b.show(ui, at, ("share", send)).clicked() {
                acts.push(Act::Copy(send.clone()));
            }
        }
        Item::Qr { rows } => qr(ui, at, rows),
        Item::Scan { label, send } => {
            // (hidden on a computer: it has no camera to point)
            if Btn::new(label).show(ui, at, "scan").clicked() {
                acts.push(Act::Send(send.clone()));
            }
        }
        Item::Bookmarks { .. } => {}
    }
}

fn just_copied(ui: &Ui, st: &LoopUi, line: &str) -> bool {
    let since = st.copied.as_ref().filter(|c| c.0 == line);
    let left = since.map_or(Duration::ZERO, |c| COPIED.saturating_sub(c.1.elapsed()));
    if !left.is_zero() {
        ui.ctx().request_repaint_after(left);
    }
    !left.is_zero()
}

/// A code for the phone to scan, dark on white.
fn qr(ui: &mut Ui, at: Rect, rows: &[String]) {
    let r = ui.interact(at, ui.scope_id().with("qr"), Sense::hover());
    let name = "A code to scan with stemflow on the phone";
    r.widget_info(|| WidgetInfo::labeled(Role::Image, true, name));
    if rows.is_empty() {
        return;
    }
    // whole pixels a square, or a scanner sees seams
    let k = ui.ctx().pixels_per_point();
    let n = rows.len() as f32;
    let px = (at.width().min(at.height()) * k / n).floor().max(1.0) / k;
    let corner = at.center() - egui::Vec2::splat(n * px / 2.0);
    let corner = egui::pos2((corner.x * k).round() / k, (corner.y * k).round() / k);
    let square = |x: usize, y: usize, w: f32| {
        let min = corner + egui::vec2(x as f32, y as f32) * px;
        Rect::from_min_size(min, egui::Vec2::splat(w))
    };
    let q = ui.painter();
    q.rect_filled(square(0, 0, n * px), 0.0, Color32::WHITE);
    for (y, r) in rows.iter().enumerate() {
        for (x, _) in r.bytes().enumerate().filter(|c| c.1 == b'1') {
            q.rect_filled(square(x, y, px), 0.0, Color32::BLACK);
        }
    }
}

/// Its title and the options side by side; the width it takes. Only measures it without
/// `show`.
fn choice(ui: &mut Ui, at: Rect, i: &Item, show: bool, acts: &mut Vec<Act>) -> f32 {
    let Item::Choice {
        title,
        options,
        selected,
    } = i
    else {
        return 0.0;
    };
    let lead = ui
        .painter()
        .layout_no_wrap(title.clone(), font(12.0), plum::SOFT);
    let mut x = if title.is_empty() {
        0.0
    } else {
        lead.size().x + 8.0
    };
    if show {
        let y = at.center().y - lead.size().y / 2.0;
        ui.painter()
            .galley(egui::pos2(at.left(), y), lead, plum::SOFT);
    }
    for (k, o) in options.iter().enumerate() {
        let b = Btn::new(&o.label).lit(Some(*selected == Some(k)), false);
        let w = b.width(ui);
        let r = Rect::from_min_size(
            egui::pos2(at.left() + x, at.top()),
            egui::vec2(w, at.height()),
        );
        if show && b.show(ui, r, (title, k)).clicked() {
            acts.push(Act::Send(o.send.clone()));
        }
        x += w + 4.0;
    }
    x - 4.0
}

/// The waveform of the loop with a bar either side: a tick on every beat, numbered bar
/// lines, the ends and the playhead. Drag an end to move it (it snaps to the beats);
/// hold or right-click a beat to make it bar 1.
fn view(
    ui: &mut Ui,
    rect: Rect,
    pic: Option<&LoopPic>,
    edges: &str,
    bar1: &str,
    st: &mut LoopUi,
    acts: &mut Vec<Act>,
) {
    st.bins = (rect.width() / 2.0) as u32;
    let q = ui.painter().with_clip_rect(rect);
    q.rect_filled(rect, 6.0, plum::DARK);
    let r = ui.interact(rect, ui.scope_id().with("view"), Sense::click_and_drag());
    r.widget_info(|| WidgetInfo::labeled(Role::Canvas, true, "The loop: drag an end to move it"));
    let Some(p) = pic else { return };
    let x = |f: f64| rect.left() + (f / p.to.max(1.0)) as f32 * rect.width();
    let near = |px: f32| {
        let by = |b: &&(f64, f64, i64)| (x(b.0) - px).abs();
        p.beats
            .iter()
            .min_by(|a, b| by(a).total_cmp(&by(b)))
            .map(|b| b.2)
    };
    let (mut s, mut e) = (x(p.start), x(p.end));
    // the end within reach of the pointer
    let end_at = |px: f32| {
        let (a, b) = ((px - s).abs(), (px - e).abs());
        (a.min(b) < 18.0).then_some(b < a)
    };
    let hover = r.hover_pos().and_then(|h| end_at(h.x));
    if hover.is_some() || st.drag.is_some() {
        ui::hand(&r, ui, CursorIcon::ResizeHorizontal);
    }
    let bar_one = |i: i64| Act::Send(vec![bar1.replace("{beat}", &i.to_string())]);
    if r.secondary_clicked() {
        acts.extend(
            r.interact_pointer_pos()
                .and_then(|at| near(at.x))
                .map(bar_one),
        );
    }
    let (down, at, from) = ui.input(|i| {
        (
            i.pointer.primary_down(),
            i.pointer.interact_pos(),
            i.pointer.press_origin(),
        )
    });
    if down && r.is_pointer_button_down_on() {
        if let (Some(at), Some(from)) = (at, from) {
            let start = st.held.is_none() && st.drag.is_none();
            if start {
                match (end_at(from.x), near(from.x)) {
                    (Some(end), _) => st.drag = Some((end, if end { p.b } else { p.a })),
                    (None, Some(i)) => st.held = Some((Instant::now(), i)),
                    _ => {}
                }
            }
            if let (Some((_, b)), Some(i)) = (&mut st.drag, near(at.x)) {
                *b = i;
            }
            if let Some((since, i)) = st.held {
                if (at - from).length() > 6.0 {
                    // moved off: not a hold (nor is it again until the next press)
                    st.held = Some((since, -1));
                } else if i >= 0 && since.elapsed() > Duration::from_millis(500) {
                    st.held = Some((since, -1));
                    acts.push(bar_one(i));
                } else {
                    ui.ctx().request_repaint_after(Duration::from_millis(50));
                }
            }
        }
    } else {
        st.held = None;
        if let Some((end, i)) = st.drag.take() {
            let (a, b) = if end { (p.a, i) } else { (i, p.b) };
            if a < b && (a, b) != (p.a, p.b) {
                let line = edges
                    .replace("{a}", &a.to_string())
                    .replace("{b}", &b.to_string());
                acts.push(Act::Send(vec![line]));
            }
        }
    }

    // the loop, with the end being dragged where it would land
    if let Some((end, i)) = st.drag {
        if let Some(b) = p.beats.iter().find(|b| b.2 == i) {
            *(if end { &mut e } else { &mut s }) = x(b.0);
        }
    }
    let mid = rect.center().y + 8.0;
    let full = |a: f32, b: f32| {
        Rect::from_min_max(egui::pos2(a, rect.top()), egui::pos2(b, rect.bottom()))
    };
    q.rect_filled(full(s, e), 0.0, plum::GREEN.gamma_multiply(0.13));
    // the waveform, dimmer outside the loop
    let w = rect.width() / p.peaks.len().max(1) as f32;
    for (k, v) in p.peaks.iter().enumerate() {
        let px = rect.left() + k as f32 * w;
        let c = if px >= s && px < e {
            plum::GREEN.gamma_multiply(0.8)
        } else {
            plum::SOFT.gamma_multiply(0.35)
        };
        let a = (*v as f32 * rect.height() * 0.4).max(0.5);
        let bar = Rect::from_min_size(
            egui::pos2(px, mid - a),
            egui::vec2((w - 0.5).max(0.5), 2.0 * a),
        );
        q.rect_filled(bar, 0.0, c);
    }
    // beats and bars, bars numbered from the loop's first bar line
    let mut bar = 0;
    for &(f, line, i) in &p.beats {
        let (px, line) = (x(f), line > 0.0);
        let (y, c) = if line {
            (rect.top(), 0.7)
        } else {
            (rect.bottom() - 10.0, 0.25)
        };
        q.vline(
            px,
            y..=rect.bottom(),
            egui::Stroke::new(1.0, plum::SOFT.gamma_multiply(c)),
        );
        if line && i >= p.a {
            bar += 1;
            if i < p.b {
                q.text(
                    egui::pos2(px + 5.0, rect.top() + 2.0),
                    Align2::LEFT_TOP,
                    bar,
                    bold(10.5),
                    plum::SOFT,
                );
            }
        }
    }
    // the ends, with a grip, and the playhead
    for px in [s, e] {
        q.rect_filled(full(px - 1.5, px + 1.5), 0.0, plum::GREEN);
        let grip = Rect::from_center_size(egui::pos2(px, mid), egui::vec2(10.0, 28.0));
        q.rect_filled(grip, 3.0, plum::GREEN);
    }
    if p.playing {
        let px = x(p.playhead);
        q.rect_filled(full(px - 1.0, px + 1.0), 0.0, plum::LIVE);
    }
}

/// The saved loops, with a search field, by recording; each plays, renames or deletes.
fn bookmarks(ui: &mut Ui, i: &Item, st: &mut LoopUi, acts: &mut Vec<Act>) {
    let Item::Bookmarks {
        title,
        search_hint,
        empty,
        no_match,
        groups,
    } = i
    else {
        return;
    };
    ui.spacing_mut().item_spacing = egui::vec2(6.0, 8.0);
    let at = ui::row(ui, 20.0);
    ui::line(ui, at, title, bold(13.5), plum::INK);
    let field = egui::TextEdit::singleline(&mut st.search)
        .hint_text(search_hint.as_str())
        .font(font(12.5))
        .desired_width(f32::INFINITY);
    ui.add(field);
    let q = st.search.trim().to_lowercase();
    egui::ScrollArea::vertical()
        .auto_shrink([false, false])
        .show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 2.0;
            let mut any = false;
            for g in groups {
                let marks: Vec<_> = g.marks.iter().filter(|m| m.search.contains(&q)).collect();
                if marks.is_empty() {
                    continue;
                }
                if any {
                    ui.add_space(8.0);
                }
                any = true;
                let at = ui::row(ui, 18.0);
                ui::line(ui, at, &g.title, font(11.5), plum::SOFT);
                for m in marks {
                    let at = ui::row(ui, 24.0);
                    let cut = at.right() - 74.0;
                    let mut b = Btn::new(&m.label);
                    (b.left, b.fill) = (true, Color32::TRANSPARENT);
                    let r = Rect::from_min_max(at.min, egui::pos2(cut, at.bottom()));
                    if b.show(ui, r, ("play", &m.play)).clicked() {
                        acts.push(Act::Send(m.play.clone()));
                    }
                    let mut small = |ui: &mut Ui, n: f32, s: Sign, tip: &str, act: Act| {
                        let x = cut + 2.0 + n * 24.0;
                        let r = Rect::from_min_max(
                            egui::pos2(x, at.top()),
                            egui::pos2(x + 23.0, at.bottom()),
                        );
                        let mut b = Btn::new("");
                        (b.fill, b.ink, b.tip) = (Color32::TRANSPARENT, plum::SOFT, tip);
                        b.sign = Some(s);
                        if b.show(ui, r, (tip, &m.play)).clicked() {
                            acts.push(act);
                        }
                    };
                    let ask = AskFor::new(&m.rename_ask, &m.rename);
                    let done = just_copied(ui, st, &m.share);
                    let s = if done { Sign::Tick } else { Sign::Copy };
                    let tip = if done {
                        "Copied"
                    } else {
                        "Copy a message with the loop, to send"
                    };
                    small(ui, 0.0, s, tip, Act::Copy(m.share.clone()));
                    small(ui, 1.0, Sign::Pencil, &m.rename_ask.title, Act::Ask(ask));
                    small(
                        ui,
                        2.0,
                        Sign::Bin,
                        "Delete the loop",
                        Act::Send(m.delete.clone()),
                    );
                }
            }
            if !any {
                let s = if groups.is_empty() { empty } else { no_match };
                ui.label(egui::RichText::new(s).size(12.0).color(plum::SOFT));
            }
        });
}

/// Asks for a name. Whether it's done with, and the lines to send if one was given.
pub fn ask(ctx: &egui::Context, a: &mut AskFor) -> Option<Option<Vec<String>>> {
    let r = egui::Modal::new(egui::Id::unique("ask")).show(ctx, |ui| {
        ui.set_width(290.0);
        ui.spacing_mut().item_spacing.y = 8.0;
        ui.label(egui::RichText::new(&a.title).font(bold(14.0)));
        if !a.text.is_empty() {
            ui.label(egui::RichText::new(&a.text).size(12.0).color(plum::SOFT));
        }
        let field = ui.add(egui::TextEdit::singleline(&mut a.value).desired_width(f32::INFINITY));
        let enter = field.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
        if !enter && ui.memory(|m| m.focused().is_none()) {
            field.request_focus();
        }
        let at = ui::row(ui, 26.0);
        let at = ui::share(at, &[1.0, 1.0], 6.0);
        let no = Btn::new("Cancel").show(ui, at[0], "cancel").clicked();
        let ok = if a.ok.is_empty() { "OK" } else { &a.ok };
        let mut b = Btn::new(ok).lit(Some(true), false);
        b.on = None;
        let yes = b.show(ui, at[1], "ok").clicked();
        (yes || enter, no)
    });
    let (yes, no) = r.inner;
    // (a pasted message can have line breaks, and a line is what's sent)
    let name = a.value.split_whitespace().collect::<Vec<_>>().join(" ");
    if yes && !name.is_empty() {
        let lines = a.lines.iter().map(|l| l.replace("{name}", &name)).collect();
        return Some(Some(lines));
    }
    (no || r.should_close()).then_some(None)
}
