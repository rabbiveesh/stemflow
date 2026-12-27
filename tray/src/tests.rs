//! The panel and the loop window drawn from tools/ui-demo.json (kept current by the main
//! crate's tests), and pressed.

use crate::panel::tests::demo;
use crate::panel::{LoopPanel, LoopPic, MixPanel};
use crate::ui::Act;
use crate::{icon, looper, mix, ui};
use eframe::egui;
use egui_kittest::kittest::Queryable;
use egui_kittest::Harness;
use std::path::PathBuf;

fn part<T: serde::de::DeserializeOwned>(scene: &str, what: &str) -> T {
    serde_json::from_value(demo()[scene][what].clone()).unwrap()
}

fn builder<S>(size: egui::Vec2) -> egui_kittest::HarnessBuilder<S> {
    Harness::builder()
        .with_size(size)
        .with_pixels_per_point(2.0)
}

/// The room the test harness leaves around what it draws.
const EDGE: f32 = 8.0;

/// The panel, at the height it asks for.
struct Panel {
    mix: Option<MixPanel>,
    say: &'static str,
    st: mix::MixUi,
    acts: Vec<Act>,
    height: f32,
    clef: Option<egui::TextureHandle>,
}

fn panel(mix: Option<MixPanel>, say: &'static str, settings: bool) -> Harness<'static, Panel> {
    let mut st = mix::MixUi::default();
    st.settings = settings;
    let p = Panel {
        mix,
        say,
        st,
        acts: vec![],
        height: 0.0,
        clef: None,
    };
    let mut h = builder(egui::vec2(mix::WIDTH + 2.0 * EDGE, 900.0)).build_ui_state(
        |ui, p: &mut Panel| {
            if p.clef.is_none() {
                ui::style(ui.ctx());
                let look = if p.mix.is_some() {
                    icon::Look::On
                } else {
                    icon::Look::Off
                };
                let img = icon::image(look, 96);
                p.clef = Some(ui.ctx().load_texture("clef", img, Default::default()));
                return; // the fonts come with the next pass
            }
            let show = match &p.mix {
                Some(m) => mix::Show::Mixer(m),
                None => mix::Show::Say(p.say),
            };
            let clef = p.clef.as_ref().unwrap();
            p.height = mix::draw(ui, show, clef, false, &mut p.st, &mut p.acts);
        },
        p,
    );
    h.run_steps(3);
    let size = egui::vec2(mix::WIDTH, h.state().height) + egui::Vec2::splat(2.0 * EDGE);
    h.set_size(size);
    h.run_steps(3);
    h
}

struct Window {
    panel: Option<LoopPanel>,
    pic: Option<LoopPic>,
    st: looper::LoopUi,
    acts: Vec<Act>,
    ready: bool,
}

fn window(scene: &str, size: egui::Vec2) -> Harness<'static, Window> {
    let pic = (scene == "looping").then(|| serde_json::from_value(demo()["view"].clone()).unwrap());
    let w = Window {
        panel: Some(part(scene, "loop")),
        pic,
        st: Default::default(),
        acts: vec![],
        ready: false,
    };
    let mut h = builder(size + egui::Vec2::splat(2.0 * EDGE)).build_ui_state(
        |ui, w: &mut Window| {
            if !std::mem::replace(&mut w.ready, true) {
                return ui::style(ui.ctx());
            }
            looper::draw(
                ui,
                w.panel.as_ref(),
                "",
                w.pic.as_ref(),
                &mut w.st,
                &mut w.acts,
            );
        },
        w,
    );
    h.run_steps(3);
    h
}

fn sent(line: &str) -> Act {
    Act::Send(vec![line.into()])
}

#[test]
fn the_panel_sends_what_it_is_told_to() {
    let mut h = panel(Some(part("live", "mix")), "", false);
    for (press, act) in [
        ("Mute bass", sent("mix mute bass on")),
        ("Hear only vocals", sent("mix solo vocals on")),
        ("Put bass back into the band", sent("mix split bass off")),
        ("Split piano out of the band", sent("mix split piano on")),
        ("Full mix", sent("mix full")),
        ("Show the loop window", Act::LoopWindow),
        ("Start or stop stemflow", Act::Toggle),
        ("Settings", Act::Settings),
    ] {
        h.get_by_label(press).click();
        h.run_steps(2);
        assert_eq!(std::mem::take(&mut h.state_mut().acts), [act], "{press}");
    }
    // a drag on a level: to the notch, it's the original's
    let bar = h.get_by_label("Bass").rect();
    let at = |x: f32| egui::pos2(bar.left() + x * bar.width(), bar.center().y);
    h.drag_at(at(0.35));
    h.run_steps(1);
    h.hover_at(at(0.705));
    h.run_steps(1);
    h.drop_at(at(0.705));
    h.run_steps(1);
    let acts = std::mem::take(&mut h.state_mut().acts);
    let slide = |v: &str| Act::Slide("bass".into(), format!("mix level bass {v}"));
    assert_eq!(acts.first(), Some(&slide("0.500")));
    assert_eq!(acts.last(), Some(&slide("1.000")));
}

#[test]
fn the_settings_send_too() {
    let mut h = panel(Some(part("live", "mix")), "", true);
    h.get_by_label("Demucs ft").click();
    h.run_steps(2);
    h.get_by_label("Click on every beat").click();
    h.run_steps(2);
    let want = [sent("mix model htdemucs_ft_bass"), sent("mix click on")];
    assert_eq!(std::mem::take(&mut h.state_mut().acts), want);
    h.get_by_label("Quit stemflow").click();
    h.run_steps(2);
    assert_eq!(h.state().acts, [Act::Quit]);
}

#[test]
fn an_end_of_the_loop_can_be_dragged() {
    let mut h = window("looping", looper::SIZE);
    let r = h.get_by_label("The loop: drag an end to move it").rect();
    let (start, beats) = {
        let p = h.state().pic.as_ref().unwrap();
        let x = |f: f64| r.left() + (f / p.to) as f32 * r.width();
        let next = p.beats.iter().find(|b| b.2 == p.a + 4).unwrap();
        (
            egui::pos2(x(p.start), r.center().y),
            (x(next.0), p.a + 4, p.b),
        )
    };
    h.hover_at(start);
    h.drag_at(start);
    h.run_steps(2);
    let to = egui::pos2(beats.0, start.y);
    h.hover_at(to);
    h.run_steps(2);
    h.drop_at(to);
    h.run_steps(2);
    assert_eq!(
        h.state().acts,
        [sent(&format!("loop edges {} {}", beats.1, beats.2))]
    );
}

#[test]
fn the_loop_window_sends_what_it_is_told_to() {
    let mut h = window("looping", looper::SIZE);
    for (press, line) in [
        ("8 bars", "loop 8"),
        ("Live", "loop live"),
        ("4-bar phrase", "loop unit phrase"),
        ("START later: ◀ longer · shorter ▶", "loop move 4 0"),
    ] {
        h.get_by_label(press).click();
        h.run_steps(2);
        assert_eq!(
            std::mem::take(&mut h.state_mut().acts),
            [sent(line)],
            "{press}"
        );
    }
    h.get_by_label("Copy a message with the loops, to send")
        .click();
    h.run_steps(2);
    let copy = Act::Copy("loop share all".into());
    assert_eq!(std::mem::take(&mut h.state_mut().acts), [copy]);
    h.get_by_label("Save…").click();
    h.run_steps(2);
    match &h.state().acts[..] {
        [Act::Ask(a)] => assert_eq!(
            (&a.value[..], &a.lines[0][..]),
            ("Corcovado 0:40", "loop save {name}")
        ),
        a => panic!("{a:?}"),
    }
}

/// `cargo test -p stemflow-tray -- --ignored`: what they look like, in target/tray.
/// (Needs a GPU, or software Vulkan or DirectX.)
#[test]
#[ignore]
fn pictures() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../target/tray");
    std::fs::create_dir_all(&dir).unwrap();
    let save =
        |img: image::RgbaImage, name: &str| img.save(dir.join(format!("{name}.png"))).unwrap();
    for scene in ["live", "looping"] {
        save(
            panel(Some(part(scene, "mix")), "", false).render().unwrap(),
            &format!("mix-{scene}"),
        );
        save(
            window(scene, looper::SIZE).render().unwrap(),
            &format!("loop-{scene}"),
        );
    }
    save(
        window("looping", looper::MIN).render().unwrap(),
        "loop-smallest",
    );
    let mut h = window("looping", looper::SIZE);
    h.get_by_label("When the bar lines are off").click();
    h.run_steps(4);
    save(h.render().unwrap(), "loop-bars");
    save(
        panel(Some(part("live", "mix")), "", true).render().unwrap(),
        "settings",
    );
    save(
        panel(None, "Off: press the clef to start", false)
            .render()
            .unwrap(),
        "off",
    );
}
