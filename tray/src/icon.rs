//! The icon: GNOME's clef, recoloured, with the leaf and drops on top.

use crate::palette as plum;
use eframe::egui::{Color32, ColorImage};
use resvg::{tiny_skia, usvg};

const CLEF: &str = include_str!("../../gnome/stemflow@veesh/icons/stemflow-clef-symbolic.svg");
const ACCENTS: &str = include_str!("../../gnome/stemflow@veesh/icons/stemflow-accents.svg");

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Look {
    Off,
    Starting,
    On,
    /// The model can't keep up.
    Behind,
}

fn draw(svg: &str, size: u32) -> tiny_skia::Pixmap {
    let tree = usvg::Tree::from_str(svg, &usvg::Options::default(), &usvg::Resolvers::default())
        .expect("our own icon");
    let mut px = tiny_skia::Pixmap::new(size, size).expect("a size over 0");
    let k = size as f32 / tree.size().width().max(tree.size().height());
    resvg::render(
        &tree,
        tiny_skia::Transform::from_scale(k, k),
        &mut px.as_mut(),
    );
    px
}

/// RGBA, not premultiplied. `ground`: on the taskbar the off icon is the text's colour.
pub fn rgba(look: Look, size: u32, ink: Color32) -> Vec<u8> {
    let (tint, alpha) = match look {
        Look::Off => (ink, 0.75),
        Look::Starting => (plum::WATER, 0.5),
        Look::On => (plum::WATER, 1.0),
        Look::Behind => (plum::WARN, 1.0),
    };
    let (clef, top) = (draw(CLEF, size), draw(ACCENTS, size));
    let mut out = Vec::with_capacity((size * size * 4) as usize);
    for (c, t) in clef.pixels().iter().zip(top.pixels()) {
        let t = t.demultiply();
        let (ca, ta) = (f32::from(c.alpha()) / 255.0, f32::from(t.alpha()) / 255.0);
        let a = ta + ca * (1.0 - ta);
        let mix = |t: u8, c: u8| {
            let v = f32::from(t) * ta + f32::from(c) * ca * (1.0 - ta);
            if a > 0.0 {
                (v / a).round() as u8
            } else {
                0
            }
        };
        out.extend([
            mix(t.red(), tint.r()),
            mix(t.green(), tint.g()),
            mix(t.blue(), tint.b()),
        ]);
        out.push((a * alpha * 255.0).round() as u8);
    }
    out
}

pub fn image(look: Look, size: u32) -> ColorImage {
    let px = rgba(look, size, plum::SOFT);
    ColorImage::from_rgba_unmultiplied([size as usize; 2], &px)
}
