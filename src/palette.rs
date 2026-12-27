//! stemflow's colours, declared once: the brand's (muted plum, sage for what's on, amber
//! for Live, the logo's water and leaf) and one for each instrument. Every app's list is
//! generated from here by `cargo test`: `Palette.swift` on the Mac, `palette.js` on GNOME,
//! `Palette.kt` and `values/palette.xml` on Android, `tray/src/palette.rs` on Windows. Stylesheets and icons, which can't
//! read a list, are checked: a colour that isn't here fails the test. So the layouts can
//! differ and the look can't.

/// (name, colour, what for), in the order the apps list them.
#[cfg(test)]
pub const BRAND: [(&str, &str, &str); 20] = [
    ("ground", "#231B26", "windows, menus, cards"),
    ("dark", "#19131C", "behind the cards; text on a lit button"),
    ("side", "#1E1721", "side columns and bars"),
    ("dim", "#2C2330", "quiet or disabled buttons"),
    ("track", "#352A39", "what a slider runs in"),
    ("button", "#3B2F40", "buttons and hairlines"),
    ("pressed", "#4B3D51", "a button under the pointer; outlines"),
    ("faint", "#7A6E7E", "disabled text"),
    ("soft", "#BBAEBF", "secondary text"),
    ("ink", "#F4EEF2", "text"),
    ("green", "#B4C98A", "on, picked, inside the loop"),
    ("live", "#E3A46F", "Live, the playhead, notices"),
    ("live_hover", "#EDB88A", "Live under the pointer"),
    ("water", "#5AA9E0", "the logo's clef and drops"),
    ("leaf", "#6DBB5F", "the logo's leaf"),
    (
        "water_deep",
        "#2A78B0",
        "the logo's clef and drops on a light ground",
    ),
    ("leaf_deep", "#3F8A3A", "the logo's leaf on a light ground"),
    ("warn", "#F6D32D", "the clef when the model falls behind"),
    ("band_fill", "#6A6070", "the band's slider"),
    ("band", "#A79BAC", "the band's edge and name"),
];

/// An instrument's colour: the slider's fill, and the brighter one for its edge, its
/// lit buttons and its name while it's in the band.
pub fn stem(s: &str) -> (&'static str, &'static str) {
    match s {
        "bass" => ("#4A6F8C", "#7FA9C9"),
        "vocals" => ("#9A5647", "#D08B78"),
        "guitar" | "lead_guitar" => ("#7F6732", "#CBAA5E"),
        "rhythm_guitar" => ("#5A7350", "#93B183"),
        "piano" | "lead_piano" => ("#6E5A8C", "#A893C9"),
        "comp_piano" => ("#85506F", "#CB8FB2"),
        "drums" => ("#756B58", "#CEC2A6"),
        "other" => ("#3F7672", "#78B3AD"),
        _ => ("#6A6070", "#A79BAC"), // the band
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::path::Path;

    /// Every stem with a colour of its own (the piano's two are coming: PR 22).
    fn stems() -> Vec<&'static str> {
        let mut v = crate::models::STEMS.to_vec();
        for s in ["lead_piano", "comp_piano"] {
            if !v.contains(&s) {
                v.push(s);
            }
        }
        v
    }

    fn camel(n: &str) -> String {
        let mut w = n.split('_');
        let first = w.next().unwrap().to_string();
        w.fold(first, |o, w| o + &crate::models::cap(w))
    }

    const HEAD: &str = "Generated from src/palette.rs by `cargo test`: don't edit.";

    fn swift() -> String {
        let mut o = format!(
            "// {HEAD}\n// The brand's colours; the instruments' come with the mixer's panel.\n\n\
             enum Plum {{\n"
        );
        for (n, c, what) in BRAND {
            o += &format!(
                "    /// {what}\n    static let {} = hex(\"{c}\")\n",
                camel(n)
            );
        }
        o + "}\n"
    }

    fn js() -> String {
        let mut o = format!(
            "/* {HEAD}\n * The brand's colours; the instruments' come with the mixer's panel. */\n\
             var PLUM = {{\n"
        );
        for (n, c, what) in BRAND {
            o += &format!("    {}: '{c}', // {what}\n", camel(n));
        }
        o + "};\n"
    }

    fn kotlin() -> String {
        let int = |c: &str| format!("0xFF{}.toInt()", &c[1..]);
        let mut o = format!("// {HEAD}\n\npackage org.stemflow.app\n\nobject Palette {{\n");
        for (n, c, what) in BRAND {
            o += &format!(
                "    /** {what} */\n    const val {} = {}\n",
                n.to_uppercase(),
                int(c)
            );
        }
        o += "\n    /** An instrument's colour, by the core's name for it: a slider's. */\n    \
              fun fill(stem: String): Int = when (stem) {\n";
        for s in stems() {
            o += &format!("        \"{s}\" -> {}\n", int(stem(s).0));
        }
        o += "        else -> BAND_FILL\n    }\n\n    \
              /** The brighter one: its edge, its lit button. */\n    \
              fun bright(stem: String): Int = when (stem) {\n";
        for s in stems() {
            o += &format!("        \"{s}\" -> {}\n", int(stem(s).1));
        }
        o + "        else -> BAND\n    }\n}\n"
    }

    fn xml() -> String {
        let mut o =
            format!("<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<!-- {HEAD} -->\n<resources>\n");
        for (n, c, _) in BRAND {
            o += &format!("    <color name=\"{n}\">{c}</color>\n");
        }
        o + "</resources>\n"
    }

    fn rust() -> String {
        let mut o = format!("//! {HEAD}\n\nuse eframe::egui::Color32;\n\n");
        for (n, c, what) in BRAND {
            o += &format!(
                "/// {what}\npub const {}: Color32 = Color32::from_rgb(0x{}, 0x{}, 0x{});\n",
                n.to_uppercase(),
                &c[1..3],
                &c[3..5],
                &c[5..7]
            );
        }
        o
    }

    #[test]
    fn platforms_have_the_palette() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let app = "android/app/src/main";
        let mut stale = Vec::new();
        for (path, want) in [
            ("macos/StemflowBar/Palette.swift".into(), swift()),
            ("gnome/stemflow@veesh/palette.js".into(), js()),
            (
                format!("{app}/kotlin/org/stemflow/app/Palette.kt"),
                kotlin(),
            ),
            (format!("{app}/res/values/palette.xml"), xml()),
            ("tray/src/palette.rs".into(), rust()),
        ] {
            let f = root.join(&path);
            if std::fs::read_to_string(&f).ok().as_deref() != Some(want.as_str()) {
                std::fs::write(&f, &want).unwrap();
                stale.push(path);
            }
        }
        assert!(stale.is_empty(), "regenerated {stale:?}: commit them");
    }

    /// The colours written out in `text`: "#RRGGBB" (or Android's "#AARRGGBB").
    fn colours_in(text: &str) -> Vec<String> {
        text.split('#')
            .skip(1)
            .filter_map(|t| {
                let n = t.chars().take_while(|c| c.is_ascii_hexdigit()).count();
                match n {
                    6 => Some(format!("#{}", t[..6].to_uppercase())),
                    8 => Some(format!("#{}", t[2..8].to_uppercase())),
                    _ => None,
                }
            })
            .collect()
    }

    /// No app has a colour of its own: code names the palette's, and what a stylesheet or
    /// an icon spells out is one of them (or plain white or black, for icons that get tinted).
    #[test]
    fn no_colours_of_their_own() {
        let known: HashSet<String> = BRAND
            .iter()
            .map(|(_, c, _)| c.to_string())
            .chain(["#FFFFFF", "#000000"].map(String::from))
            .collect();
        fn files(d: &Path, out: &mut Vec<std::path::PathBuf>) {
            for e in std::fs::read_dir(d).unwrap().flatten() {
                let p = e.path();
                if p.is_dir() {
                    files(&p, out);
                } else {
                    out.push(p);
                }
            }
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut all = Vec::new();
        for d in [
            "macos/StemflowBar",
            "gnome/stemflow@veesh",
            "android/app/src/main/kotlin",
            "android/app/src/main/res",
            "tray/src",
        ] {
            files(&root.join(d), &mut all);
        }
        for f in all {
            let name = f.file_name().unwrap().to_string_lossy().to_string();
            let ext = f.extension().map(|e| e.to_string_lossy().to_string());
            let ext = ext.as_deref().unwrap_or("");
            // the clef is an Inkscape drawing in its own greys, always tinted
            if name.to_lowercase().starts_with("palette.") || name.contains("symbolic") {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&f) else {
                continue;
            };
            let spelled = colours_in(&text);
            match ext {
                "css" | "svg" | "xml" => {
                    for c in spelled {
                        assert!(known.contains(&c), "{name}: {c} isn't in src/palette.rs");
                    }
                }
                "swift" | "js" | "kt" | "rs" => {
                    assert!(
                        spelled.is_empty(),
                        "{name}: {spelled:?}: use the palette's names"
                    );
                    for own in ["Color.rgb(", "Color.argb(", "NSColor(red:", "from_rgb("] {
                        assert!(!text.contains(own), "{name}: `{own}`: use the palette");
                    }
                }
                _ => {}
            }
        }
    }

    /// Told apart at a glance: every pair of instruments that can play side by side.
    #[test]
    fn instruments_differ() {
        let rgb = |c: &str| [1, 3, 5].map(|i| i32::from_str_radix(&c[i..i + 2], 16).unwrap());
        let band = |n| BRAND.iter().find(|b| b.0 == n).unwrap().1;
        assert_eq!(stem(""), (band("band_fill"), band("band")));
        let all = stems();
        for (i, a) in all.iter().enumerate() {
            assert_ne!(stem(a), stem(""), "{a} has no colour");
            for b in &all[i + 1..] {
                // a whole instrument and its lead are never both split out
                if b.strip_prefix("lead_") == Some(a) {
                    continue;
                }
                let (x, y) = (rgb(stem(a).1), rgb(stem(b).1));
                let d: i32 = (0..3).map(|k| (x[k] - y[k]).pow(2)).sum();
                assert!(d > 28 * 28, "{a} and {b} look alike ({d})");
            }
        }
    }
}
