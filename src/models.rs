//! The models stemflow can switch between live, found by scanning the models folder.
//!
//! A model is an exported `.onnx` file, either at the top of the folder or one level
//! down (`models/<experiment>/<file>.onnx`, e.g. a symlink to a fine-tune's export
//! folder). The file name says what it is: the prefix picks the architecture
//! (`bsrofo_`, `htdemucs`, `scnet_`) and the suffix names the stem it isolates
//! (`_vocals`, `_other`, ...; anything else is a bass model). The id is the path relative to the folder without `.onnx`, e.g.
//! `bsrofo_sw_bass` or `ft2/htdemucs_ft_bass`. Dropping a new file in shows up in the
//! menu the next time it opens; nothing needs restarting.

use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Bsrofo,
    Demucs,
    Scnet,
}

#[derive(Clone, Debug)]
pub struct Model {
    pub id: String,
    pub label: String,
    pub arch: Arch,
    /// The stem it isolates: one of `STEMS`.
    pub target: &'static str,
    /// The other stems the same run separates, in its order (`bsrofo_sw_bass+vocals`:
    /// vocals; at most `control::MAX_EXTRAS`).
    pub extras: Vec<&'static str>,
    pub path: PathBuf,
}

/// The stems a model can target, in menu order. "other" is what's left once the
/// rest are taken out: in a jazz combo, the horns. "lead_guitar" and "rhythm_guitar" split
/// the guitar, "lead_piano" and "comp_piano" (the chords) the piano (fine-tunes of SW:
/// tools/export_bsrofo.py --finetune).
pub const STEMS: [&str; 10] = [
    "bass",
    "vocals",
    "other",
    "piano",
    "lead_piano",
    "comp_piano",
    "guitar",
    "lead_guitar",
    "rhythm_guitar",
    "drums",
];

/// `STEMS`, longest first: a file's suffix is matched against these, so `_lead_guitar` is
/// not taken for `_guitar`.
fn by_length() -> Vec<&'static str> {
    let mut v = STEMS.to_vec();
    v.sort_by_key(|s| std::cmp::Reverse(s.len()));
    v
}

/// A stem as the menu shows it ("lead guitar", "piano chords").
pub fn stem_label(stem: &str) -> String {
    match stem {
        "lead_piano" => "piano lead".into(),
        "comp_piano" => "piano chords".into(),
        s => s.replace('_', " "),
    }
}

/// An instrument as the mixer names it.
pub fn instrument_label(stem: &str) -> String {
    match stem {
        "other" => "Horns & other".into(),
        s => cap(&stem_label(s)),
    }
}

impl Model {
    /// Every stem it plays, the target first.
    pub fn stems(&self) -> Vec<&'static str> {
        std::iter::once(self.target)
            .chain(self.extras.iter().copied())
            .collect()
    }

    /// What the Stem picker files it under: its stems joined by '+' ("bass+vocals").
    pub fn stem_key(&self) -> String {
        self.stems().join("+")
    }
}

/// Whether `stems` leave no instrument out (a guitar or piano whole, or both its parts).
fn every_instrument(stems: &[&str]) -> bool {
    let has = |s: &str| stems.contains(&s);
    ["bass", "vocals", "drums", "other"].into_iter().all(has)
        && (has("guitar") || has("lead_guitar") && has("rhythm_guitar"))
        && (has("piano") || has("lead_piano") && has("comp_piano"))
}

/// A Stem picker entry's label: "Bass", "Vocals (karaoke)", "Bass + vocals", ...
/// Every UI shows these (from D-Bus `ModelInfo` or the socket's `models`), so the names
/// live here only.
pub fn stem_key_label(key: &str) -> String {
    let parts: Vec<&str> = key.split('+').collect();
    if let [one] = parts.as_slice() {
        return match *one {
            "vocals" => "Vocals (karaoke)".into(),
            "other" => "Other (horns, strings…)".into(),
            s => cap(&stem_label(s)),
        };
    }
    if every_instrument(&parts) {
        return "Every instrument".into();
    }
    cap(&parts
        .iter()
        .map(|s| stem_label(s))
        .collect::<Vec<_>>()
        .join(" + "))
}

pub fn cap(s: &str) -> String {
    let mut c = s.chars();
    c.next()
        .map_or(String::new(), |f| f.to_uppercase().chain(c).collect())
}

/// `name` without its `+<stem>` suffixes, and those stems in order
/// (`bsrofo_sw_bass+vocals+lead_guitar` -> `bsrofo_sw_bass`, [vocals, lead_guitar]).
fn split_extras(name: &str) -> (&str, Vec<&'static str>) {
    let mut rest = name;
    let mut extras = Vec::new();
    while let Some((head, t)) = by_length()
        .into_iter()
        .find_map(|t| Some((rest.strip_suffix(t)?.strip_suffix('+')?, t)))
    {
        extras.insert(0, t);
        rest = head;
    }
    if extras.len() > crate::stream::MAX_EXTRAS {
        return (name, Vec::new());
    }
    (rest, extras)
}

fn classify(stem: &str) -> Option<(Arch, &'static str, &'static str)> {
    let (arch, name) = if stem.starts_with("bsrofo_sw") {
        (Arch::Bsrofo, "BS-RoFormer SW")
    } else if stem.starts_with("bsrofo") {
        (Arch::Bsrofo, "BS-RoFormer")
    } else if stem.starts_with("htdemucs") {
        (Arch::Demucs, "Demucs ft")
    } else if stem.starts_with("scnet") {
        (Arch::Scnet, "SCNet XL")
    } else {
        return None;
    };
    let target = by_length()
        .into_iter()
        .find(|t| stem.strip_suffix(t).is_some_and(|s| s.ends_with('_')))
        .unwrap_or("bass");
    Some((arch, target, name))
}

fn model(dir: &Path, rel: &Path) -> Option<Model> {
    if rel.extension()? != "onnx" {
        return None;
    }
    let (stem, extras) = split_extras(rel.file_stem()?.to_str()?);
    let (arch, target, name) = classify(stem)?;
    let id = rel.with_extension("").to_str()?.to_string();
    let label = match rel
        .parent()
        .and_then(|p| p.to_str())
        .filter(|p| !p.is_empty())
    {
        Some(exp) => format!("{exp}: {name}"),
        None => name.to_string(),
    };
    let label = match (target, extras.is_empty()) {
        ("bass", true) => label,
        (t, _) => {
            let all: Vec<&str> = std::iter::once(t).chain(extras.iter().copied()).collect();
            let names: Vec<String> = all.iter().map(|s| stem_label(s)).collect();
            if every_instrument(&all) {
                format!("{label} (every instrument)")
            } else {
                format!("{label} ({})", names.join(" + "))
            }
        }
    };
    Some(Model {
        id,
        label,
        arch,
        target,
        extras,
        path: dir.join(rel),
    })
}

/// Every model in `dir`, by stem (bass models first), then built-ins before experiments.
pub fn scan(dir: &Path) -> Vec<Model> {
    let mut out = Vec::new();
    let entries = |p: &Path| -> Vec<std::fs::DirEntry> {
        std::fs::read_dir(p)
            .map(|r| r.flatten().collect())
            .unwrap_or_default()
    };
    for e in entries(dir) {
        let name = PathBuf::from(e.file_name());
        let path = e.path();
        if path.is_dir() {
            let sub = name.to_string_lossy();
            // reference vectors and third-party checkouts, not experiments
            if sub.starts_with("ref") || sub == "ext" {
                continue;
            }
            for f in entries(&path) {
                out.extend(model(dir, &name.join(f.file_name())));
            }
        } else {
            out.extend(model(dir, &name));
        }
    }
    let rank = |t: &str| STEMS.iter().position(|s| *s == t);
    out.sort_by_key(|m| (rank(m.target), m.id.contains('/'), m.id.clone()));
    out
}

/// What a file named `name` (no extension) would be, wherever it is: the Android app
/// asks this for its `.tflite` models.
#[allow(dead_code)] // the Android core
pub fn find_name(name: &str) -> Option<Model> {
    let of = |n: &str| model(Path::new(""), &PathBuf::from(format!("{n}.onnx")));
    // its Demucs exports are `<name>_<stem>` (`ft2_bass`; android/tools/export_litert.py)
    of(name).or_else(|| {
        let (exp, stem) = by_length()
            .into_iter()
            .find_map(|t| Some((name.strip_suffix(t)?.strip_suffix('_')?, t)))?;
        let m = of(&format!("htdemucs_ft_{stem}"))?;
        Some(Model {
            id: name.into(),
            label: format!("{exp}: {}", m.label),
            ..m
        })
    })
}

pub fn find(dir: &Path, id: &str) -> Option<Model> {
    scan(dir).into_iter().find(|m| m.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names() {
        let d = Path::new("/m");
        let m = model(d, Path::new("ft2/htdemucs_ft_bass.onnx")).unwrap();
        assert_eq!(
            (m.id.as_str(), m.label.as_str(), m.arch, m.target),
            (
                "ft2/htdemucs_ft_bass",
                "ft2: Demucs ft",
                Arch::Demucs,
                "bass"
            )
        );
        let m = model(d, Path::new("bsrofo_sw_vocals.onnx")).unwrap();
        assert_eq!(
            (m.label.as_str(), m.target),
            ("BS-RoFormer SW (vocals)", "vocals")
        );
        let m = model(d, Path::new("bsrofo_sw_other.onnx")).unwrap();
        assert_eq!(
            (m.label.as_str(), m.target),
            ("BS-RoFormer SW (other)", "other")
        );
        // not a stem suffix: "another" ends in "other" but not "_other"
        assert_eq!(
            model(d, Path::new("scnet_another.onnx")).unwrap().target,
            "bass"
        );
        let m = model(d, Path::new("bsrofo_sw_bass+vocals.onnx")).unwrap();
        assert_eq!(
            (
                m.id.as_str(),
                m.label.as_str(),
                m.target,
                m.extras.as_slice()
            ),
            (
                "bsrofo_sw_bass+vocals",
                "BS-RoFormer SW (bass + vocals)",
                "bass",
                &["vocals"][..]
            )
        );
        // the guitar split: the longer suffix wins, and a pair of them is a two-stem model
        let m = model(d, Path::new("bsrofo_sw_lead_guitar.onnx")).unwrap();
        assert_eq!(
            (m.label.as_str(), m.target, m.extras.len()),
            ("BS-RoFormer SW (lead guitar)", "lead_guitar", 0)
        );
        let m = model(d, Path::new("bsrofo_sw_lead_guitar+rhythm_guitar.onnx")).unwrap();
        assert_eq!(
            (m.label.as_str(), m.target, m.extras.as_slice()),
            (
                "BS-RoFormer SW (lead guitar + rhythm guitar)",
                "lead_guitar",
                &["rhythm_guitar"][..]
            )
        );
        let m = model(
            d,
            Path::new("bsrofo_sw_bass+vocals+lead_guitar+rhythm_guitar.onnx"),
        )
        .unwrap();
        assert_eq!(
            (m.label.as_str(), m.target, m.extras.as_slice()),
            (
                "BS-RoFormer SW (bass + vocals + lead guitar + rhythm guitar)",
                "bass",
                &["vocals", "lead_guitar", "rhythm_guitar"][..]
            )
        );
        assert_eq!(
            model(d, Path::new("bsrofo_sw_guitar.onnx")).unwrap().target,
            "guitar"
        );
        // the piano split: `_comp_piano` is not `_piano`
        let p = model(d, Path::new("bsrofo_sw_lead_piano+comp_piano.onnx")).unwrap();
        assert_eq!(
            (p.label.as_str(), p.target, p.extras.as_slice()),
            (
                "BS-RoFormer SW (piano lead + piano chords)",
                "lead_piano",
                &["comp_piano"][..]
            )
        );
        assert_eq!(
            model(d, Path::new("bsrofo_sw_comp_piano.onnx"))
                .unwrap()
                .target,
            "comp_piano"
        );
        assert_eq!(stem_key_label("comp_piano"), "Piano chords");
        assert_eq!(m.stem_key(), "bass+vocals+lead_guitar+rhythm_guitar");
        assert_eq!(
            stem_key_label(&m.stem_key()),
            "Bass + vocals + lead guitar + rhythm guitar"
        );
        assert_eq!(stem_key_label("vocals"), "Vocals (karaoke)");
        assert_eq!(stem_key_label("lead_guitar"), "Lead guitar");
        assert_eq!(stem_key_label("bass+vocals"), "Bass + vocals");
        // all of them in one
        let e = "bsrofo_sw_bass+vocals+drums+lead_guitar+rhythm_guitar+lead_piano+comp_piano+other";
        let e = model(d, Path::new(&format!("{e}.onnx"))).unwrap();
        assert_eq!(
            (e.label.as_str(), e.extras.len()),
            (
                "BS-RoFormer SW (every instrument)",
                crate::stream::MAX_EXTRAS
            )
        );
        assert_eq!(stem_key_label(&e.stem_key()), "Every instrument");
        // the phone's names for Demucs exports
        let m = find_name("ft2_vocals").unwrap();
        assert_eq!(
            (m.id.as_str(), m.label.as_str(), m.arch, m.target),
            (
                "ft2_vocals",
                "ft2: Demucs ft (vocals)",
                Arch::Demucs,
                "vocals"
            )
        );
        assert!(find_name("beat_this_small0").is_none());
        assert!(model(d, Path::new("scnet_xl_ihf.ckpt")).is_none());
        assert!(model(d, Path::new("other.onnx")).is_none());
    }
}
