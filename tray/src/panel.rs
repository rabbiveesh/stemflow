//! The panels as stemflow declares them (`mix panel`, src/mixer.rs; `loop panel`,
//! src/loopdeck/panel.rs), read. A test reads and writes back tools/ui-demo.json, so a
//! field added there fails here until it's added; one that's never drawn is a dead code
//! warning, and `match` over `Item` must name every kind.

use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
#[cfg_attr(test, derive(serde::Serialize))]
pub struct MixPanel {
    pub title: String,
    pub subtitle: String,
    pub notice: bool,
    pub behind: bool,
    pub max: f64,
    pub knee: f64,
    pub strips: Vec<Strip>,
    pub rest_title: String,
    pub rest: Vec<Rest>,
    pub full: Action,
    pub transport_title: String,
    pub transport: Vec<Item>,
    pub loop_window: bool,
    pub setup: Vec<Row>,
}

#[derive(Deserialize, Clone, Debug)]
#[cfg_attr(test, derive(serde::Serialize))]
pub struct Strip {
    pub id: String,
    pub label: String,
    pub loading: bool,
    pub level: f64,
    pub text: String,
    pub heard: bool,
    pub send: String,
    pub mute: Toggle,
    pub solo: Toggle,
    pub fold: Option<Toggle>,
    pub fill: String,
    pub bright: String,
}

#[derive(Deserialize, Clone, Debug)]
#[cfg_attr(test, derive(serde::Serialize))]
pub struct Toggle {
    pub on: bool,
    pub tip: String,
    pub send: Vec<String>,
}

#[derive(Deserialize, Clone, Debug)]
#[cfg_attr(test, derive(serde::Serialize))]
pub struct Rest {
    pub id: String,
    pub label: String,
    pub tip: String,
    pub send: Vec<String>,
    pub bright: String,
}

#[derive(Deserialize, Clone, Debug)]
#[cfg_attr(test, derive(serde::Serialize))]
pub struct Action {
    pub label: String,
    pub enabled: bool,
    pub send: Vec<String>,
}

#[derive(Deserialize, Clone, Debug)]
#[cfg_attr(test, derive(serde::Serialize))]
pub struct LoopPanel {
    pub rows: Vec<Row>,
}

#[derive(Deserialize, Clone, Debug)]
#[cfg_attr(test, derive(serde::Serialize))]
pub struct Row {
    pub id: String,
    pub hidden: bool,
    pub items: Vec<Item>,
}

#[derive(Deserialize, Clone, Debug)]
#[cfg_attr(test, derive(serde::Serialize))]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Item {
    Text {
        text: String,
        style: Style,
    },
    Button {
        label: String,
        send: Vec<String>,
        enabled: bool,
        on: Option<bool>,
        ask: Option<Ask>,
        accent: bool,
    },
    Switch {
        label: String,
        on: bool,
        send: Vec<String>,
        tip: String,
    },
    Choice {
        title: String,
        options: Vec<Opt>,
        selected: Option<usize>,
    },
    Nudge {
        label: String,
        note: String,
        back: Vec<String>,
        forward: Vec<String>,
    },
    Slider {
        label: String,
        min: f64,
        max: f64,
        step: f64,
        snap: Option<f64>,
        value: f64,
        text: String,
        send: String,
    },
    LoopView {
        edges: String,
        bar1: String,
    },
    /// Asks for a message with `send` and puts it on the clipboard.
    Share {
        label: String,
        send: String,
        enabled: bool,
    },
    /// Its rows, a `1` for each dark square.
    Qr {
        rows: Vec<String>,
    },
    /// With a camera: only the phone shows one.
    Scan {
        label: String,
        send: Vec<String>,
    },
    Bookmarks {
        title: String,
        search_hint: String,
        empty: String,
        no_match: String,
        groups: Vec<Group>,
    },
}

#[derive(Deserialize, Clone, Copy, Debug, PartialEq)]
#[cfg_attr(test, derive(serde::Serialize))]
#[serde(rename_all = "snake_case")]
pub enum Style {
    Title,
    Normal,
    Small,
}

#[derive(Deserialize, Clone, Debug)]
#[cfg_attr(test, derive(serde::Serialize))]
pub struct Opt {
    pub label: String,
    pub send: Vec<String>,
}

/// A name to ask for before sending: it goes in for `{name}`.
#[derive(Deserialize, Clone, Debug)]
#[cfg_attr(test, derive(serde::Serialize))]
pub struct Ask {
    pub title: String,
    pub text: String,
    pub value: String,
    pub ok: String,
}

#[derive(Deserialize, Clone, Debug)]
#[cfg_attr(test, derive(serde::Serialize))]
pub struct Group {
    pub title: String,
    pub marks: Vec<Mark>,
}

#[derive(Deserialize, Clone, Debug)]
#[cfg_attr(test, derive(serde::Serialize))]
pub struct Mark {
    pub label: String,
    pub search: String,
    pub play: Vec<String>,
    pub rename: Vec<String>,
    pub rename_ask: Ask,
    pub delete: Vec<String>,
    pub share: String,
}

/// The loop as `loop view <bins>` gives it: frames from the view's left edge, and each
/// beat as (frame, 1 on a bar line, index).
#[derive(Deserialize, Clone, Debug, Default)]
pub struct LoopPic {
    pub playing: bool,
    pub a: i64,
    pub b: i64,
    pub to: f64,
    pub start: f64,
    pub end: f64,
    pub playhead: f64,
    pub beats: Vec<(f64, f64, i64)>,
    pub peaks: Vec<f64>,
}

#[cfg(test)]
pub mod tests {
    use super::*;
    use serde_json::Value;

    pub fn demo() -> Value {
        serde_json::from_str(include_str!("../../tools/ui-demo.json")).unwrap()
    }

    fn numbers_as_floats(v: &mut Value) {
        match v {
            Value::Number(n) => *v = serde_json::json!(n.as_f64()),
            Value::Array(a) => a.iter_mut().for_each(numbers_as_floats),
            Value::Object(o) => o.values_mut().for_each(numbers_as_floats),
            _ => {}
        }
    }

    #[test]
    fn reads_every_field() {
        let same = |was: &Value, now: Value| {
            let (mut was, mut now) = (was.clone(), now);
            numbers_as_floats(&mut was);
            numbers_as_floats(&mut now);
            assert_eq!(was, now);
        };
        let j = demo();
        for scene in ["live", "looping"] {
            let (m, l) = (&j[scene]["mix"], &j[scene]["loop"]);
            let mix: MixPanel = serde_json::from_value(m.clone()).unwrap();
            same(m, serde_json::to_value(mix).unwrap());
            let panel: LoopPanel = serde_json::from_value(l.clone()).unwrap();
            same(l, serde_json::to_value(panel).unwrap());
        }
        serde_json::from_value::<LoopPic>(j["view"].clone()).unwrap();
    }
}
