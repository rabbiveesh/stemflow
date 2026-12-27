//! Saved loops as text, to send in a message: to a friend, or to a device that isn't on
//! the same Wi-Fi (src/sync.rs does those that are).
//!
//! One line: what it is, then `stemflow1.` and the code, which is the loops' JSON as
//! bookmarks.json has it, squeezed: the beats as steps, then zlib (whose checksum tells
//! a code that was cut short) and base64. Whoever gets it pastes the whole message.

use crate::bookmarks;
use anyhow::{bail, ensure, Context, Result};
use base64::{engine::general_purpose::STANDARD_NO_PAD, Engine};
use serde_json::{json, Map, Value};

const MARK: &str = "stemflow1.";
/// What a code may unpack to.
const MOST: usize = 16 << 20;

/// The beats (ms, kept to a tenth) as the first and the steps between, in tenths.
fn pack(o: &mut Map<String, Value>) {
    // (which player had it matters only on this device)
    o.remove("pkg");
    let Some(Value::Array(b)) = o.remove("beats") else {
        return;
    };
    let mut last = 0;
    let steps: Vec<i64> = b
        .iter()
        .filter_map(Value::as_f64)
        .map(|x| {
            let t = (x * 10.0).round() as i64;
            let d = t - last;
            last = t;
            d
        })
        .collect();
    o.insert("steps".into(), json!(steps));
}

fn unpack(o: &mut Map<String, Value>) {
    let Some(Value::Array(s)) = o.remove("steps") else {
        return;
    };
    let mut t = 0i64;
    let beats: Vec<f64> = s
        .iter()
        .filter_map(Value::as_i64)
        .map(|d| {
            t = t.saturating_add(d);
            t as f64 / 10.0
        })
        .collect();
    o.insert("beats".into(), json!(beats));
}

fn encode(marks: Vec<Value>) -> Result<String> {
    let marks: Vec<Value> = marks
        .into_iter()
        .map(|mut m| {
            if let Some(o) = m.as_object_mut() {
                pack(o);
            }
            m
        })
        .collect();
    let z = miniz_oxide::deflate::compress_to_vec_zlib(&serde_json::to_vec(&marks)?, 9);
    Ok(format!("{MARK}{}", STANDARD_NO_PAD.encode(z)))
}

/// The loops in a message, whatever is around the code.
fn decode(message: &str) -> Result<Vec<Value>> {
    let code = message
        .split_once(MARK)
        .map(|(_, c)| c)
        .context("There's no stemflow code in that")?;
    let code: String = code
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '/'))
        .collect();
    let cut = "That code is incomplete: copy the whole message";
    let z = STANDARD_NO_PAD.decode(code).ok().context(cut)?;
    let b = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&z, MOST)
        .ok()
        .context(cut)?;
    let mut marks: Vec<Value> = serde_json::from_slice(&b).ok().context(cut)?;
    for m in &mut marks {
        if let Some(o) = m.as_object_mut() {
            unpack(o);
        }
    }
    Ok(marks)
}

/// The message for loop `what` (when it was saved), or for `all` of them.
pub fn message(what: &str) -> Result<String> {
    let me = bookmarks::device_id();
    let mut marks = bookmarks::export(&me);
    if what != "all" {
        let created: i64 = what.parse().context("which loop?")?;
        marks.retain(|m| m["created"] == json!(created));
    }
    ensure!(!marks.is_empty(), "No such loop");
    let s = |k: &str| marks[0][k].as_str().unwrap_or("").replace('\n', " ");
    let about = if marks.len() == 1 {
        format!("{}, a loop in {} by {}", s("name"), s("title"), s("artist"))
    } else {
        format!("{} loops", marks.len())
    };
    Ok(format!(
        "{about}. Paste this into stemflow: {}",
        encode(marks)?
    ))
}

/// Save the loops in a message. What was added, in words.
pub fn paste(text: &str) -> Result<String> {
    let mut marks = decode(text)?;
    let have = bookmarks::all();
    let gone = bookmarks::gone();
    let same = |m: &Value, k: &str, v: i64| m[k].as_i64() == Some(v);
    // one that's here already stays as it is, unless the message has a later change
    marks.retain(|m| {
        !have.iter().any(|b| {
            same(m, "created", b.created) && m["modifiedMs"].as_i64().unwrap_or(0) <= b.modified
        })
    });
    for m in &mut marks {
        // deleted once, and wanted again: newer than its deletion
        if let Some(g) = gone.iter().find(|g| same(m, "created", g.0)) {
            m["modifiedMs"] = json!(g.1 + 1);
        }
    }
    let n = bookmarks::merge(marks.clone(), &[], &bookmarks::device_id())?;
    match n {
        0 if marks.is_empty() => Ok("You already have that".into()),
        0 => bail!("There are no loops in that code"),
        1 => Ok(format!(
            "Added {}",
            marks[0]["name"].as_str().unwrap_or("it")
        )),
        n => Ok(format!("Added {n} loops")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mark(created: i64) -> Value {
        let beats: Vec<f64> = (0..49)
            .map(|k| ((43_210.3 + k as f64 * 500.37) * 10.0).round() / 10.0)
            .collect();
        json!({
            "v": 2, "name": "Horn line", "title": "Corcovado (Quiet Nights Of Quiet Stars)",
            "artist": "Stan Getz, João Gilberto", "album": "Getz/Gilberto",
            "mediaId": "spotify:track:0123456789abcdefABCDEF", "startMs": 47213, "endMs": 63226,
            "bar1Ms": 47213, "meter": 4, "bars": 8, "feel": 1.0, "created": created,
            "modifiedMs": created, "origin": "0123456789abcdef", "beats": beats,
            "a": 8, "b": 40, "one": 8, "bpm": 119.9
        })
    }

    #[test]
    fn there_and_back() {
        let m = mark(1_766_848_000_000);
        let code = encode(vec![m.clone()]).unwrap();
        assert!(code.len() < 600, "{}", code.len());
        // whatever a messenger puts around it
        for t in [
            code.clone(),
            format!("Veesh, 15:20:\nHorn line. Paste this: {code}\n\nsent from my phone"),
        ] {
            assert_eq!(decode(&t).unwrap(), vec![m.clone()]);
        }
        let e = |t: &str| decode(t).unwrap_err().to_string();
        assert!(e("hello").contains("no stemflow code"));
        assert!(e(&code[..code.len() - 9]).contains("incomplete"));
        assert!(e(MARK).contains("incomplete"));
    }

    #[test]
    fn pasting() {
        bookmarks::use_test_state_dir();
        let c = 1_550_000_000_000;
        let code = encode(vec![mark(c)]).unwrap();
        assert_eq!(paste(&code).unwrap(), "Added Horn line");
        assert_eq!(paste(&code).unwrap(), "You already have that");
        let sent = message(&c.to_string()).unwrap();
        assert!(sent.starts_with("Horn line, a loop in Corcovado"), "{sent}");
        assert!(!sent.contains('\n'));
        assert_eq!(decode(&sent).unwrap(), vec![mark(c)]);
        // deleted, then wanted after all
        bookmarks::remove(c).unwrap();
        assert!(message(&c.to_string()).is_err());
        assert_eq!(paste(&code).unwrap(), "Added Horn line");
        assert!(message("all").is_ok());
        bookmarks::remove(c).unwrap();
        assert!(paste(&encode(vec![json!({"x": 1})]).unwrap()).is_err());
    }
}
