//! Saved loops, in the Android app's format (Bookmarks.kt): the recording and the
//! loop in song time, with its bars, and the beats around it (song ms; the loop is
//! beats[a]..beats[b], a bar line on beats[one]) so recalling lays them straight back
//! without analysing. Kept in `bookmarks.json` in stemflow's state folder.
//!
//! Reading takes every field with a fallback; writing merges into the entry as read,
//! so fields this version doesn't know survive a rename; an entry that doesn't parse
//! is kept as is, and a file that doesn't parse is set aside before anything is
//! written over it.
//!
//! Loops made on another device come in through `merge` (src/sync.rs). A loop is the
//! same one everywhere by when it was saved (`created`); of two versions the later
//! change (`modifiedMs`) wins, and `gone` remembers what was deleted so that it doesn't
//! come back. Its times are those of the device that made it (`origin`): players and
//! capture run a little early or late, each device its own way, so how far off that is
//! *here* is kept beside them (`hereMs`), found from the beats the first time it's
//! recalled, and never sent anywhere.

use crate::songmap::Song;
use anyhow::{Context, Result};
use serde_json::{json, Map, Value};
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct Bookmark {
    pub name: String,
    pub song: Song,
    pub start_ms: i64,
    pub end_ms: i64,
    pub bar1_ms: i64,
    pub meter: usize,
    pub bars: usize,
    pub feel: f32,
    /// When it was saved (ms since 1970): its identity.
    pub created: i64,
    pub beats: Vec<f64>,
    pub a: usize,
    pub b: usize,
    pub one: usize,
    pub bpm: f32,
    /// When it was last changed (ms since 1970).
    pub modified: i64,
    /// The device whose times these are; "": this one.
    pub origin: String,
    /// Another device's loop: how much later (ms) the song runs here, once known.
    pub here: Option<i64>,
    raw: Map<String, Value>,
}

/// Beats in song ms, the loop as indices into them, a bar line, the tempo.
pub struct Grid {
    pub beats: Vec<f64>,
    pub a: usize,
    pub b: usize,
    pub one: usize,
    pub bpm: f32,
}

const VERSION: i64 = 2;

fn now_ms() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64)
}

impl Bookmark {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: &str,
        song: Song,
        start_ms: i64,
        end_ms: i64,
        bar1_ms: i64,
        meter: usize,
        bars: usize,
        feel: f32,
    ) -> Self {
        let created = now_ms();
        Bookmark {
            name: name.into(),
            song,
            start_ms,
            end_ms,
            bar1_ms,
            meter,
            bars,
            feel,
            created,
            beats: Vec::new(),
            a: 0,
            b: 0,
            one: 0,
            bpm: 0.0,
            modified: created,
            origin: String::new(),
            here: None,
            raw: Map::new(),
        }
    }

    /// Made on another device than this one (`me`).
    pub fn foreign(&self, me: &str) -> bool {
        !self.origin.is_empty() && self.origin != me
    }

    /// With its times as they are on this device.
    pub fn local(mut self) -> Self {
        let d = self.here.unwrap_or(0);
        for t in [&mut self.start_ms, &mut self.end_ms, &mut self.bar1_ms] {
            *t += d;
        }
        for b in &mut self.beats {
            *b += d as f64;
        }
        self
    }

    pub fn has_grid(&self) -> bool {
        self.beats.len() > 1 && self.a < self.b && self.b < self.beats.len()
    }

    pub fn with_grid(mut self, g: Grid) -> Self {
        (self.beats, self.a, self.b, self.one, self.bpm) = (g.beats, g.a, g.b, g.one, g.bpm);
        self
    }

    fn of(o: &Map<String, Value>) -> Option<Bookmark> {
        let s = |k: &str| o.get(k).and_then(Value::as_str).unwrap_or("").to_string();
        let i = |k: &str| o.get(k).and_then(Value::as_i64);
        let f = |k: &str| o.get(k).and_then(Value::as_f64);
        let start = i("startMs")?;
        Some(Bookmark {
            name: o.get("name")?.as_str()?.to_string(),
            song: Song {
                id: crate::songmap::canonical_id(&s("mediaId")),
                title: s("title"),
                artist: s("artist"),
                album: s("album"),
                app: s("pkg"),
            },
            start_ms: start,
            end_ms: i("endMs")?,
            bar1_ms: i("bar1Ms").unwrap_or(start),
            meter: i("meter").unwrap_or(4).max(1) as usize,
            bars: i("bars").unwrap_or(4).max(1) as usize,
            feel: f("feel").unwrap_or(1.0) as f32,
            created: i("created").unwrap_or(0),
            beats: o
                .get("beats")
                .and_then(Value::as_array)
                .map(|a| a.iter().filter_map(Value::as_f64).collect())
                .unwrap_or_default(),
            a: i("a").unwrap_or(0).max(0) as usize,
            b: i("b").unwrap_or(0).max(0) as usize,
            one: i("one").unwrap_or(0).max(0) as usize,
            bpm: f("bpm").unwrap_or(0.0) as f32,
            modified: i("modifiedMs").or(i("created")).unwrap_or(0),
            origin: s("origin"),
            here: i("hereMs"),
            raw: o.clone(),
        })
    }

    fn json(&self) -> Value {
        let mut o = self.raw.clone();
        let v = o.get("v").and_then(Value::as_i64).unwrap_or(1);
        let mut put = |k: &str, v: Value| {
            o.insert(k.into(), v);
        };
        put("v", json!(if self.has_grid() { v.max(VERSION) } else { v }));
        put("name", json!(self.name));
        put("pkg", json!(self.song.app));
        put("title", json!(self.song.title));
        put("artist", json!(self.song.artist));
        put("album", json!(self.song.album));
        put("mediaId", json!(self.song.id));
        put("startMs", json!(self.start_ms));
        put("endMs", json!(self.end_ms));
        put("bar1Ms", json!(self.bar1_ms));
        put("meter", json!(self.meter));
        put("bars", json!(self.bars));
        put("feel", json!(self.feel));
        put("created", json!(self.created));
        put("modifiedMs", json!(self.modified));
        if !self.origin.is_empty() {
            put("origin", json!(self.origin));
        }
        if let Some(d) = self.here {
            put("hereMs", json!(d));
        }
        if self.has_grid() {
            let beats: Vec<f64> = self
                .beats
                .iter()
                .map(|b| (b * 10.0).round() / 10.0)
                .collect();
            put("beats", json!(beats));
            put("a", json!(self.a));
            put("b", json!(self.b));
            put("one", json!(self.one));
            put("bpm", json!(self.bpm));
        }
        Value::Object(o)
    }

    /// For a UI: one JSON object.
    pub fn summary(&self) -> Value {
        json!({
            "name": self.name, "title": self.song.title, "artist": self.song.artist,
            "album": self.song.album, "start": self.start_ms, "end": self.end_ms,
            "bars": self.bars, "meter": self.meter, "created": self.created,
        })
    }
}

static STATE_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Keep stemflow's state (bookmarks, the loop options) in `dir` rather than
/// `$XDG_STATE_HOME/stemflow`: the Android app's files folder, where its bookmarks
/// have always been.
#[allow(dead_code)] // the Android app's
pub fn set_state_dir(dir: PathBuf) {
    let _ = STATE_DIR.set(dir);
}

/// Tests: keep stemflow's state in one temporary folder for the whole run. The
/// environment is the process's, so tests that each set their own folder moved
/// one another's state mid-test (a bookmark saved in one folder, looked for in
/// the other).
#[cfg(test)]
pub fn use_test_state_dir() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let d = std::env::temp_dir().join(format!("stemflow-test-{}", std::process::id()));
        std::env::set_var("XDG_STATE_HOME", d);
    });
}

/// The folder programs keep their state in: `$XDG_STATE_HOME`, else `%LOCALAPPDATA%` on
/// Windows and `~/.local/state` elsewhere.
pub fn state_home() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("XDG_STATE_HOME") {
        return Some(d.into());
    }
    if cfg!(windows) {
        return std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state"))
}

/// Where stemflow keeps its state.
pub fn state_dir() -> Option<PathBuf> {
    if let Some(d) = STATE_DIR.get() {
        return Some(d.clone());
    }
    // No test may touch the person's own mix, model and loops, asked for or not.
    #[cfg(test)]
    use_test_state_dir();
    Some(state_home()?.join("stemflow"))
}

fn file() -> Option<PathBuf> {
    Some(state_dir()?.join("bookmarks.json"))
}

/// Every entry as stored, with the bookmark it holds (None if it doesn't parse).
fn load() -> Vec<(Value, Option<Bookmark>)> {
    let Some(f) = file() else { return Vec::new() };
    let Ok(text) = std::fs::read_to_string(&f) else {
        return Vec::new();
    };
    match serde_json::from_str::<Value>(&text) {
        Ok(Value::Array(a)) => a
            .into_iter()
            .map(|o| {
                let b = o.as_object().and_then(Bookmark::of);
                (o, b)
            })
            .collect(),
        _ => {
            // unreadable: keep it aside rather than save over it
            let t = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs());
            let _ = std::fs::rename(&f, f.with_extension(format!("json.bad-{t}")));
            Vec::new()
        }
    }
}

pub fn all() -> Vec<Bookmark> {
    load().into_iter().filter_map(|(_, b)| b).collect()
}

/// One rewrite at a time: two at once (a save from the deck while the panel renames,
/// or tests side by side) shared the temporary file, and the later one's rename lost
/// the earlier one's bookmark, or left half-written JSON that the next read set aside.
static EDITING: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Rewrite the file: each entry through `f` (None drops it), unparsed ones kept.
fn edit(extra: Option<&Bookmark>, f: impl Fn(Bookmark) -> Option<Bookmark>) -> Result<()> {
    let _one = EDITING.lock().unwrap_or_else(|e| e.into_inner());
    let mut out = Vec::new();
    for (o, b) in load() {
        match b {
            None => out.push(o),
            Some(b) => {
                if let Some(b) = f(b) {
                    out.push(b.json())
                }
            }
        }
    }
    if let Some(b) = extra {
        out.push(b.json());
    }
    write(out)
}

/// Write the file (holding `EDITING`).
fn write(out: Vec<Value>) -> Result<()> {
    let path = file().context("no HOME")?;
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&Value::Array(out))?)?;
    std::fs::rename(&tmp, &path).context("writing bookmarks.json")?;
    CHANGES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(())
}

static CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts the times the saved loops were written: what syncs them watches it.
pub fn changes() -> u64 {
    CHANGES.load(std::sync::atomic::Ordering::Relaxed)
}

pub fn add(b: &Bookmark) -> Result<()> {
    edit(Some(b), Some)
}

/// Write `b` over the bookmark saved at the same time.
pub fn replace(b: &Bookmark) -> Result<()> {
    edit(None, |x| {
        if x.created != b.created {
            return Some(x);
        }
        let mut b = b.clone();
        b.modified = now_ms().max(x.modified + 1);
        Some(b)
    })
}

pub fn rename(created: i64, name: &str) -> Result<()> {
    edit(None, |mut x| {
        if x.created == created {
            x.name = name.into();
            // (later than the other device's change, even if its clock is ahead)
            x.modified = now_ms().max(x.modified + 1);
        }
        Some(x)
    })
}

pub fn remove(created: i64) -> Result<()> {
    let modified = all()
        .iter()
        .find(|b| b.created == created)
        .map_or(0, |b| b.modified);
    {
        let _one = EDITING.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = gone();
        g.push((created, now_ms().max(modified)));
        save_gone(g)?;
    }
    edit(None, |x| (x.created != created).then_some(x))
}

/// How much later (ms) the song runs here than where loop `created` was made.
pub fn set_here(created: i64, ms: i64) -> Result<()> {
    edit(None, |mut x| {
        if x.created == created {
            x.here = Some(ms);
        }
        Some(x)
    })
}

fn gone_file() -> Option<PathBuf> {
    Some(state_dir()?.join("bookmarks-gone.json"))
}

/// The loops deleted here or on a device synced with: (created, when deleted).
pub fn gone() -> Vec<(i64, i64)> {
    gone_file()
        .and_then(|f| std::fs::read_to_string(f).ok())
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

/// One entry a loop, the latest deletion; the newest few thousand are plenty.
fn save_gone(mut g: Vec<(i64, i64)>) -> Result<()> {
    g.sort_by_key(|&(c, at)| (c, std::cmp::Reverse(at)));
    g.dedup_by_key(|x| x.0);
    g.sort_by_key(|x| x.1);
    g.drain(..g.len().saturating_sub(5000));
    let f = gone_file().context("no HOME")?;
    if let Some(d) = f.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = f.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string(&g)?)?;
    std::fs::rename(&tmp, &f).context("writing bookmarks-gone.json")
}

/// An entry as another device may see it: whose times they are, not what's only so here.
fn shared(o: &Value, me: &str) -> Option<Value> {
    let mut o = o.as_object()?.clone();
    o.remove("hereMs");
    if o.get("origin")
        .and_then(Value::as_str)
        .unwrap_or("")
        .is_empty()
    {
        o.insert("origin".into(), json!(me));
    }
    Some(Value::Object(o))
}

/// Every saved loop, for another device; `me` is this one.
pub fn export(me: &str) -> Vec<Value> {
    load()
        .into_iter()
        .filter(|(_, b)| b.is_some())
        .filter_map(|(o, _)| shared(&o, me))
        .collect()
}

/// Take in another device's loops and deletions. How many changed here.
pub fn merge(marks: Vec<Value>, deleted: &[(i64, i64)], me: &str) -> Result<usize> {
    let _one = EDITING.lock().unwrap_or_else(|e| e.into_inner());
    let had = gone();
    let mut all_gone = had.clone();
    for d in deleted {
        // (written only when there's news)
        if !had.iter().any(|h| h.0 == d.0 && h.1 >= d.1) {
            all_gone.push(*d);
        }
    }
    if all_gone.len() != had.len() {
        save_gone(all_gone.clone())?;
    }
    let is_gone = |b: &Bookmark| {
        all_gone
            .iter()
            .any(|g| g.0 == b.created && g.1 >= b.modified)
    };

    let mut out = load();
    let mut changed = 0;
    let before = out.len();
    out.retain(|(_, b)| !b.as_ref().is_some_and(is_gone));
    changed += before - out.len();
    for o in marks {
        let Some(o) = shared(&o, "") else { continue };
        let Some(b) = o.as_object().and_then(Bookmark::of) else {
            continue; // from a later version, say
        };
        if b.created <= 0 || is_gone(&b) {
            continue;
        }
        let ours = out
            .iter_mut()
            .find(|(_, x)| x.as_ref().is_some_and(|x| x.created == b.created));
        let Some((x, xb)) = ours else {
            out.push((o, Some(b)));
            changed += 1;
            continue;
        };
        let was = shared(x, me).unwrap_or(Value::Null);
        let old = xb.as_ref().unwrap();
        // the same change time but not the same: both devices must pick the same one
        let (text, was_text) = (o.to_string(), was.to_string());
        let newer = b.modified > old.modified
            || (b.modified == old.modified && was != o && text > was_text);
        if !newer {
            continue;
        }
        let mut o = o;
        // what was found out about its times here still holds if they're the same
        if let Some(d) = old
            .here
            .filter(|_| old.start_ms == b.start_ms && old.beats == b.beats)
        {
            o["hereMs"] = json!(d);
        }
        let nb = o.as_object().and_then(Bookmark::of);
        (*x, *xb) = (o, nb);
        changed += 1;
    }
    if changed > 0 {
        write(out.into_iter().map(|(o, _)| o).collect())?;
    }
    Ok(changed)
}

/// This device's name for itself to others: a random word made once.
pub fn device_id() -> String {
    static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(f) = state_dir().map(|d| d.join("device")) else {
        return String::new();
    };
    if let Ok(s) = std::fs::read_to_string(&f) {
        if !s.trim().is_empty() {
            return s.trim().to_string();
        }
    }
    let mut r = [0u8; 8];
    if getrandom::fill(&mut r).is_err() {
        return String::new();
    }
    let id: String = r.iter().map(|b| format!("{b:02x}")).collect();
    if let Some(d) = f.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    match std::fs::write(&f, &id) {
        Ok(()) => id,
        Err(_) => String::new(),
    }
}

/// The bookmarks for a UI, newest song first, as a JSON array.
pub fn list_json() -> String {
    let v: Vec<Value> = all().iter().map(Bookmark::summary).collect();
    Value::Array(v).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_keeps_unknown_fields() {
        let mut o = Map::new();
        o.insert("name".into(), json!("Intro"));
        o.insert("mediaId".into(), json!("spotify:track:x"));
        o.insert("title".into(), json!("Corcovado"));
        o.insert("startMs".into(), json!(1000));
        o.insert("endMs".into(), json!(9000));
        o.insert("fromTheFuture".into(), json!(true));
        let b = Bookmark::of(&o).unwrap();
        assert_eq!(
            (b.bar1_ms, b.meter, b.bars, b.has_grid()),
            (1000, 4, 4, false)
        );
        let b = b.with_grid(Grid {
            beats: vec![500.0, 1000.0, 1500.0],
            a: 1,
            b: 2,
            one: 1,
            bpm: 120.0,
        });
        let j = b.json();
        assert_eq!(j["fromTheFuture"], json!(true));
        assert_eq!(j["v"], json!(2));
        let c = Bookmark::of(j.as_object().unwrap()).unwrap();
        assert!(c.has_grid() && c.song.same(&b.song) && c.end_ms == 9000);
    }

    /// As the other device would send it: `export` with its id.
    fn from(me: &str, b: &Bookmark) -> Value {
        shared(&b.json(), me).unwrap()
    }

    fn find(created: i64) -> Option<Bookmark> {
        all().into_iter().find(|b| b.created == created)
    }

    fn mark(created: i64, id: &str) -> Bookmark {
        let song = Song {
            id: id.into(),
            title: "Corcovado".into(),
            ..Default::default()
        };
        let mut b = Bookmark::new("Intro", song, 1000, 9000, 1000, 4, 4, 1.0);
        (b.created, b.modified) = (created, created);
        b.with_grid(Grid {
            beats: vec![500.0, 1000.3, 1500.7],
            a: 1,
            b: 2,
            one: 1,
            bpm: 120.0,
        })
    }

    #[test]
    fn merging() {
        use_test_state_dir();
        let c = 1_600_000_000_001;
        let b = mark(c, "https://open.spotify.com/track/abc?si=1");
        assert_eq!(merge(vec![from("phone", &b)], &[], "mac").unwrap(), 1);
        let x = find(c).unwrap();
        assert!(x.foreign("mac") && !x.foreign("phone"));
        assert_eq!(x.song.id, "spotify:track:abc");
        // the same again, or our own copy back: nothing to do
        let ours = |c| {
            export("mac")
                .into_iter()
                .find(|o| o["created"] == json!(c))
                .unwrap()
        };
        assert_eq!(merge(vec![from("phone", &b)], &[], "mac").unwrap(), 0);
        assert_eq!(merge(vec![ours(c)], &[], "mac").unwrap(), 0);

        // what's found out here stays here, through a rename there
        set_here(c, 120).unwrap();
        assert!(ours(c).get("hereMs").is_none());
        assert_eq!(find(c).unwrap().local().start_ms, 1120);
        let mut b2 = b.clone();
        (b2.name, b2.modified) = ("Verse".into(), c + 5);
        assert_eq!(merge(vec![from("phone", &b2)], &[], "mac").unwrap(), 1);
        let x = find(c).unwrap();
        assert_eq!((x.name.as_str(), x.here), ("Verse", Some(120)));
        // an older version doesn't undo it; a rename here beats both
        assert_eq!(merge(vec![from("phone", &b)], &[], "mac").unwrap(), 0);
        rename(c, "Bridge").unwrap();
        assert_eq!(merge(vec![from("phone", &b2)], &[], "mac").unwrap(), 0);
        assert_eq!(find(c).unwrap().name, "Bridge");

        // deleted here: it doesn't come back
        remove(c).unwrap();
        assert_eq!(merge(vec![from("phone", &b2)], &[], "mac").unwrap(), 0);
        assert!(find(c).is_none());
        // and deleted there: it goes here
        let d = 1_600_000_000_002;
        merge(vec![from("phone", &mark(d, "x"))], &[], "mac").unwrap();
        assert_eq!(merge(vec![], &[(d, d + 9)], "mac").unwrap(), 1);
        assert!(find(d).is_none());
        // changed after it was deleted elsewhere: kept
        let mut e = mark(d, "x");
        e.modified = d + 10;
        assert_eq!(merge(vec![from("phone", &e)], &[], "mac").unwrap(), 1);
        assert!(find(d).is_some());
        remove(d).unwrap();
        // nonsense is passed over
        assert_eq!(
            merge(vec![json!(3), json!({"name": "x"})], &[], "mac").unwrap(),
            0
        );
    }
}
