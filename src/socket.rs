//! Live control over a Unix socket: the same knobs as the D-Bus service, for
//! platforms without a session bus (the macOS menu bar app) and for scripts.
//!
//! One request per line, one JSON reply per line, always the whole state:
//!
//! ```text
//! state                      -> {"ok":true,"balance":-1,...}
//! set balance -0.5           (also bass, band, second_level, model, click, meter, feel)
//! set stem_level 2 0.5       stem 2 of the state's `stems` (0 = the target) at 50%
//! nudge 0.1
//! snap solo|full|nobass|novocals
//! toggle solo|nobass         snap there, or back if it's already so
//! mix solo piano on          the mixer (src/mixer.rs): level <strip> <0..2>,
//!                            mute|solo <strip> on|off, split <instrument> on|off, full,
//!                            model <id>, click on|off
//! mix panel                  -> the mixer to show (src/mixer.rs), not the state
//! loop 4                     loop the last 4 bars (or resize the loop playing)
//! loop live                  back to the live stream (and the rest of
//!                            src/loopdeck/command.rs: top, move <da> <db>, unit <u>,
//!                            edges <a> <b>, bar1 <beat>, meter <n>, feel <x>,
//!                            click on|off, speed <x>, pitch <semitones>, keep_pitch on|off)
//! loop view 300              -> the loop for drawing (beats, peaks), not the state
//! loop panel                 -> the loop panel to show (src/loopdeck/panel.rs)
//! loop bookmarks             -> the saved loops, not the state (also loop save <name>,
//!                            recall|delete <created>, rename <created> <name>, repair,
//!                            playpause, stems_only on|off, mono_in on|off,
//!                            mono_out on|off, pair, join <code>, unpair,
//!                            paste <message>)
//! loop share <created>|all   -> a message with the loop's code (src/share.rs), as a string
//! quit                       stop stemflow (as Ctrl-C would), after replying
//! ```
//!
//! `echo state | nc -U <socket>` works for a quick look. The socket is
//! `$STEMFLOW_SOCKET`, else `$XDG_RUNTIME_DIR/stemflow.sock` (Linux), else
//! `~/Library/Application Support/stemflow/control.sock` (macOS),
//! `%LOCALAPPDATA%\stemflow\control.sock` (Windows) or
//! `~/.local/state/stemflow/control.sock`.

use crate::control::{save_levels, Control};
use anyhow::{bail, Context, Result};
use std::io::{BufRead, BufReader, Write};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::Ordering;
use std::sync::Arc;
#[cfg(windows)]
use uds_windows::{UnixListener, UnixStream};

pub fn path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("STEMFLOW_SOCKET") {
        return Some(p.into());
    }
    if cfg!(target_os = "linux") {
        if let Some(d) = std::env::var_os("XDG_RUNTIME_DIR") {
            return Some(PathBuf::from(d).join("stemflow.sock"));
        }
    }
    if cfg!(windows) {
        return Some(
            crate::bookmarks::state_home()?
                .join("stemflow")
                .join("control.sock"),
        );
    }
    let home = PathBuf::from(std::env::var_os("HOME")?);
    Some(if cfg!(target_os = "macos") {
        home.join("Library/Application Support/stemflow/control.sock")
    } else {
        home.join(".local/state/stemflow/control.sock")
    })
}

/// What the requests act on, besides the shared `Control`.
pub struct Info {
    pub models: PathBuf,
    pub app: String,
    pub hop: f64,
    /// Whether the beat tracker loaded (the click needs it).
    pub beats: bool,
}

/// Listen on the control socket from a background thread.
pub fn serve(ctl: Arc<Control>, info: Info) -> Result<PathBuf> {
    serve_at(path().context("no HOME")?, ctl, info)
}

fn serve_at(path: PathBuf, ctl: Arc<Control>, info: Info) -> Result<PathBuf> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    if UnixStream::connect(&path).is_ok() {
        bail!(
            "another stemflow is already listening on {}",
            path.display()
        );
    }
    let _ = std::fs::remove_file(&path); // left over from a run that was killed
    let listener =
        UnixListener::bind(&path).with_context(|| format!("binding {}", path.display()))?;
    let info = Arc::new(info);
    std::thread::spawn(move || {
        for conn in listener.incoming().flatten() {
            let (ctl, info) = (ctl.clone(), info.clone());
            std::thread::spawn(move || {
                let _ = handle(conn, &ctl, &info);
            });
        }
    });
    Ok(path)
}

fn handle(conn: UnixStream, ctl: &Control, info: &Info) -> Result<()> {
    let mut out = conn.try_clone()?;
    for line in BufReader::new(conn).lines() {
        let line = line?;
        // `loop bookmarks`: the saved loops, instead of the state
        if line.trim() == "loop bookmarks" {
            out.write_all(crate::bookmarks::list_json().as_bytes())?;
            out.write_all(b"\n")?;
            continue;
        }
        // `loop share <created>|all`: the message to send, as a JSON string, or null
        if let Some(what) = line.trim().strip_prefix("loop share") {
            let t = crate::share::message(what.trim()).ok();
            out.write_all(serde_json::json!(t).to_string().as_bytes())?;
            out.write_all(b"\n")?;
            continue;
        }
        // `loop panel`: the loop panel, instead of the state
        if line.trim() == "loop panel" {
            out.write_all(ctl.loop_panel().as_bytes())?;
            out.write_all(b"\n")?;
            continue;
        }
        // `mix panel`: the mixer, instead of the state
        if line.trim() == "mix panel" {
            let small = crate::mixer::info(ctl, &info.app, info.hop);
            let models = crate::models::scan(&info.models);
            out.write_all(ctl.mix_panel(&models, &small).json().as_bytes())?;
            out.write_all(b"\n")?;
            continue;
        }
        // `loop view <bins>`: the loop for drawing, instead of the state
        if let Some(n) = line.trim().strip_prefix("loop view") {
            let bins = n.trim().parse().unwrap_or(200);
            out.write_all(ctl.loop_view(bins).as_bytes())?;
            out.write_all(b"\n")?;
            continue;
        }
        let reply = match request(line.trim(), ctl, info) {
            Ok(()) => state(ctl, info, None),
            Err(e) => state(ctl, info, Some(&format!("{e:#}"))),
        };
        out.write_all(reply.as_bytes())?;
        out.write_all(b"\n")?;
    }
    Ok(())
}

fn num(v: Option<&str>) -> Result<f32> {
    v.context("missing value")?.parse().context("not a number")
}

fn request(line: &str, ctl: &Control, info: &Info) -> Result<()> {
    let mut words = line.splitn(3, ' ');
    let cmd = words.next().unwrap_or("");
    let (a, b) = (words.next(), words.next());
    match cmd {
        "" | "state" => return Ok(()),
        "nudge" => ctl.set_balance(ctl.balance() + num(a)?),
        "snap" => {
            let name = a.context("snap what?")?;
            ctl.snap(name)
                .with_context(|| format!("unknown snap `{name}`"))?;
        }
        "quit" => {
            // As Ctrl-C does, this gives the app its sound back before exiting; give
            // the reply a moment to go out first.
            std::thread::spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(100));
                crate::audio::quit();
            });
            return Ok(());
        }
        "toggle" => {
            let name = a.context("toggle what?")?;
            ctl.toggle_snap(name)
                .with_context(|| format!("unknown snap `{name}`"))?;
        }
        // (saved below, as every change to the mix is)
        "mix" => ctl.line(line, &info.models)?,
        "loop" => {
            // the rest of the line: `loop move 1 -1` has three words
            let rest = line.trim().strip_prefix("loop").unwrap_or("").trim();
            return ctl.loop_command(rest);
        }
        "set" => match a.context("set what?")? {
            "balance" => ctl.set_balance(num(b)?),
            "bass" => ctl.set_levels(num(b)?, ctl.levels().1),
            "band" => ctl.set_levels(ctl.levels().0, num(b)?),
            "second_level" => ctl.set_second_level(num(b)?),
            // `set stem_level <i> <v>`: stem i of `stems` (0 = the target)
            "stem_level" => {
                let mut w = b.context("which stem?")?.split_whitespace();
                let i: usize = w
                    .next()
                    .context("which stem?")?
                    .parse()
                    .context("stem index")?;
                ctl.set_stem_level(i, num(w.next())?)
            }
            "model" => {
                let id = b.context("which model?")?;
                let m = crate::models::find(&info.models, id)
                    .with_context(|| format!("no model `{id}`"))?;
                ctl.choose_model(&m);
            }
            "click" => {
                let on = matches!(b, Some("1" | "true" | "on"));
                ctl.set_beat_options(on, ctl.meter(), ctl.feel());
                if !on {
                    ctl.set_beats(String::new());
                }
                return Ok(());
            }
            "meter" => {
                ctl.set_beat_options(ctl.click(), num(b)? as u32, ctl.feel());
                return Ok(());
            }
            "feel" => {
                ctl.set_beat_options(ctl.click(), ctl.meter(), num(b)?);
                return Ok(());
            }
            k => bail!("unknown setting `{k}`"),
        },
        c => bail!("unknown request `{c}`"),
    }
    save_levels(ctl);
    Ok(())
}

fn js(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn state(ctl: &Control, info: &Info, err: Option<&str>) -> String {
    let (bass, band) = ctl.levels();
    let models: Vec<String> = crate::models::scan(&info.models)
        .into_iter()
        .map(|m| {
            let k = m.stem_key();
            let kl = crate::models::stem_key_label(&k);
            format!("[{},{},{},{}]", js(&m.id), js(&m.label), js(&k), js(&kl))
        })
        .collect();
    let mut f = vec![
        format!("\"ok\":{}", err.is_none()),
        format!("\"balance\":{}", ctl.balance()),
        format!("\"bass\":{bass}"),
        format!("\"band\":{band}"),
        format!("\"second\":{}", js(ctl.second().unwrap_or(""))),
        format!("\"second_level\":{}", ctl.second_level()),
        format!(
            "\"stems\":[{}]",
            ctl.stems()
                .iter()
                .map(|s| format!("[{},{}]", js(s), js(&crate::models::stem_key_label(s))))
                .collect::<Vec<_>>()
                .join(",")
        ),
        format!(
            "\"stem_levels\":[{}]",
            ctl.stem_levels()
                .iter()
                .map(|v| v.to_string())
                .collect::<Vec<_>>()
                .join(",")
        ),
        format!("\"description\":{}", js(&ctl.describe())),
        format!("\"target\":{}", js(ctl.target())),
        format!("\"model\":{}", js(&ctl.model())),
        format!("\"status\":{}", js(&ctl.status())),
        format!("\"app\":{}", js(&info.app)),
        format!("\"latency\":{}", ctl.lag()),
        format!("\"hop\":{}", info.hop),
        format!(
            "\"compute\":{}",
            ctl.compute_us.load(Ordering::Relaxed) as f64 / 1e6
        ),
        format!("\"overruns\":{}", ctl.overruns.load(Ordering::Relaxed)),
        format!("\"dropouts\":{}", ctl.dropouts.load(Ordering::Relaxed)),
        format!("\"beat_tracker\":{}", info.beats),
        format!("\"click\":{}", ctl.click()),
        format!("\"meter\":{}", ctl.meter()),
        format!("\"feel\":{}", ctl.feel()),
        format!("\"beats\":{}", js(&ctl.beats())),
        format!("\"models\":[{}]", models.join(",")),
        format!("\"loop\":{}", ctl.loop_json()),
    ];
    if let Some(e) = err {
        f.push(format!("\"error\":{}", js(e)));
    }
    format!("{{{}}}", f.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info() -> Info {
        Info {
            models: PathBuf::from("/nonexistent"),
            app: "spotify".into(),
            hop: 1.0,
            beats: false,
        }
    }

    #[test]
    fn answers_over_the_socket() {
        crate::bookmarks::use_test_state_dir();
        let ctl = Control::new("bass", 1.0, 1.0);
        let dir = std::env::temp_dir().join(format!("sf-sock-{}", std::process::id()));
        let path = serve_at(dir.join("control.sock"), ctl.clone(), info()).unwrap();
        let mut c = UnixStream::connect(&path).unwrap();
        c.write_all(b"set balance 1\n").unwrap();
        let mut reply = String::new();
        BufReader::new(c).read_line(&mut reply).unwrap();
        assert!(reply.starts_with("{\"ok\":true,\"balance\":1,"), "{reply}");
        assert_eq!(ctl.balance(), 1.0);
        // a second stemflow leaves the first one's socket alone
        assert!(serve_at(path, ctl, info()).is_err());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn requests() {
        let ctl = Control::new("bass", 1.0, 1.0);
        let info = info();
        // Levels are saved on change; keep that out of the real state dir.
        crate::bookmarks::use_test_state_dir();
        request("snap solo", &ctl, &info).unwrap();
        assert_eq!(ctl.balance(), -1.0);
        request("set balance 0.5", &ctl, &info).unwrap();
        request("nudge -0.25", &ctl, &info).unwrap();
        assert!((ctl.balance() - 0.25).abs() < 1e-6);
        assert!(request("snap sideways", &ctl, &info).is_err());
        assert!(request("set model nope", &ctl, &info).is_err());
        let s = state(&ctl, &info, Some("a \"quoted\" error"));
        assert!(s.starts_with("{\"ok\":false,\"balance\":0.25,"), "{s}");
        assert!(
            s.ends_with(",\"models\":[],\"loop\":null,\"error\":\"a \\\"quoted\\\" error\"}"),
            "{s}"
        );
    }
}
