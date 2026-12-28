//! Linux I/O through the PulseAudio API (served by pipewire-pulse, or real PulseAudio).
//!
//! We create a null sink called `stemflow`, move the target app's streams into it,
//! capture its monitor, and play the result to the real output.

use super::{Capture, Io, Playback};
use crate::model::SAMPLE_RATE;
use anyhow::{bail, Context, Result};
use libpulse_binding::def::BufferAttr;
use libpulse_binding::sample::{Format, Spec};
use libpulse_binding::stream::Direction;
use libpulse_simple_binding::Simple;
use std::io::BufRead;
use std::os::unix::process::CommandExt;
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

const SINK: &str = "stemflow";
const FRAME: usize = 8; // bytes per stereo f32 frame

fn pactl(args: &[&str]) -> Result<String> {
    let out = Command::new("pactl")
        .args(args)
        .output()
        .context("running pactl")?;
    if !out.status.success() {
        bail!(
            "pactl {}: {}",
            args.join(" "),
            String::from_utf8_lossy(&out.stderr).trim()
        );
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

/// Returns the module index if we created the sink (so we unload it on exit).
fn ensure_sink() -> Result<Option<String>> {
    let sinks = pactl(&["list", "short", "sinks"])?;
    if sinks.lines().any(|l| l.split('\t').nth(1) == Some(SINK)) {
        return Ok(None);
    }
    let idx = pactl(&[
        "load-module",
        "module-null-sink",
        &format!("sink_name={SINK}"),
        "sink_properties=device.description=stemflow",
        "rate=44100",
        "channels=2",
    ])?;
    Ok(Some(idx.trim().to_string()))
}

/// Sink-input ids whose application.name contains `needle` (case-insensitive).
fn find_streams(needle: &str) -> Result<Vec<String>> {
    let needle = needle.to_lowercase();
    let mut ids = Vec::new();
    let mut cur: Option<String> = None;
    for line in pactl(&["list", "sink-inputs"])?.lines() {
        let l = line.trim();
        if let Some(id) = l.strip_prefix("Sink Input #") {
            cur = Some(id.to_string());
        } else if let Some(name) = l.strip_prefix("application.name = ") {
            if name.to_lowercase().contains(&needle) {
                ids.extend(cur.clone());
            }
        }
    }
    Ok(ids)
}

/// The sink our playback is on (the server moves it when a sink goes, and people do in
/// pavucontrol).
fn our_sink() -> Option<u32> {
    let out = Command::new("pactl")
        .args(["list", "sink-inputs"])
        .env("LC_ALL", "C")
        .output()
        .ok()?;
    sink_of(&String::from_utf8_lossy(&out.stdout), std::process::id())
}

/// The sink of process `pid`'s stream in `pactl list sink-inputs`.
fn sink_of(list: &str, pid: u32) -> Option<u32> {
    let pid = format!("application.process.id = \"{pid}\"");
    let mut sink = None;
    for l in list.lines().map(str::trim) {
        if l.starts_with("Sink Input #") {
            sink = None;
        } else if let Some(s) = l.strip_prefix("Sink: ") {
            sink = s.parse().ok();
        } else if l == pid {
            return sink;
        }
    }
    None
}

/// Tells the sink we play to going away from being moved off one that stays.
#[derive(Default)]
struct Sinks {
    now: Option<u32>,
    /// The one before, and when we were moved off it.
    was: Option<(u32, Instant)>,
}

impl Sinks {
    /// Our stream is on this sink.
    fn on(&mut self, sink: Option<u32>, t: Instant) {
        if let (Some(a), Some(b)) = (self.now, sink) {
            if a != b {
                self.was = Some((a, t));
            }
        }
        self.now = sink.or(self.now);
    }

    /// This sink was removed; whether we were playing to it. (The server moves its
    /// streams off just before or just after it says so.)
    fn removed(&mut self, sink: u32, t: Instant) -> bool {
        let ours = self.now == Some(sink)
            || self
                .was
                .is_some_and(|(s, at)| s == sink && t.duration_since(at) < Duration::from_secs(2));
        if ours {
            *self = Sinks::default();
        }
        ours
    }
}

/// Count the sink we play to going away in `OUTPUTS_GONE`, from the server's events.
fn watch_sinks() -> Result<()> {
    let mut cmd = Command::new("pactl");
    cmd.arg("subscribe")
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    // It goes when we do, however that is. (With the thread that started it, in fact:
    // the one below, which stays.)
    unsafe {
        cmd.pre_exec(|| {
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM);
            Ok(())
        });
    }
    let mut child = cmd.spawn().context("running pactl subscribe")?;
    let mut sinks = Sinks::default();
    sinks.on(our_sink(), Instant::now());
    for line in std::io::BufReader::new(child.stdout.take().unwrap()).lines() {
        // Event 'remove' on sink #52
        let line = line?;
        if line.contains(" on sink-input #") {
            sinks.on(our_sink(), Instant::now());
        } else if let Some(n) = line.strip_prefix("Event 'remove' on sink #") {
            if n.parse().is_ok_and(|n| sinks.removed(n, Instant::now())) {
                super::OUTPUTS_GONE.fetch_add(1, Ordering::Relaxed);
                sinks.on(our_sink(), Instant::now());
            }
        }
    }
    let _ = child.wait();
    Ok(())
}

struct Rec(Simple, Vec<u8>);

impl Capture for Rec {
    fn read(&mut self) -> Result<Vec<f32>> {
        self.0
            .read(&mut self.1)
            .map_err(|e| anyhow::anyhow!("capture: {e}"))?;
        Ok(self
            .1
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }
}

struct Play(Simple);

impl Playback for Play {
    fn write(&mut self, x: &[f32]) -> Result<()> {
        let b: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.0.write(&b).map_err(|e| anyhow::anyhow!("{e}"))
    }
}

pub fn open(grab: &str, output: Option<String>, name: &str, play_frames: usize) -> Result<Io> {
    let output = match output {
        Some(o) => o,
        None => pactl(&["get-default-sink"])?.trim().to_string(),
    };
    if output == SINK {
        bail!("default sink is `{SINK}` itself; pass --output <real sink> (see `pactl list short sinks`)");
    }
    let module = ensure_sink()?;
    let spec = Spec {
        format: Format::F32le,
        channels: 2,
        rate: SAMPLE_RATE,
    };
    let block = SAMPLE_RATE as usize / 50; // 20 ms
    let rec = Simple::new(
        None,
        "stemflow",
        Direction::Record,
        Some(&format!("{SINK}.monitor")),
        "capture",
        &spec,
        None,
        Some(&BufferAttr {
            maxlength: u32::MAX,
            tlength: u32::MAX,
            prebuf: u32::MAX,
            minreq: u32::MAX,
            fragsize: (block * FRAME) as u32,
        }),
    )
    .map_err(|e| anyhow::anyhow!("opening capture: {e}"))?;
    let play = Simple::new(
        None,
        "stemflow",
        Direction::Playback,
        Some(&output),
        name,
        &spec,
        None,
        Some(&BufferAttr {
            maxlength: u32::MAX,
            tlength: (play_frames * FRAME) as u32,
            prebuf: u32::MAX,
            minreq: u32::MAX,
            fragsize: u32::MAX,
        }),
    )
    .map_err(|e| anyhow::anyhow!("opening playback on {output}: {e}"))?;

    std::thread::spawn(|| {
        if let Err(e) = watch_sinks() {
            eprintln!("stemflow: can't tell when the output goes away: {e:#}");
        }
    });

    let grabbed = find_streams(grab)?;
    for id in &grabbed {
        pactl(&["move-sink-input", id, SINK])?;
    }
    let hint = grabbed.is_empty().then(|| {
        format!("(no `{grab}` stream yet; start playback, or move any app to \"stemflow\" in pavucontrol)")
    });
    let needle = grab.to_string();
    Ok(Io {
        capture: Box::new(Rec(rec, vec![0u8; block * FRAME])),
        playback: Box::new(Play(play)),
        // Pick up streams the app opens later (Spotify reopens on device changes).
        regrab: Box::new(move || {
            if let Ok(ids) = find_streams(&needle) {
                for id in ids {
                    let _ = pactl(&["move-sink-input", &id, SINK]);
                }
            }
        }),
        // Unloading the sink makes PipeWire move grabbed streams back to the default.
        cleanup: Box::new(move || {
            if let Some(m) = &module {
                let _ = pactl(&["unload-module", m]);
            }
        }),
        route: format!("{} `{grab}` stream(s) -> {SINK}", grabbed.len()),
        output,
        hint,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_our_stream() {
        let list = "Sink Input #7\n\tSink: 1\n\tProperties:\n\t\tapplication.process.id = \"12\"\n\
                    Sink Input #9\n\tSink: 4\n\tProperties:\n\t\tapplication.process.id = \"123\"\n";
        assert_eq!(sink_of(list, 123), Some(4));
        assert_eq!(sink_of(list, 12), Some(1));
        assert_eq!(sink_of(list, 1), None);
    }

    #[test]
    fn a_sink_that_goes_isnt_a_move() {
        let t = Instant::now();
        let later = |s| t + Duration::from_secs(s);
        // removed first, or our stream moved off it first
        for moved_first in [false, true] {
            let mut s = Sinks::default();
            s.on(Some(1), t);
            if moved_first {
                s.on(Some(2), later(9));
            }
            assert!(s.removed(1, later(9)));
            s.on(Some(2), later(9));
            assert!(!s.removed(1, later(9)), "once");
        }
        // moved by hand, and the old one goes later; another one goes
        let mut s = Sinks::default();
        s.on(Some(1), t);
        s.on(Some(2), later(1));
        assert!(!s.removed(3, later(2)));
        assert!(!s.removed(1, later(60)));
        assert!(s.removed(2, later(61)));
    }

    /// On a real server (the default one, so use a private one): cargo test pulse_server
    /// -- --ignored
    #[test]
    #[ignore]
    fn on_a_pulse_server() {
        let gone = || super::super::OUTPUTS_GONE.load(Ordering::Relaxed);
        let sink = |n: &str| {
            let a = format!("sink_name={n}");
            pactl(&["load-module", "module-null-sink", &a]).unwrap()
        };
        let wait = || std::thread::sleep(Duration::from_millis(700));
        let (_speakers, buds) = (sink("speakers"), sink("buds"));
        pactl(&["set-default-sink", "speakers"]).unwrap();
        let mut io = open("nothing", Some("buds".into()), "test", 4410).unwrap();
        std::thread::spawn(move || while io.playback.write(&[0.1; 1764]).is_ok() {});
        wait();
        let id = |n: &str| {
            let l = pactl(&["list", "short", "sinks"]).unwrap();
            let l = l.lines().find(|l| l.split('\t').nth(1) == Some(n)).unwrap();
            l.split('\t').next().unwrap().parse::<u32>().unwrap()
        };
        assert_eq!(our_sink(), Some(id("buds")));
        pactl(&["unload-module", buds.trim()]).unwrap();
        wait();
        assert_eq!(gone(), 1);
        // the server moved us; a sink we don't play to goes, and we're moved by hand
        assert!(our_sink().is_some());
        let other = sink("other");
        wait();
        let here = our_sink().unwrap();
        assert_ne!(here, id("other"));
        pactl(&["unload-module", other.trim()]).unwrap();
        wait();
        assert_eq!(gone(), 1);
    }
}
