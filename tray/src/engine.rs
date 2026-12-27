//! stemflow itself, from the outside: asks it for its state over the control socket
//! (src/socket.rs), sends it what the person does, and starts and stops it. One thread
//! does it all; the windows read what it found (`Seen`).

use crate::panel::{LoopPanel, LoopPic, MixPanel};
use serde_json::Value;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
#[cfg(windows)]
use uds_windows::UnixStream;

const POLL: Duration = Duration::from_secs(1);
/// The loop view moves with the playhead.
const VIEW: Duration = Duration::from_millis(50);

pub enum Job {
    Send(Vec<String>),
    /// The answer to this line is for the clipboard.
    Copy(String),
    /// A slider: only the last line for each key is sent.
    Slide(String, String),
    /// Send, then show where the mix is (the hotkeys).
    Show(String),
    ToggleLoop,
    Toggle,
    /// Something to look at has opened: don't wait for the next poll.
    Look,
    /// Stop stemflow, then `done`.
    Quit(Sender<()>),
}

/// A message on screen for a moment: the text, and where the mix is (0..1).
#[derive(Clone, Debug)]
pub struct Note {
    pub text: String,
    pub level: Option<f32>,
    pub at: Instant,
}

/// What the windows show.
#[derive(Default)]
pub struct Seen {
    /// None: stemflow isn't running.
    pub state: Option<Value>,
    pub mix: Option<MixPanel>,
    /// Running, but its panel isn't one this app knows.
    pub mismatch: bool,
    pub loops: Option<LoopPanel>,
    pub pic: Option<LoopPic>,
    pub starting: Option<(Instant, String)>,
    pub error: String,
    pub note: Option<Note>,
    /// The line asked and its answer, for the loop window to put on the clipboard.
    pub copy: Option<(String, String)>,
}

/// What's open, so that only that is asked for.
#[derive(Default)]
pub struct Open {
    pub panel: AtomicBool,
    pub loops: AtomicBool,
    /// How many bars of the waveform to ask for.
    pub bins: AtomicU32,
}

/// src/socket.rs's `path()`.
fn socket() -> PathBuf {
    if let Some(p) = std::env::var_os("STEMFLOW_SOCKET") {
        return p.into();
    }
    if cfg!(windows) {
        return state_dir().join("control.sock");
    }
    match std::env::var_os("XDG_RUNTIME_DIR") {
        Some(d) => PathBuf::from(d).join("stemflow.sock"),
        None => state_dir().join("control.sock"),
    }
}

/// Where stemflow keeps its state (src/bookmarks.rs `state_dir`), and this app its logs.
pub fn state_dir() -> PathBuf {
    let var = |n: &str| std::env::var_os(n).map(PathBuf::from);
    let home = var("XDG_STATE_HOME")
        .or_else(|| var("LOCALAPPDATA").filter(|_| cfg!(windows)))
        .or_else(|| Some(var("HOME")?.join(".local/state")));
    home.unwrap_or_default().join("stemflow")
}

/// Runs kept before this one: stemflow.1.log (the last) to stemflow.5.log.
const KEPT: usize = 5;

/// The log of run `n` back (0: this one).
pub fn log_file(n: usize) -> PathBuf {
    state_dir().join(if n == 0 {
        "stemflow.log".into()
    } else {
        format!("stemflow.{n}.log")
    })
}

struct Conn {
    out: UnixStream,
    back: BufReader<UnixStream>,
}

impl Conn {
    fn open() -> std::io::Result<Conn> {
        let out = UnixStream::connect(socket())?;
        out.set_read_timeout(Some(Duration::from_secs(2)))?;
        let back = BufReader::new(out.try_clone()?);
        Ok(Conn { out, back })
    }

    fn ask(&mut self, line: &str) -> Option<String> {
        self.out.write_all(format!("{line}\n").as_bytes()).ok()?;
        let mut s = String::new();
        self.back.read_line(&mut s).ok()?;
        s.ends_with('\n').then_some(s)
    }
}

/// Flags for `stemflow live`, as for the systemd unit: STEMFLOW_ARGS="..." in `env` in
/// the state folder.
fn extra_args(text: &str) -> Vec<String> {
    let v = text
        .lines()
        .find_map(|l| l.trim().strip_prefix("STEMFLOW_ARGS="));
    let v = v.unwrap_or("").trim();
    let quoted = |q| v.strip_prefix(q).and_then(|v: &str| v.strip_suffix(q));
    let v = quoted('"').or_else(|| quoted('\'')).unwrap_or(v);
    v.split_whitespace().map(String::from).collect()
}

fn args() -> Vec<String> {
    extra_args(&std::fs::read_to_string(state_dir().join("env")).unwrap_or_default())
}

/// stemflow, next to this app, and the folder its models are in.
fn installed() -> Result<(PathBuf, PathBuf), String> {
    let me = std::env::current_exe().map_err(|e| e.to_string())?;
    let dir = me.parent().unwrap_or(Path::new("."));
    let exe = dir.join(format!("stemflow{}", std::env::consts::EXE_SUFFIX));
    if !exe.is_file() {
        return Err(format!("No {} (cargo build --release)", exe.display()));
    }
    let models = dir
        .ancestors()
        .map(|d| d.join("models"))
        .find(|d| d.is_dir());
    let models = models.ok_or_else(|| format!("No models folder at or above {}", dir.display()))?;
    Ok((exe, models))
}

fn command(exe: &Path) -> Command {
    #[allow(unused_mut)]
    let mut c = Command::new(exe);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        c.creation_flags(CREATE_NO_WINDOW);
    }
    c
}

fn now() -> String {
    #[cfg(windows)]
    return chrono::Local::now()
        .format("%Y-%m-%d %H:%M:%S%.3f")
        .to_string();
    #[cfg(not(windows))]
    String::new()
}

/// Keep the last runs' logs: a bug is often noticed after stemflow restarted.
fn rotate() {
    for n in (0..KEPT).rev() {
        let _ = std::fs::rename(log_file(n), log_file(n + 1));
    }
}

/// `from` into the log, each line with the time it came; the last one kept in `last`.
fn log(
    from: impl std::io::Read + Send + 'static,
    to: Arc<Mutex<Option<std::fs::File>>>,
    last: Arc<Mutex<String>>,
) {
    std::thread::spawn(move || {
        let mut r = BufReader::new(from);
        let mut buf = Vec::new();
        while matches!(r.read_until(b'\n', &mut buf), Ok(n) if n > 0) {
            let line = String::from_utf8_lossy(&buf).trim_end().to_string();
            buf.clear();
            if let Some(f) = to.lock().unwrap().as_mut() {
                let _ = writeln!(f, "{} {line}", now());
            }
            if !line.is_empty() {
                *last.lock().unwrap() = line;
            }
        }
    });
}

pub struct Engine {
    seen: Arc<Mutex<Seen>>,
    open: Arc<Open>,
    changed: Box<dyn Fn() + Send>,
    conn: Option<Conn>,
    child: Option<Child>,
    last_line: Arc<Mutex<String>>,
    /// The person wants it running: start it again if it falls over.
    want: bool,
    again: Option<Instant>,
}

impl Engine {
    /// `changed` is called after every change to `seen`.
    pub fn start(
        seen: Arc<Mutex<Seen>>,
        open: Arc<Open>,
        jobs: Receiver<Job>,
        changed: impl Fn() + Send + 'static,
    ) {
        let mut e = Engine {
            seen,
            open,
            changed: Box::new(changed),
            conn: None,
            child: None,
            last_line: Arc::default(),
            want: false,
            again: None,
        };
        std::thread::spawn(move || e.run(jobs));
    }

    fn run(&mut self, jobs: Receiver<Job>) {
        let (mut poll, mut view) = (Instant::now(), Instant::now());
        loop {
            let drawing = self.open.loops.load(Relaxed) && self.has_loop();
            let next = if drawing { poll.min(view) } else { poll };
            let first = match jobs.recv_timeout(next.saturating_duration_since(Instant::now())) {
                Ok(j) => Some(j),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => return,
            };
            if first.is_some() {
                // all that's waiting, with only the last place of each slider
                for j in latest(first.into_iter().chain(jobs.try_iter())) {
                    self.job(j);
                }
                poll = Instant::now();
            }
            if Instant::now() >= poll {
                self.poll();
                poll = Instant::now() + POLL;
            }
            if drawing && Instant::now() >= view {
                self.view();
                view = Instant::now() + VIEW;
            }
            (self.changed)();
        }
    }

    fn has_loop(&self) -> bool {
        crate::looper::has_loop(self.seen.lock().unwrap().loops.as_ref())
    }

    fn ask(&mut self, line: &str) -> Option<String> {
        if self.conn.is_none() {
            self.conn = Conn::open().ok();
        }
        let r = self.conn.as_mut()?.ask(line);
        if r.is_none() {
            self.conn = None;
        }
        r
    }

    fn note(&self, text: impl Into<String>, level: Option<f32>) {
        let n = Note {
            text: text.into(),
            level,
            at: Instant::now(),
        };
        self.seen.lock().unwrap().note = Some(n);
    }

    /// The state's reply to a line (None: stemflow isn't there).
    fn send(&mut self, line: &str) -> Option<Value> {
        let v: Value = serde_json::from_str(&self.ask(line)?).ok()?;
        if let Some(e) = v["error"].as_str() {
            self.note(e, None);
        }
        Some(v)
    }

    fn job(&mut self, j: Job) {
        match j {
            Job::Send(lines) => lines.iter().for_each(|l| {
                self.send(l);
            }),
            Job::Copy(line) => {
                let text = self.ask(&line);
                match text.and_then(|s| serde_json::from_str::<Option<String>>(&s).ok()?) {
                    Some(text) => self.seen.lock().unwrap().copy = Some((line, text)),
                    None => self.note("Couldn't make the message", None),
                }
            }
            Job::Slide(_, line) => {
                self.send(&line);
            }
            Job::Show(line) => match self.send(&line) {
                Some(s) if s["error"].is_null() => {
                    let at = (s["balance"].as_f64().unwrap_or(0.0) + 1.0) / 2.0;
                    self.note(s["description"].as_str().unwrap_or(""), Some(at as f32));
                }
                Some(_) => {}
                None => self.note("stemflow is off", None),
            },
            Job::ToggleLoop => {
                let Some(s) = self.send("state") else {
                    return self.note("stemflow is off", None);
                };
                let l = &s["loop"];
                if l.is_null() {
                    self.note("No looping: no beat model", None);
                } else if l["playing"] == true || l["finding"] == true {
                    self.send("loop live");
                    self.note("Live", None);
                } else if self.send("loop 4").is_some_and(|s| s["error"].is_null()) {
                    self.note("Looping the last 4 bars", None);
                }
            }
            Job::Toggle => {
                let on = {
                    let s = self.seen.lock().unwrap();
                    s.state.is_some() || s.starting.is_some()
                };
                if on {
                    self.stop();
                } else {
                    self.launch();
                }
            }
            Job::Look => {}
            Job::Quit(done) => {
                self.stop();
                let _ = done.send(());
            }
        }
    }

    fn poll(&mut self) {
        self.look_after_child();
        let state = self
            .ask("state")
            .and_then(|s| serde_json::from_str::<Value>(&s).ok());
        let on = state.is_some();
        let has_deck = state.as_ref().is_some_and(|s| !s["loop"].is_null());
        {
            let mut s = self.seen.lock().unwrap();
            s.state = state;
            if on {
                s.starting = None;
                s.error.clear();
            } else {
                (s.mix, s.loops, s.pic, s.mismatch) = (None, None, None, false);
            }
        }
        // (the mixer once too, so that the panel has it as it opens)
        let first = self.seen.lock().unwrap().mix.is_none();
        if on && (first || self.open.panel.load(Relaxed)) {
            let p = self
                .ask("mix panel")
                .map(|s| serde_json::from_str::<MixPanel>(&s));
            let mut s = self.seen.lock().unwrap();
            match p {
                Some(Ok(p)) => (s.mix, s.mismatch) = (Some(p), false),
                Some(Err(_)) => (s.mix, s.mismatch) = (None, true),
                None => {}
            }
        }
        if self.open.loops.load(Relaxed) {
            let p = if has_deck {
                self.ask("loop panel")
            } else {
                None
            };
            let p = p.and_then(|s| serde_json::from_str(&s).ok());
            self.seen.lock().unwrap().loops = p;
        }
    }

    fn view(&mut self) {
        let bins = self.open.bins.load(Relaxed).clamp(50, 2000);
        let p = self.ask(&format!("loop view {bins}"));
        self.seen.lock().unwrap().pic = p.and_then(|s| serde_json::from_str(&s).ok());
    }

    fn launch(&mut self) {
        self.want = true;
        self.again = None;
        let started = installed().and_then(|(exe, models)| {
            let _ = std::fs::create_dir_all(state_dir());
            rotate();
            let mut c = command(&exe);
            c.arg("live").arg("--models").arg(&models).args(args());
            c.current_dir(models.parent().unwrap_or(&models));
            c.stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            c.spawn().map_err(|e| format!("Couldn't start: {e}"))
        });
        let mut s = self.seen.lock().unwrap();
        match started {
            Ok(mut c) => {
                let f = std::fs::File::create(log_file(0)).ok();
                let f = Arc::new(Mutex::new(f));
                self.last_line = Arc::default();
                if let Some(o) = c.stdout.take() {
                    log(o, f.clone(), self.last_line.clone());
                }
                if let Some(o) = c.stderr.take() {
                    log(o, f, self.last_line.clone());
                }
                self.child = Some(c);
                let model = std::fs::read_to_string(state_dir().join("model")).unwrap_or_default();
                s.starting = Some((Instant::now(), model.trim().into()));
                s.error.clear();
            }
            Err(e) => {
                self.want = false;
                s.error = e;
            }
        }
    }

    fn stop(&mut self) {
        self.want = false;
        self.again = None;
        // it gives the app its volume back before it goes
        let asked = self.ask("quit").is_some();
        self.conn = None;
        if let Some(mut c) = self.child.take() {
            let until = Instant::now() + Duration::from_secs(if asked { 5 } else { 0 });
            while matches!(c.try_wait(), Ok(None)) && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(20));
            }
            if matches!(c.try_wait(), Ok(None)) {
                // still loading its model, or stuck
                let _ = c.kill();
                let _ = c.wait();
                restore();
            }
        } else if asked {
            // started elsewhere (a terminal): wait until it stops answering
            let until = Instant::now() + Duration::from_secs(5);
            while Conn::open().is_ok() && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        let mut s = self.seen.lock().unwrap();
        s.starting = None;
        s.error.clear();
    }

    /// If it has gone: say why if it was starting, else start it again in a moment.
    fn look_after_child(&mut self) {
        if let Some(Ok(Some(status))) = self.child.as_mut().map(|c| c.try_wait()) {
            self.child = None;
            self.conn = None;
            // (it may have died with the app turned down)
            if !status.success() {
                restore();
            }
            // the last lines may still be on their way to the log
            std::thread::sleep(Duration::from_millis(50));
            let mut s = self.seen.lock().unwrap();
            if s.starting.take().is_some() {
                let why = self.last_line.lock().unwrap().clone();
                let why = if why.is_empty() {
                    "see the log".into()
                } else {
                    why
                };
                s.error = format!("stemflow stopped while starting ({why})");
                self.want = false;
            } else if self.want && !status.success() {
                self.again = Some(Instant::now() + Duration::from_secs(3));
            }
        }
        if self.again.is_some_and(|t| Instant::now() >= t) {
            self.launch();
        }
    }
}

/// `stemflow restore`: the app's volume back after stemflow was killed (Windows).
fn restore() {
    if !cfg!(windows) {
        return;
    }
    let Ok((exe, _)) = installed() else { return };
    let mut c = command(&exe);
    c.arg("restore");
    let a = args();
    if let Some(i) = a.iter().position(|a| a == "--grab") {
        c.args(a.iter().skip(i).take(2));
    }
    let _ = c
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

/// The jobs in order, with a slider's earlier places dropped.
fn latest(jobs: impl Iterator<Item = Job>) -> Vec<Job> {
    let jobs: Vec<Job> = jobs.collect();
    let mut last: HashMap<String, usize> = HashMap::new();
    for (i, j) in jobs.iter().enumerate() {
        if let Job::Slide(k, _) = j {
            last.insert(k.clone(), i);
        }
    }
    let keep = |(i, j): (usize, Job)| match &j {
        Job::Slide(k, _) if last[k] != i => None,
        _ => Some(j),
    };
    jobs.into_iter().enumerate().filter_map(keep).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_from_the_env_file() {
        assert_eq!(
            extra_args("X=1\nSTEMFLOW_ARGS=\"--hop 2 --grab vlc\"\n"),
            ["--hop", "2", "--grab", "vlc"]
        );
        assert_eq!(extra_args("STEMFLOW_ARGS=--hop 2"), ["--hop", "2"]);
        assert!(extra_args("").is_empty());
    }

    #[test]
    fn sliders_send_where_they_ended() {
        let slide = |k: &str, l: &str| Job::Slide(k.into(), l.into());
        let jobs = [
            slide("a", "a1"),
            slide("b", "b1"),
            Job::Send(vec!["x".into()]),
            slide("a", "a2"),
        ];
        let left: Vec<String> = latest(jobs.into_iter())
            .into_iter()
            .map(|j| match j {
                Job::Slide(_, l) => l,
                Job::Send(l) => l[0].clone(),
                _ => unreachable!(),
            })
            .collect();
        assert_eq!(left, ["b1", "x", "a2"]);
    }
}
