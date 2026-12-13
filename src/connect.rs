//! Spotify Connect input: stemflow shows up as a speaker in Spotify's device list
//! (via librespot) and gets the decoded audio directly. It runs next to grabbing:
//! whatever the grabbed app plays and whatever Spotify sends to the speaker are
//! summed, so picking "stemflow (host)" in any Spotify app just works, with no
//! setting to change, and the grabbed app keeps working as before.
//!
//! Connecting, in the order it's tried:
//! 1. Credentials cached by an earlier pairing (`~/.cache/stemflow/spotify`): the
//!    device logs straight in and is listed in every Spotify app on the account,
//!    on any network.
//! 2. Zeroconf, always on: any Spotify app on the same network lists "stemflow (host)"
//!    under Devices; picking it pairs (and caches) that account. Picking it from
//!    another account switches to that one.
//! 3. `--spotify-login`, or no zeroconf: log in once in the browser (OAuth).
//!
//! librespot needs Spotify Premium.
//!
//! The player decodes far faster than real time, so the sink blocks once it is a
//! little ahead, and the capture (the grab route's clock) takes as much from it as
//! it reads from the app, with silence where the player has none.
//!
//! While the speaker is the active Spotify device, the loop deck pauses, seeks and
//! asks what's playing through it (see [`Connect`]'s `Source`), which is exact:
//! librespot says where the decoder is, and the queue says how far behind that the
//! input is.

use crate::loopdeck::{Now, Source};
use crate::songmap::Song;
use anyhow::{Context, Result};
use librespot::connect::{ConnectConfig, LoadRequest, LoadRequestOptions, Spirc};
use librespot::core::authentication::Credentials;
use librespot::core::cache::Cache;
use librespot::core::config::{DeviceType, SessionConfig};
use librespot::core::session::Session;
use librespot::discovery::Discovery;
use librespot::metadata::audio::{AudioItem, UniqueFields};
use librespot::playback::audio_backend::{Sink, SinkResult};
use librespot::playback::config::PlayerConfig;
use librespot::playback::convert::Converter;
use librespot::playback::decoder::AudioPacket;
use librespot::playback::mixer::{self, MixerConfig};
use librespot::playback::player::{Player, PlayerEvent};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const RATE: usize = librespot::playback::SAMPLE_RATE as usize;
const _: () = assert!(RATE == crate::model::SAMPLE_RATE as usize);
/// How far the player may decode ahead of the capture.
const AHEAD: usize = RATE / 2;

#[derive(Clone, Debug)]
pub struct Opts {
    /// The name in Spotify's device list.
    pub name: String,
    /// Log in through the browser now instead of waiting for a pairing.
    pub login: bool,
    /// Where the login and device id are kept (default `~/.cache/stemflow/spotify`;
    /// the app's files directory on Android).
    pub dir: Option<PathBuf>,
}

/// Stereo interleaved samples between the player and the capture.
#[derive(Default)]
struct Feed {
    q: Mutex<VecDeque<f32>>,
    room: Condvar,
}

impl Feed {
    /// Add as much as is queued (up to `x.len()`) into `x`.
    fn mix_into(&self, x: &mut [f32]) {
        let mut q = self.q.lock().unwrap();
        let n = q.len().min(x.len()) & !1;
        for (o, v) in x.iter_mut().zip(q.drain(..n)) {
            *o += v;
        }
        drop(q);
        self.room.notify_all();
    }

    /// Frames queued: decoded, not yet captured.
    fn queued(&self) -> usize {
        self.q.lock().unwrap().len() / 2
    }

    fn clear(&self) {
        self.q.lock().unwrap().clear();
        self.room.notify_all();
    }
}

struct FeedSink {
    shared: Arc<Shared>,
}

impl Sink for FeedSink {
    fn write(&mut self, packet: AudioPacket, _: &mut Converter) -> SinkResult<()> {
        let AudioPacket::Samples(s) = packet else {
            return Ok(()); // passthrough decoder isn't enabled
        };
        if !s.is_empty() {
            self.shared
                .decoded
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        let feed = &self.shared.feed;
        let mut q = feed.q.lock().unwrap();
        // (bounded: a capture that stopped reading mustn't wedge the player forever)
        let t = Instant::now();
        while q.len() >= 2 * AHEAD && t.elapsed() < Duration::from_secs(2) {
            q = feed
                .room
                .wait_timeout(q, Duration::from_millis(100))
                .unwrap()
                .0;
        }
        q.extend(s.iter().map(|&v| v as f32));
        Ok(())
    }
}

/// What the player last said, for `Source::now`.
#[derive(Default)]
struct Track {
    song: Option<Song>,
    len_ms: i64,
    /// Decoder position at `at`.
    ms: i64,
    at: Option<Instant>,
    playing: bool,
    /// We are the device playing (or paused on) a track: another device taking
    /// over stops our player.
    active: bool,
}

struct Shared {
    feed: Feed,
    track: Mutex<Track>,
    spirc: Mutex<Option<Spirc>>,
    stop: tokio::sync::Notify,
    /// The player wrote audio (since the last unplayable track).
    decoded: std::sync::atomic::AtomicBool,
    /// When `read`'s next block is due.
    next: Mutex<Option<Instant>>,
}

impl Shared {
    fn new() -> Self {
        Shared {
            feed: Feed::default(),
            track: Mutex::new(Track::default()),
            spirc: Mutex::new(None),
            stop: tokio::sync::Notify::new(),
            decoded: std::sync::atomic::AtomicBool::new(false),
            next: Mutex::new(None),
        }
    }
}

/// The running speaker: its audio for the capture, and its remote control.
#[derive(Clone)]
pub struct Connect(Arc<Shared>);

impl Connect {
    /// Add what Spotify sent to the speaker into a block of captured audio.
    pub fn mix_into(&self, x: &mut [f32]) {
        self.0.feed.mix_into(x);
    }

    /// The speaker as the only input (no capture to keep time, as on Android
    /// without a capture route): fill `x` at the real rate, blocking until the
    /// time of its last frame comes, with silence where the player has none.
    #[allow(dead_code)]
    pub fn read(&self, x: &mut [f32]) {
        let period = Duration::from_secs_f64((x.len() / 2) as f64 / RATE as f64);
        let due = {
            let mut next = self.0.next.lock().unwrap();
            let now = Instant::now();
            let due = match *next {
                // fell behind (suspend, a stall): don't burst to catch up
                Some(t) if now.saturating_duration_since(t) < Duration::from_millis(200) => t,
                _ => now,
            };
            *next = Some(due + period);
            due + period
        };
        if let Some(d) = due.checked_duration_since(Instant::now()) {
            std::thread::sleep(d);
        }
        x.fill(0.0);
        self.0.feed.mix_into(x);
    }

    /// Stop the speaker: it leaves Spotify's device list.
    #[allow(dead_code)]
    pub fn stop(&self) {
        self.0.stop.notify_one();
    }

    /// Spotify plays on this speaker (or is paused on it).
    pub fn active(&self) -> bool {
        self.0.track.lock().unwrap().active
    }

    fn spirc(&self, f: impl FnOnce(&Spirc) -> Result<(), librespot::core::Error>) -> bool {
        match self.0.spirc.lock().unwrap().as_ref() {
            Some(s) => f(s)
                .map_err(|e| eprintln!("stemflow: Spotify Connect: {e}"))
                .is_ok(),
            None => false,
        }
    }

    fn on_event(&self, ev: &PlayerEvent) {
        let mut t = self.0.track.lock().unwrap();
        let at = |t: &mut Track, ms: u32, playing: bool| {
            t.ms = ms as i64;
            t.at = Some(Instant::now());
            t.playing = playing;
            t.active = true;
        };
        match ev {
            PlayerEvent::TrackChanged { audio_item } => {
                t.song = Some(song(audio_item));
                t.len_ms = audio_item.duration_ms as i64;
            }
            PlayerEvent::Loading { position_ms, .. } => at(&mut t, *position_ms, false),
            PlayerEvent::Playing { position_ms, .. } => at(&mut t, *position_ms, true),
            PlayerEvent::Paused { position_ms, .. } => at(&mut t, *position_ms, false),
            PlayerEvent::PositionCorrection { position_ms, .. }
            | PlayerEvent::PositionChanged { position_ms, .. } => {
                let p = t.playing;
                at(&mut t, *position_ms, p)
            }
            PlayerEvent::Seeked { position_ms, .. } => {
                // what was decoded before the seek is from the wrong place
                self.0.feed.clear();
                let p = t.playing;
                at(&mut t, *position_ms, p)
            }
            PlayerEvent::Stopped { .. } | PlayerEvent::SessionDisconnected { .. } => {
                t.playing = false;
                t.active = false;
            }
            _ => {}
        }
    }
}

fn song(a: &AudioItem) -> Song {
    let (artist, album) = match &a.unique_fields {
        UniqueFields::Track { artists, album, .. } => (
            artists
                .iter()
                .map(|a| a.name.as_str())
                .collect::<Vec<_>>()
                .join(", "),
            album.clone(),
        ),
        UniqueFields::Local { artists, album, .. } => (
            artists.clone().unwrap_or_default(),
            album.clone().unwrap_or_default(),
        ),
        UniqueFields::Episode { show_name, .. } => (show_name.clone(), String::new()),
    };
    Song {
        id: a.uri.clone(),
        title: a.name.clone(),
        artist,
        album,
        app: String::new(),
    }
}

impl Source for Connect {
    fn pause(&self) -> bool {
        self.spirc(|s| s.pause())
    }
    fn play(&self) -> bool {
        self.spirc(|s| s.play())
    }
    fn now(&self) -> Option<Now> {
        let queued = self.0.feed.queued() as i64 * 1000 / RATE as i64;
        let t = self.0.track.lock().unwrap();
        if !t.active {
            return None;
        }
        let ran = match (t.playing, t.at) {
            (true, Some(at)) => at.elapsed().as_millis() as i64,
            _ => 0,
        };
        Some(Now {
            song: t.song.clone()?,
            // the input is behind the decoder by what's queued
            ms: (t.ms + ran - queued).max(0),
            playing: t.playing,
            len_ms: t.len_ms,
        })
    }
    fn seek(&self, ms: i64) -> bool {
        self.spirc(|s| s.set_position_ms(ms.max(0) as u32))
    }
    fn open(&self, song: &Song) -> bool {
        let Some(uri) = crate::songmap::spotify_uri(&song.id) else {
            return false;
        };
        self.spirc(|s| {
            // take over as the playing device if we aren't (ignored if we are)
            s.activate()?;
            s.load(LoadRequest::from_tracks(
                vec![uri],
                LoadRequestOptions {
                    start_playing: true,
                    ..Default::default()
                },
            ))
        })
    }
}

/// The app's own remote control, or the speaker's while Spotify plays on it.
pub struct Either {
    pub app: Box<dyn Source>,
    pub connect: Connect,
}

impl Source for Either {
    fn pause(&self) -> bool {
        if self.connect.active() {
            self.connect.pause()
        } else {
            self.app.pause()
        }
    }
    fn play(&self) -> bool {
        if self.connect.active() {
            self.connect.play()
        } else {
            self.app.play()
        }
    }
    fn now(&self) -> Option<Now> {
        if self.connect.active() {
            self.connect.now()
        } else {
            self.app.now()
        }
    }
    fn seek(&self, ms: i64) -> bool {
        if self.connect.active() {
            self.connect.seek(ms)
        } else {
            self.app.seek(ms)
        }
    }
    /// A bookmark plays where Spotify plays now; with nothing playing anywhere we
    /// can reach, on the speaker.
    fn open(&self, song: &Song) -> bool {
        if self.connect.active() {
            self.connect.open(song)
        } else {
            self.app.open(song) || self.connect.open(song)
        }
    }
}

fn cache_dir() -> PathBuf {
    std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(|| PathBuf::from("."))
        .join("stemflow/spotify")
}

/// "stemflow (laptop)": every machine running stemflow is its own speaker, so the
/// name says which one.
pub fn default_name() -> String {
    match hostname() {
        Some(h) => format!("stemflow ({h})"),
        None => "stemflow".into(),
    }
}

fn hostname() -> Option<String> {
    let mut buf = [0u8; 256];
    // SAFETY: gethostname writes at most buf.len() bytes into buf.
    if unsafe { libc::gethostname(buf.as_mut_ptr().cast(), buf.len()) } != 0 {
        return None;
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let h = String::from_utf8_lossy(&buf[..end]);
    let h = h.split('.').next().unwrap_or_default().trim();
    (!h.is_empty() && h != "localhost").then(|| h.to_string())
}

/// librespot makes up a new device id every run, which Spotify sees as a new speaker
/// each time. Keep the first one.
fn device_id(dir: &std::path::Path) -> String {
    let path = dir.join("device_id");
    if let Ok(id) = std::fs::read_to_string(&path) {
        let id = id.trim();
        if !id.is_empty() {
            return id.to_string();
        }
    }
    let id = SessionConfig::default().device_id;
    let _ = std::fs::create_dir_all(dir).and_then(|_| std::fs::write(&path, &id));
    id
}

/// librespot says what goes wrong through the `log` crate: onto stderr with ours
/// (logcat on Android). Its warnings and errors, which are events (the audio key
/// refusals among them); debug builds also get its info lines (pairing,
/// connecting). Other crates' errors only: symphonia warns about every junk frame.
struct Logger;

impl log::Log for Logger {
    fn enabled(&self, m: &log::Metadata) -> bool {
        if m.target().starts_with("librespot") {
            m.level() <= max_level()
        } else {
            m.level() <= log::Level::Error
        }
    }
    fn log(&self, r: &log::Record) {
        if self.enabled(r.metadata()) {
            eprintln!("{} {}: {}", r.level(), r.target(), r.args());
        }
    }
    fn flush(&self) {}
}

fn max_level() -> log::LevelFilter {
    if cfg!(debug_assertions) {
        log::LevelFilter::Info
    } else {
        log::LevelFilter::Warn
    }
}

/// Unplayable tracks in a row before the speaker pauses: Spotify refusing the
/// audio keys (librespot-org/librespot#1649) fails every track, and skipping
/// through the whole queue fires off key requests for all of it.
const MAX_UNPLAYABLE: u32 = 3;

/// Start the speaker. Its audio is mixed into the capture with
/// [`Connect::mix_into`]; it keeps (re)connecting in the background.
pub fn start(opts: Opts) -> Result<Connect> {
    static LOGGER: Logger = Logger;
    if log::set_logger(&LOGGER).is_ok() {
        log::set_max_level(max_level());
    }
    let c = Connect(Arc::new(Shared::new()));
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("starting the Spotify Connect runtime")?;
    let c2 = c.clone();
    std::thread::spawn(move || {
        if let Err(e) = rt.block_on(run(opts, c2)) {
            eprintln!("stemflow: Spotify Connect stopped: {e:#}");
        }
    });
    Ok(c)
}

async fn run(opts: Opts, c: Connect) -> Result<()> {
    let dir = opts.dir.clone().unwrap_or_else(cache_dir);
    // Credentials and volume only: no audio cache.
    let cache = Cache::new(Some(&dir), Some(&dir), None, None)
        .with_context(|| format!("opening {}", dir.display()))?;
    let session_config = SessionConfig {
        device_id: device_id(&dir),
        ..SessionConfig::default()
    };

    let discovery = Discovery::builder(
        session_config.device_id.clone(),
        session_config.client_id.clone(),
    )
    .name(opts.name.clone())
    .device_type(DeviceType::Computer)
    .launch();
    let mut discovery = match discovery {
        Ok(d) => Some(d),
        Err(e) => {
            eprintln!("stemflow: no zeroconf on this network ({e}); use --spotify-login");
            None
        }
    };

    let mut creds = cache.credentials();
    if opts.login || (creds.is_none() && discovery.is_none()) {
        creds = Some(oauth(&session_config.client_id)?);
    }
    match &creds {
        Some(_) => eprintln!(
            "stemflow: logging in to Spotify; pick \"{}\" under Devices in any Spotify app",
            opts.name
        ),
        None => eprintln!(
            "stemflow: open Spotify on a device on this network and pick \"{}\" under Devices (Premium needed)",
            opts.name
        ),
    }

    let mixer = mixer::find(None).context("no soft mixer")?(MixerConfig::default())?;
    let session = Session::new(session_config.clone(), Some(cache.clone()));
    let shared = c.0.clone();
    let player = Player::new(
        PlayerConfig::default(),
        session.clone(),
        mixer.get_soft_volume(),
        move || {
            Box::new(FeedSink {
                shared: shared.clone(),
            }) as Box<dyn Sink>
        },
    );
    let mut events = player.get_player_event_channel();
    let connect_config = ConnectConfig {
        name: opts.name.clone(),
        device_type: DeviceType::Computer,
        // stemflow sets the levels; Spotify's slider still works on top
        initial_volume: u16::MAX,
        ..Default::default()
    };

    let mut session = session;
    let mut task: Option<std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>> = None;
    let mut connecting = creds.is_some();
    let mut restarts: Vec<Instant> = Vec::new();
    let mut unplayable = 0u32;
    loop {
        tokio::select! {
            _ = c.0.stop.notified() => break,
            paired = async { futures_next(discovery.as_mut()).await }, if discovery.is_some() => {
                match paired {
                    Some(p) => {
                        eprintln!("stemflow: paired with a Spotify app");
                        creds = Some(p);
                        if let Some(s) = c.0.spirc.lock().unwrap().take() { let _ = s.shutdown(); }
                        if let Some(t) = task.take() { tokio::spawn(t); }
                        if !session.is_invalid() { session.shutdown(); }
                        connecting = true;
                    }
                    None => {
                        eprintln!("stemflow: zeroconf stopped; cached login still works");
                        discovery = None;
                    }
                }
            }
            _ = async {}, if connecting && creds.is_some() => {
                connecting = false;
                if session.is_invalid() {
                    session = Session::new(session_config.clone(), Some(cache.clone()));
                    player.set_session(session.clone());
                }
                match Spirc::new(connect_config.clone(), session.clone(), creds.clone().unwrap(), player.clone(), mixer.clone()).await {
                    Ok((s, t)) => {
                        eprintln!("stemflow: on Spotify as {} (\"{}\")", session.username(), opts.name);
                        *c.0.spirc.lock().unwrap() = Some(s);
                        task = Some(Box::pin(t));
                    }
                    Err(e) => eprintln!("stemflow: Spotify login failed: {e}"),
                }
            }
            _ = async { task.as_mut().unwrap().await }, if task.is_some() && !connecting => {
                task = None;
                c.0.spirc.lock().unwrap().take();
                restarts.retain(|t| t.elapsed() < Duration::from_secs(600));
                if restarts.len() >= 5 {
                    anyhow::bail!("the Spotify connection keeps dropping");
                }
                restarts.push(Instant::now());
                eprintln!("stemflow: Spotify connection dropped; reconnecting");
                if !session.is_invalid() { session.shutdown(); }
                connecting = true;
            }
            ev = events.recv() => match ev {
                Some(ev) => {
                    if let PlayerEvent::Unavailable { track_id, .. } = &ev {
                        // audio since the last failure: a track played in between
                        if c.0.decoded.swap(false, std::sync::atomic::Ordering::Relaxed) {
                            unplayable = 0;
                        }
                        unplayable += 1;
                        eprintln!("stemflow: Spotify couldn't play {track_id} (skipped)");
                        if unplayable == MAX_UNPLAYABLE {
                            eprintln!(
                                "stemflow: {MAX_UNPLAYABLE} tracks in a row wouldn't play; pausing. \
                                 If librespot said \"audio key error\" above, Spotify won't \
                                 let this account play on stemflow's speaker \
                                 (librespot-org/librespot#1649); grabbing the Spotify app \
                                 still works."
                            );
                            c.pause();
                        }
                    }
                    c.on_event(&ev);
                }
                None => anyhow::bail!("the Spotify player stopped"),
            },
        }
    }
    // Leave the device list: Spotify moves playback off a speaker that says goodbye.
    if let Some(s) = c.0.spirc.lock().unwrap().take() {
        let _ = s.shutdown();
    }
    if let Some(t) = task {
        let _ = tokio::time::timeout(Duration::from_secs(2), t).await;
    }
    player.stop();
    if !session.is_invalid() {
        session.shutdown();
    }
    c.0.feed.clear();
    eprintln!("stemflow: Spotify Connect speaker stopped");
    Ok(())
}

async fn futures_next(d: Option<&mut Discovery>) -> Option<Credentials> {
    use futures_util::StreamExt;
    d?.next().await
}

fn oauth(client_id: &str) -> Result<Credentials> {
    eprintln!("stemflow: opening the browser to log in to Spotify");
    let token = librespot::oauth::OAuthClientBuilder::new(
        client_id,
        "http://127.0.0.1:5588/login",
        vec!["streaming"],
    )
    .open_in_browser()
    .build()?
    .get_access_token()?;
    Ok(Credentials::with_access_token(token.access_token))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feed_mixes_what_is_queued() {
        let f = Feed::default();
        f.q.lock().unwrap().extend(std::iter::repeat_n(0.5f32, 10));
        let mut x = vec![0.25f32; 8];
        f.mix_into(&mut x);
        assert!(x.iter().all(|&v| v == 0.75));
        assert_eq!(f.queued(), 1);
        let mut x = vec![0.0f32; 8];
        f.mix_into(&mut x);
        assert_eq!(&x[..2], &[0.5, 0.5]);
        assert!(x[2..].iter().all(|&v| v == 0.0));
        assert_eq!(f.queued(), 0);
    }

    fn connect() -> Connect {
        Connect(Arc::new(Shared::new()))
    }

    #[test]
    fn read_keeps_real_time_and_fills_silence() {
        let c = connect();
        c.0.feed
            .q
            .lock()
            .unwrap()
            .extend(std::iter::repeat_n(0.5f32, 2 * 882 + 10));
        let mut x = vec![1f32; 2 * 882]; // 20 ms
        let t0 = Instant::now();
        c.read(&mut x);
        assert!(x.iter().all(|&v| v == 0.5));
        c.read(&mut x);
        assert_eq!((x[9], x[10]), (0.5, 0.0));
        for _ in 0..8 {
            c.read(&mut x);
        }
        assert!(x.iter().all(|&v| v == 0.0));
        // ten 20 ms blocks, each returned when its last frame is due
        let dt = t0.elapsed();
        assert!(dt >= Duration::from_millis(195), "{dt:?}");
    }

    #[test]
    fn now_is_behind_the_decoder_by_the_queue() {
        let c = connect();
        assert!(c.now().is_none() && !c.active());
        c.0.track.lock().unwrap().song = Some(Song {
            id: "spotify:track:x".into(),
            title: "t".into(),
            ..Default::default()
        });
        let uri =
            librespot::core::SpotifyUri::from_uri("spotify:track:4uLU6hMCjMI75M1A2tKUQC").unwrap();
        c.on_event(&PlayerEvent::Paused {
            play_request_id: 0,
            track_id: uri.clone(),
            position_ms: 10_000,
        });
        assert!(c.active());
        // half a second decoded ahead
        c.0.feed
            .q
            .lock()
            .unwrap()
            .extend(std::iter::repeat_n(0.0f32, 2 * RATE / 2));
        let n = c.now().unwrap();
        assert_eq!((n.ms, n.playing), (9_500, false));
        // a seek drops what was decoded from the old place
        c.on_event(&PlayerEvent::Seeked {
            play_request_id: 0,
            track_id: uri.clone(),
            position_ms: 20_000,
        });
        assert_eq!(c.now().unwrap().ms, 20_000);
        c.on_event(&PlayerEvent::Stopped {
            play_request_id: 0,
            track_id: uri,
        });
        assert!(!c.active() && c.now().is_none());
    }
}
