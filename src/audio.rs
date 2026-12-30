//! Live mode: capture the target app, separate, and play the stems back.
//!
//! The platform part (`pulse` on Linux, `coreaudio` on macOS, `wasapi` on Windows) only moves audio:
//! it takes the app's sound away from the speakers, hands it to us as 44.1 kHz
//! stereo, and plays what we give back. Everything else is shared.

#[cfg(target_os = "macos")]
mod coreaudio;
#[cfg(target_os = "linux")]
mod pulse;
#[cfg(any(target_os = "macos", windows))]
mod resample;
#[cfg(windows)]
pub mod wasapi;
#[cfg(any(target_os = "macos", test))]
mod watch;
#[cfg(target_os = "macos")]
use coreaudio as backend;
#[cfg(target_os = "linux")]
use pulse as backend;
#[cfg(windows)]
use wasapi as backend;

use crate::control::{Control, Gains, MAX_EXTRAS};
use crate::model::{Separator, SAMPLE_RATE};
use crate::pace::Pace;
use crate::stream::{Stems, Streamer};
use anyhow::Result;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

/// Blocking source of interleaved 44.1 kHz stereo, about 20 ms per call.
pub trait Capture: Send {
    fn read(&mut self) -> Result<Vec<f32>>;
}

/// Blocking sink of interleaved 44.1 kHz stereo: returns once `x` is queued, which
/// waits while the device buffer (`play_frames` of [`backend::open`]) is full.
pub trait Playback: Send {
    fn write(&mut self, x: &[f32]) -> Result<()>;
}

/// An open route: the app's audio diverted to `capture`, `playback` to the speakers.
pub struct Io {
    pub capture: Box<dyn Capture>,
    pub playback: Box<dyn Playback>,
    /// Called every 2 s: pick up streams or processes the app opened since.
    pub regrab: Box<dyn FnMut() + Send>,
    /// Called from the Ctrl-C handler, just before exiting: give the app its sound back.
    pub cleanup: Box<dyn Fn() + Send + Sync>,
    /// What was grabbed, for the start-up line.
    pub route: String,
    /// The real output it plays to.
    pub output: String,
    /// Printed under the start-up line, e.g. when nothing was grabbed yet.
    pub hint: Option<String>,
}

/// Open the platform route for `grab` (an app name, case-insensitive substring).
pub fn open(grab: &str, output: Option<String>, name: &str) -> Result<Io> {
    // Keep the device buffer small and the jitter buffer in the player instead, so
    // the mix levels (applied as samples leave for the device) change within ~0.1 s.
    backend::open(grab, output, name, DEVICE_LAG)
}

/// The player's block: 20 ms.
const BLOCK: usize = SAMPLE_RATE as usize / 50;

/// Times the device we play to went away (headphones disconnected). `live` pauses the
/// music then, rather than carry on out loud on whatever output is next.
static OUTPUTS_GONE: AtomicU32 = AtomicU32::new(0);

/// Pause the captured app each time the output goes away.
fn pause_when_output_goes(deck: Option<Arc<crate::loopdeck::Deck>>, grab: &str) {
    let grab = grab.to_string();
    let mut seen = OUTPUTS_GONE.load(Ordering::Relaxed);
    std::thread::spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_millis(50));
        let n = OUTPUTS_GONE.load(Ordering::Relaxed);
        if n != std::mem::replace(&mut seen, n) {
            eprintln!("stemflow: the output device went away: pausing");
            match &deck {
                Some(d) => d.output_gone(),
                None => {
                    crate::source::for_app(&grab).pause();
                }
            }
        }
    });
}

static BEFORE_EXIT: std::sync::OnceLock<Box<dyn Fn() + Send + Sync>> = std::sync::OnceLock::new();

/// Give the app its sound back, if a route is open.
pub fn release() {
    if let Some(f) = BEFORE_EXIT.get() {
        f();
    }
}

/// Stop stemflow, giving the app its sound back first.
pub fn quit() -> ! {
    release();
    // Skip atexit/static destructors: tearing down CUDA under live audio threads segfaults.
    unsafe { libc::_exit(0) }
}

/// Exit on Ctrl-C (or the socket's `quit`) after `cleanup`.
fn on_ctrlc(running: Arc<AtomicBool>, cleanup: Box<dyn Fn() + Send + Sync>) -> Result<()> {
    let _ = BEFORE_EXIT.set(Box::new(move || {
        running.store(false, Ordering::SeqCst);
        cleanup();
    }));
    ctrlc::set_handler(|| quit())?;
    #[cfg(windows)]
    wasapi::on_close();
    Ok(())
}

/// No model: play the captured app straight back, printing its level every second.
/// Checks the route (capture, muting the original, playback) on its own.
pub fn passthrough(grab: &str, output: Option<String>, seconds: Option<f32>) -> Result<()> {
    let Io {
        mut capture,
        mut playback,
        mut regrab,
        cleanup,
        route,
        output,
        hint,
    } = open(grab, output, "passthrough")?;
    on_ctrlc(Arc::new(AtomicBool::new(true)), cleanup)?;
    eprintln!("stemflow: {route} -> passthrough -> {output} (Ctrl-C to stop)");
    if let Some(h) = hint {
        eprintln!("  {h}");
    }
    let (mut n, mut peak, mut total) = (0usize, 0f32, 0usize);
    let mut last_grab = Instant::now();
    loop {
        let v = capture.read()?;
        peak = v.iter().fold(peak, |m, x| m.max(x.abs()));
        n += v.len() / 2;
        playback.write(&v)?;
        if n >= SAMPLE_RATE as usize {
            total += n;
            let db = if peak > 0.0 {
                format!("{:6.1} dBFS", 20.0 * peak.log10())
            } else {
                "silence".into()
            };
            eprintln!("{:5.1}s  peak {db}", total as f32 / SAMPLE_RATE as f32);
            (n, peak) = (0, 0.0);
            if seconds.is_some_and(|s| total as f32 >= s * SAMPLE_RATE as f32) {
                return Ok(());
            }
        }
        if last_grab.elapsed().as_secs() >= 2 {
            last_grab = Instant::now();
            regrab();
        }
    }
}

pub type Live = Streamer<Box<dyn Separator + Send>>;

/// Stem frames the player waits for before it starts (again).
fn refill(hop: usize, slack: f32) -> usize {
    hop + (slack * SAMPLE_RATE as f32) as usize
}

/// Seconds from the source to the speakers once playing, if it starts in silence (no
/// model runs yet): stems come a whole hop at a time, so the wait for `refill` ends
/// with a hop, and the device's buffer fills out of that. Starting in the middle of a
/// song adds the model's run time. From there on it's measured (`crate::pace`).
pub fn start_lag(hop: usize, delay: usize, slack: f32) -> f64 {
    let wait = refill(hop, slack).div_ceil(hop) * hop;
    (wait + delay) as f64 / SAMPLE_RATE as f64
}

/// One hop from the worker to the player.
struct Hop {
    stems: Stems,
    /// They are the plain mix (stems only when looping).
    plain: bool,
    /// When the newest input frame was captured, and how far the stems trail it.
    at: Instant,
    trail: usize,
    /// The first since the worker was away on a model switch or a loop to separate.
    fresh: bool,
}

/// `load` builds the streamer for a model id when the menu switches models.
#[allow(clippy::too_many_arguments)]
pub fn live(
    st: Live,
    ctl: Arc<Control>,
    beats: Option<Arc<crate::beats::Tracker>>,
    deck: Option<Arc<crate::loopdeck::Deck>>,
    grab: &str,
    output: Option<String>,
    slack: f32,
    load: impl Fn(&str) -> Result<(Live, &'static str, Vec<&'static str>)>,
) -> Result<()> {
    let mut io = open(grab, output, ctl.target())?;
    let running = Arc::new(AtomicBool::new(true));
    let cleanup = std::mem::replace(&mut io.cleanup, Box::new(|| {}));
    on_ctrlc(running.clone(), cleanup)?;
    pause_when_output_goes(deck.clone(), grab);
    run(io, running, st, ctl, beats, deck, slack, load)
}

/// `live` on an open route, until its capture ends.
#[allow(clippy::too_many_arguments)]
fn run(
    io: Io,
    running: Arc<AtomicBool>,
    st: Live,
    ctl: Arc<Control>,
    beats: Option<Arc<crate::beats::Tracker>>,
    deck: Option<Arc<crate::loopdeck::Deck>>,
    slack: f32,
    load: impl Fn(&str) -> Result<(Live, &'static str, Vec<&'static str>)>,
) -> Result<()> {
    let mut st = Some(st);
    let Io {
        mut capture,
        mut playback,
        mut regrab,
        cleanup: _,
        route,
        output,
        hint,
    } = io;
    let mut hop = st.as_ref().unwrap().hop; // the running model's
    let block = BLOCK;
    eprintln!(
        "stemflow: {route} -> {} -> {output}; latency ≈ {:.1}s (Ctrl-C to stop)",
        ctl.target(),
        start_lag(hop, st.as_ref().unwrap().delay(), slack)
    );
    if let Some(h) = hint {
        eprintln!("  {h}");
    }

    // capture -> worker -> playback, each on its own thread.
    let (tx_in, rx_in) = mpsc::channel::<(Instant, Vec<f32>)>();
    let (tx_out, rx_out) = mpsc::channel::<Hop>();
    let r = running.clone();
    let cdeck = deck.clone();
    std::thread::spawn(move || {
        while r.load(Ordering::Relaxed) {
            let Ok(v) = capture.read() else { break };
            if let Some(d) = &cdeck {
                d.hear(&v);
            }
            if tx_in.send((Instant::now(), v)).is_err() {
                break;
            }
        }
    });
    // The output trails the input by the separator's delay; the player maps what it
    // plays onto the tracker's timeline (input frames) with it.
    let delay = Arc::new(std::sync::atomic::AtomicUsize::new(
        st.as_ref().unwrap().delay(),
    ));
    if let Some(tr) = beats.clone() {
        let (c, r) = (ctl.clone(), running.clone());
        std::thread::spawn(move || beat_loop(&tr, &c, &r));
    }
    let (pbeats, pdelay) = (beats.clone(), delay.clone());
    let pctl = ctl.clone();
    let pdeck = deck.clone();
    // follows the hop when the model is switched
    let wait = Arc::new(AtomicUsize::new(refill(hop, slack)));
    let pwait = wait.clone();
    let player = std::thread::spawn(move || -> Result<()> {
        use mpsc::{RecvTimeoutError, TryRecvError};
        // bass, band and the extra stems (all zero past the model's)
        let (mut bass, mut band) = (Vec::<f32>::new(), Vec::<f32>::new());
        let mut ext: Vec<Vec<f32>> = vec![Vec::new(); MAX_EXTRAS];
        let mut pos = 0; // frames already played from the front of the buffers
        let mut buffering = true;
        let mut g = pctl.all_gains();
        let mut out = vec![0f32; 2 * block];
        let mut lim = Limiter::new();
        let mut hush = Hush::new(OUTPUTS_GONE.load(Ordering::Relaxed), Instant::now());
        let mut played = 0i64; // stem frames played: input frame (played - delay)
                               // a loop block plus the limiter's lookahead, and its click
        let (mut lb, mut lr, mut lc) = (
            vec![0f32; 4 * block],
            vec![0f32; 4 * block],
            vec![0f32; 2 * block],
        );
        let mut ls: Vec<Vec<f32>> = vec![vec![0f32; 4 * block]; MAX_EXTRAS];
        let mut looping = false; // the last block came from the looper
        let t0 = Instant::now();
        let secs = |t: Instant| match t.checked_duration_since(t0) {
            Some(d) => d.as_secs_f64(),
            None => -(t0 - t).as_secs_f64(),
        };
        let device = Duration::from_secs_f64(DEVICE_LAG as f64 / SAMPLE_RATE as f64);
        let mut pace = Pace::new(SAMPLE_RATE, DEVICE_LAG as f64 / SAMPLE_RATE as f64);
        if let Some(d) = &pdeck {
            d.set_lag(DEVICE_LAG as i64);
        }
        loop {
            // Take whatever the worker has finished. Wait only when the live stream is
            // what plays and it's starved: a loop never waits for the separator (a
            // model switch can hold it for many seconds), but takes all there is, as it goes
            // into the buffer that a loop or a pause plays on into. While buffering, always take
            // more: otherwise a first hop of more than two blocks but less than
            // `refill` would spin here forever without playing.
            let avail = bass.len() / 2 - pos;
            if buffering || looping || avail < 2 * block {
                let asked = Instant::now();
                let next = if !looping && (buffering || avail < block) {
                    match rx_out.recv_timeout(std::time::Duration::from_millis(200)) {
                        Ok(st) => Some(st),
                        Err(RecvTimeoutError::Timeout) => None,
                        Err(RecvTimeoutError::Disconnected) => return Ok(()),
                    }
                } else {
                    match rx_out.try_recv() {
                        Ok(st) => Some(st),
                        Err(TryRecvError::Empty) => None,
                        Err(TryRecvError::Disconnected) => return Ok(()),
                    }
                };
                if let Some(h) = next {
                    // Another model's first stems, and the device has run (nearly) dry
                    // waiting for them: start over with a margin, as after running dry.
                    // Without one, each run a little longer than the last is heard.
                    if h.fresh && !looping && asked.elapsed() > device / 2 {
                        buffering = true;
                    }
                    let (st, plain) = (h.stems, h.plain);
                    pace.arrived(st.band.len() / 2, secs(h.at), h.trail, h.fresh);
                    // every live block goes into the loop buffer, played or not
                    if let Some(d) = &pdeck {
                        let ex: Vec<&[f32]> = st.extra.iter().map(|v| &v[..]).collect();
                        d.looper.push(&st.bass, &st.band, &ex);
                        if plain {
                            d.looper.mark_plain(st.band.len() / 2);
                        }
                    }
                    bass.drain(..2 * pos);
                    band.drain(..2 * pos);
                    for e in ext.iter_mut() {
                        e.drain(..2 * pos);
                    }
                    pos = 0;
                    let mut more = st.extra.into_iter();
                    for e in ext.iter_mut() {
                        match more.next() {
                            Some(v) => e.extend(v),
                            None => e.resize(e.len() + st.bass.len(), 0.0),
                        }
                    }
                    bass.extend(st.bass);
                    band.extend(st.band);
                }
            }
            // While a loop plays, or what's left after a pause, the live stream passes
            // unheard.
            if let Some(d) = &pdeck {
                let n = d.looper.follow(played, bass.len() / 2 - pos, block);
                pos += n;
                played += n as i64;
            }
            let avail = bass.len() / 2 - pos;
            let mut target = pctl.all_gains();
            let src = pdeck.as_ref().and_then(|d| {
                d.looper
                    .read(&mut lb, &mut lr, &mut ls, &mut lc, 2 * block, block)
            });
            looping = src.is_some();
            let live = (!looping).then_some(played);
            // The plain mix (not separated: stems only when looping) plays as it is,
            // from the band's place.
            if let Some(d) = &pdeck {
                if (looping && d.looper.plain_now()) || (!looping && d.stems_only()) {
                    target = Gains::PLAIN;
                }
            }
            if let (Some(at), Some(d)) = (src, &pdeck) {
                // A loop (or the music playing on after one, or after a pause): from
                // the buffer, at the same levels.
                let src = stems_of(&lb, &lr, &ls);
                mix_block(&src, 0, block, &g, &target, &mut out);
                lim.apply(&mut out, mix_peak(&src, block, block, &target));
                for (i, c) in lc[..block].iter().enumerate() {
                    for ch in 0..2 {
                        out[2 * i + ch] = (out[2 * i + ch] + CLICK_LEVEL * c).clamp(-1.0, 1.0);
                    }
                }
                if let Some(tr) = pbeats.as_ref().filter(|_| pctl.click()) {
                    if d.looper.tail_playing() && !d.looper.live_paused() {
                        let delay = pdelay.load(Ordering::Relaxed) as i64;
                        tr.click(&mut out, at - delay, CLICK_LEVEL);
                    }
                }
                d.set_heard(at - DEVICE_LAG as i64);
            } else {
                if buffering {
                    if avail < pwait.load(Ordering::Relaxed) {
                        continue;
                    }
                    buffering = false;
                }
                if avail < block {
                    eprintln!("warning: playback ran dry; rebuffering");
                    buffering = true;
                    continue;
                }
                let src = stems_of(&bass, &band, &ext);
                mix_block(&src, pos, block, &g, &target, &mut out);
                // Look one block ahead (it's already buffered) so the limiter is down
                // before a peak arrives rather than clipping it.
                let ahead = (avail - block).min(block);
                let next = mix_peak(&src, pos + block, ahead, &target);
                lim.apply(&mut out, next);
                if let Some(tr) = pbeats.as_ref().filter(|_| pctl.click()) {
                    let d = pdelay.load(Ordering::Relaxed) as i64;
                    tr.click(&mut out, played - d, CLICK_LEVEL);
                }
                if let Some(d) = &pdeck {
                    d.set_heard(played - DEVICE_LAG as i64);
                }
                played += block as i64;
                pos += block;
            }
            g = target;
            // (before hushing: music we silence ourselves isn't a dropout)
            let sounding = out.iter().any(|x| x.abs() > crate::pace::SILENCE);
            let sounds = hush.apply(
                OUTPUTS_GONE.load(Ordering::Relaxed),
                &mut out,
                Instant::now(),
            );
            let b = pace.write(secs(Instant::now()), block, sounding, live, None);
            if let Some(s) = b.lag {
                pctl.set_lag(s);
            }
            if let Some(s) = b.dropout {
                let n = pctl.dropouts.fetch_add(1, Ordering::Relaxed) + 1;
                eprintln!("warning: dropout {n}: {s:.2}s of silence");
                pctl.touch();
            }
            playback.write(&out)?;
            if sounds {
                hush.sounded(Instant::now()); // (a write can wait long for a device)
            }
            pace.written(secs(Instant::now()));
        }
    });

    let mut hop_s = hop as f32 / SAMPLE_RATE as f32;
    let mut pending: Vec<f32> = Vec::new();
    let mut last_grab = Instant::now();
    let mut out_frames = 0i64; // stem frames sent to the player: the buffer's frames
    let mut capturing = false; // sending the plain mix (stems only when looping)
    let mut fresh = false; // the worker was away: see `Hop`
    for (mut at, v) in &rx_in {
        pending.extend(v);
        if let Some(id) = ctl.take_request() {
            fresh = true;
            if let Some(d) = &deck {
                d.cut("model switch");
            }
            let prev = ctl.model();
            eprintln!("stemflow: switching to {id}");
            drop(st.take()); // free the GPU before loading the next one
            st = Some(match load(&id) {
                Ok((s, target, extras)) => {
                    ctl.switched(&id, target, &extras);
                    delay.store(s.delay(), Ordering::Relaxed);
                    s
                }
                Err(e) => {
                    eprintln!("stemflow: couldn't load {id}: {e:#}; back to {prev}");
                    ctl.switch_failed(&id, &e);
                    load(&prev)?.0
                }
            });
            // It may need longer hops than the last one, or do with shorter.
            hop = st.as_ref().unwrap().hop;
            hop_s = hop as f32 / SAMPLE_RATE as f32;
            wait.store(refill(hop, slack), Ordering::Relaxed);
            ctl.set_hop(hop_s);
            // A loop that's playing is heard in the new model's stems too.
            if let (Some(d), Some(s)) = (&deck, st.as_mut()) {
                match crate::looper::restem(&d.looper, s, true) {
                    Ok(true) => eprintln!("stemflow: loop separated again with {id}"),
                    Ok(false) => {}
                    Err(e) => eprintln!("stemflow: couldn't separate the loop again: {e:#}"),
                }
            }
            // Skip what queued up while loading, so the delay doesn't grow.
            while let Ok((t, v)) = rx_in.try_recv() {
                at = t;
                pending.extend(v);
            }
            let keep = pending.len().min(2 * hop);
            pending.drain(..pending.len() - keep);
        }
        let Some(st) = st.as_mut() else { continue };
        if let Some(d) = &deck {
            let plain = d.stems_only();
            // A loop to separate: the parts of it still the plain mix.
            if plain && d.looper.restem_range(false).is_some() {
                fresh = true;
                let t = Instant::now();
                match crate::looper::restem(&d.looper, st, false) {
                    Ok(_) => eprintln!(
                        "stemflow: loop separated in {:.2}s",
                        t.elapsed().as_secs_f32()
                    ),
                    Err(e) => eprintln!("stemflow: couldn't separate the loop: {e:#}"),
                }
            }
            if plain != capturing {
                // the separator's held-back frames are dropped (or start afresh)
                capturing = plain;
                d.cut(if plain {
                    "separating -> capture only"
                } else {
                    "capture only -> separating"
                });
                st.reset();
                delay.store(if plain { 0 } else { st.delay() }, Ordering::Relaxed);
            }
            // where the player is now: the newest input, whose stems land `delay`
            // frames later in the buffer
            let lag = if capturing { 0 } else { st.delay() };
            d.set_input(out_frames + (pending.len() / 2 + lag) as i64);
        }
        while pending.len() >= 2 * hop {
            let backlog = pending.len() as f32 / 2.0 / SAMPLE_RATE as f32;
            if backlog > 2.0 * hop_s {
                eprintln!(
                    "warning: {backlog:.1}s of input queued; compute can't keep up (raise --hop)"
                );
            }
            let chunk: Vec<f32> = pending.drain(..2 * hop).collect();
            // Every hop the separator gets: the tracker's frame count is the timeline.
            if let Some(tr) = &beats {
                tr.push(&chunk);
            }
            out_frames += hop as i64;
            // `at` is for the newest frame that's come in
            let queued = pending.len() as f64 / 2.0 / SAMPLE_RATE as f64;
            let at = at - Duration::from_secs_f64(queued);
            if capturing {
                // capture only: the chunk to the buffer and the speakers as it is
                let stems = Stems {
                    bass: vec![0f32; 2 * hop],
                    band: chunk,
                    extra: Vec::new(),
                };
                let h = Hop {
                    stems,
                    plain: true,
                    at,
                    trail: 0,
                    fresh: std::mem::take(&mut fresh),
                };
                if tx_out.send(h).is_err() {
                    return player.join().unwrap();
                }
                continue;
            }
            // (Silence too, when the app is paused or between songs: the end of what
            // played is still in there. It leaves the GPU alone once that's out.)
            let t = Instant::now();
            let stems = st.process(&chunk)?;
            let dt = t.elapsed().as_secs_f32();
            if st.ran() {
                ctl.compute_us.store((dt * 1e6) as u64, Ordering::Relaxed);
            }
            if dt > hop_s {
                ctl.overruns.fetch_add(1, Ordering::Relaxed);
                eprintln!("warning: run took {dt:.2}s > hop {hop_s:.2}s");
            }
            let h = Hop {
                stems,
                plain: false,
                at,
                trail: st.delay(),
                fresh: std::mem::take(&mut fresh),
            };
            if tx_out.send(h).is_err() {
                return player.join().unwrap();
            }
        }
        // Pick up streams the app opens later (Spotify reopens on device changes).
        if last_grab.elapsed().as_secs() >= 2 {
            last_grab = Instant::now();
            regrab();
        }
    }
    Ok(())
}

const CLICK_LEVEL: f32 = 0.35;
const BEAT_EVERY: std::time::Duration = std::time::Duration::from_secs(3);

/// While the click is on, re-analyse the last 30 s every few seconds.
fn beat_loop(tr: &crate::beats::Tracker, ctl: &Control, running: &AtomicBool) {
    let mut last = Instant::now();
    while running.load(Ordering::Relaxed) {
        std::thread::sleep(std::time::Duration::from_millis(250));
        if !ctl.click() || last.elapsed() < BEAT_EVERY {
            continue;
        }
        last = Instant::now();
        *tr.settings.lock().unwrap() = crate::beats::Settings {
            meter: ctl.meter() as usize,
            feel: ctl.feel(),
            ..Default::default()
        };
        match tr.analyze() {
            Ok(true) => {
                let i = tr.info();
                ctl.set_beats(format!("{:.0} bpm · {}/bar", i.bpm, i.meter));
                eprintln!(
                    "beats: {:.1} bpm, {}/bar, {} beats, analysis {:.2}s, drift {:.0} ms",
                    i.bpm,
                    i.meter,
                    i.beats,
                    i.analysis_s,
                    i.drift_s * 1e3
                );
            }
            Ok(false) => ctl.set_beats(String::new()),
            Err(e) => eprintln!("beats: analysis failed: {e:#}"),
        }
    }
}

/// Frames between what the player writes and what is heard: the device buffer.
const DEVICE_LAG: usize = 5 * BLOCK;

/// `n` frames of the mix from `pos`, the gains ramping from `g0` to `g1` (no zipper
/// noise when they change).
/// The stems in `Gains` order: target, band, then each extra.
fn stems_of<'a>(bass: &'a [f32], band: &'a [f32], ext: &'a [Vec<f32>]) -> Vec<&'a [f32]> {
    let mut v = vec![bass, band];
    v.extend(ext.iter().map(|e| &e[..]));
    v
}

fn gain_list(g: &Gains) -> [f32; 2 + MAX_EXTRAS] {
    let mut v = [0.0; 2 + MAX_EXTRAS];
    v[0] = g.target;
    v[1] = g.band;
    v[2..].copy_from_slice(&g.extras);
    v
}

/// `n` frames of the stems (`stems_of` order) from `pos`, gains ramping from `g0` to
/// `g1` across the block.
fn mix_block(s: &[&[f32]], pos: usize, n: usize, g0: &Gains, g1: &Gains, out: &mut [f32]) {
    let (a0, a1) = (gain_list(g0), gain_list(g1));
    for i in 0..n {
        let a = (i as f32 + 1.0) / n as f32;
        for ch in 0..2 {
            let k = 2 * (pos + i) + ch;
            out[2 * i + ch] = s
                .iter()
                .enumerate()
                .filter(|(j, x)| (a0[*j] != 0.0 || a1[*j] != 0.0) && x.len() > k)
                .map(|(j, x)| (a0[j] + (a1[j] - a0[j]) * a) * x[k])
                .sum();
        }
    }
}

/// Peak of the mix (the stems at `gains`) over `n` frames from `start`.
fn mix_peak(s: &[&[f32]], start: usize, n: usize, gains: &Gains) -> f32 {
    let g = gain_list(gains);
    (2 * start..2 * (start + n)).fold(0f32, |m, k| {
        let v: f32 = s
            .iter()
            .enumerate()
            .filter(|(j, x)| g[*j] != 0.0 && x.len() > k)
            .map(|(j, x)| g[j] * x[k])
            .sum();
        m.max(v.abs())
    })
}

/// Block peak limiter with one block of lookahead: the gain ramps down across a
/// block to whatever both it and the next block need, so nothing goes over
/// `CEIL`, and recovers slowly (`RELEASE` per block) so it doesn't pump.
struct Limiter {
    g: f32,
}

impl Limiter {
    const CEIL: f32 = 0.97;
    /// ~6 dB/s at 20 ms blocks.
    const RELEASE: f32 = 1.014;

    fn new() -> Self {
        Limiter { g: 1.0 }
    }

    fn apply(&mut self, out: &mut [f32], next_peak: f32) {
        let peak = out.iter().fold(0f32, |m, x| m.max(x.abs()));
        let need = |p: f32| if p > Self::CEIL { Self::CEIL / p } else { 1.0 };
        let target = (self.g * Self::RELEASE)
            .min(1.0)
            .min(need(peak))
            .min(need(next_peak));
        let n = out.len() / 2;
        if self.g < 1.0 || target < 1.0 {
            for i in 0..n {
                let a = (i as f32 + 1.0) / n as f32;
                let g = self.g + (target - self.g) * a;
                out[2 * i] *= g;
                out[2 * i + 1] *= g;
            }
        }
        self.g = target;
    }
}

/// After the output went away: silence in place of the seconds of music still on their
/// way through the separator, so they don't come out of the next output while the app
/// pauses. Ends once they are out and it's quiet, or after `MOST` for an app that can't
/// be paused.
struct Hush {
    /// `OUTPUTS_GONE` as last seen.
    seen: u32,
    /// Blocks hushed so far, while hushing.
    on: Option<usize>,
    /// When something last sounded (before hushing).
    last: Instant,
}

impl Hush {
    /// More than the separator's delay and the buffers (blocks of 20 ms).
    const LEAST: usize = 6 * 50;
    const MOST: usize = 12 * 50;

    fn new(seen: u32, now: Instant) -> Self {
        Hush {
            seen,
            on: None,
            last: now,
        }
    }

    /// Silence `out` if it has to be; whether there was sound in it.
    fn apply(&mut self, gone: u32, out: &mut [f32], now: Instant) -> bool {
        let sounds = out.iter().any(|x| x.abs() > 1e-4);
        if gone != std::mem::replace(&mut self.seen, gone) {
            // quiet for as long already (paused long ago): nothing is on its way
            let quiet = now.duration_since(self.last).as_secs_f32() * 50.0;
            self.on = (sounds || quiet < Self::LEAST as f32).then_some(0);
        }
        if let Some(n) = &mut self.on {
            *n += 1;
            if *n > Self::MOST || (*n > Self::LEAST && !sounds) {
                self.on = None;
            } else {
                out.fill(0.0);
            }
        }
        sounds
    }

    fn sounded(&mut self, now: Instant) {
        self.last = now;
    }
}

#[cfg(test)]
mod hush_tests {
    use super::*;

    /// The seconds at which something is heard, the output going away at 10 s and
    /// `music` saying when there's music to play.
    fn heard(secs: usize, music: impl Fn(f32) -> bool) -> Vec<f32> {
        let t0 = Instant::now();
        let mut h = Hush::new(0, t0);
        let mut v = Vec::new();
        for b in 0..secs * 50 {
            let s = b as f32 / 50.0;
            let now = t0 + std::time::Duration::from_secs_f32(s);
            let mut out = [if music(s) { 0.5 } else { 0.0 }; 8];
            if h.apply((s >= 10.0) as u32, &mut out, now) {
                h.sounded(now);
            }
            if out[0] != 0.0 {
                v.push(s);
            }
        }
        v
    }

    #[test]
    fn what_was_on_its_way_isnt_heard() {
        // 4 s still come out; played again at 20 s
        let v = heard(30, |s| s < 14.0 || s >= 20.0);
        assert!(v.iter().all(|s| *s < 10.0 || *s >= 20.0));
        assert!(v.contains(&9.98) && v.contains(&20.0));
    }

    #[test]
    fn music_started_after_a_long_pause_is_heard_from_its_start() {
        let v = heard(30, |s| s < 2.0 || s >= 10.5);
        assert!(v.contains(&10.5), "{:?}", &v[90..110]);
    }

    #[test]
    fn an_app_that_wont_pause_comes_back() {
        let v = heard(30, |_| true);
        assert!(!v.contains(&21.9) && v.contains(&22.1));
    }
}

#[cfg(test)]
mod limiter_tests {
    use super::*;

    #[test]
    fn never_clips_and_recovers() {
        let mut lim = Limiter::new();
        let block = 960;
        // quiet, then a loud burst (announced one block ahead), then quiet again
        let level = |b: usize| if (5..10).contains(&b) { 3.0 } else { 0.5 };
        for b in 0..400 {
            let mut out: Vec<f32> = (0..2 * block)
                .map(|i| level(b) * ((i / 2) as f32 * 0.05).sin())
                .collect();
            lim.apply(&mut out, level(b + 1));
            let peak = out.iter().fold(0f32, |m, x| m.max(x.abs()));
            assert!(peak <= Limiter::CEIL + 1e-4, "block {b}: {peak}");
        }
        assert!(lim.g > 0.999, "recovered to {}", lim.g);
    }
}

/// The whole of live mode on a made-up source and speaker, in real time (at a tenth of
/// the usual hop): what goes in, and when each frame of it is heard.
#[cfg(test)]
mod live_tests {
    use super::*;
    use std::sync::Mutex;

    const RATE: f64 = SAMPLE_RATE as f64;
    /// 0.2 s hops, 0.3 s of lookahead.
    const HOP: usize = SAMPLE_RATE as usize / 5;
    const AHEAD: usize = HOP * 3 / 2;

    /// Plays `x` as an app would, a block every 20 ms from `t0`, then ends.
    struct Source {
        t0: Instant,
        x: Vec<f32>,
        pos: usize,
    }
    impl Capture for Source {
        fn read(&mut self) -> Result<Vec<f32>> {
            let to = (self.pos + 2 * BLOCK).min(self.x.len());
            anyhow::ensure!(to > self.pos, "the end");
            wait_until(self.t0 + Duration::from_secs_f64(to as f64 / 2.0 / RATE));
            let v = self.x[self.pos..to].to_vec();
            self.pos = to;
            Ok(v)
        }
    }

    /// To the moment: a device keeps time, and a model computes. One long sleep can end
    /// far too late (290 ms took 360 on the Mac runner), so in many short ones.
    fn wait_until(t: Instant) {
        loop {
            let left = t.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            std::thread::sleep(left.min(Duration::from_millis(5)));
        }
    }

    fn work_for(ms: u64) {
        wait_until(Instant::now() + Duration::from_millis(ms));
    }

    /// Everything played: when each block was heard, and its left channel.
    type Heard = Arc<Mutex<Vec<(Instant, Vec<f32>)>>>;

    /// A device with a buffer of `DEVICE_LAG`.
    struct Speaker {
        free: Instant,
        heard: Heard,
    }
    impl Playback for Speaker {
        fn write(&mut self, x: &[f32]) -> Result<()> {
            let starts = self.free.max(Instant::now());
            self.free = starts + Duration::from_secs_f64(x.len() as f64 / 2.0 / RATE);
            let left = x.iter().step_by(2).copied().collect();
            self.heard.lock().unwrap().push((starts, left));
            wait_until(self.free - Duration::from_secs_f64(DEVICE_LAG as f64 / RATE));
            Ok(())
        }
    }

    /// The mix as "bass"; runs take 100 ms, but run `slow.0` takes `slow.1`.
    struct Slow {
        runs: usize,
        slow: (usize, u64),
    }
    impl Separator for Slow {
        fn window_len(&self) -> usize {
            SAMPLE_RATE as usize
        }
        fn separate(&mut self, mix: &[f32]) -> Result<Vec<f32>> {
            self.runs += 1;
            let slow = self.runs == self.slow.0;
            work_for(if slow { self.slow.1 } else { 100 });
            Ok(mix.to_vec())
        }
    }

    /// The mix as "bass"; runs take 250 ms, but the third and fourth 20 and 40 ms more,
    /// as they do on a busy machine.
    struct Big(usize);
    impl Separator for Big {
        fn window_len(&self) -> usize {
            SAMPLE_RATE as usize
        }
        fn separate(&mut self, mix: &[f32]) -> Result<Vec<f32>> {
            self.0 += 1;
            let more = [0, 0, 20, 40].get(self.0 - 1).unwrap_or(&0);
            work_for(250 + more);
            Ok(mix.to_vec())
        }
    }

    /// Seconds of sound the listener got, when each source frame was heard (seconds
    /// after it played; frames are told apart by their level), and the controls.
    fn listen(secs: f64, sounds: impl Fn(f64) -> bool, slow: (usize, u64)) -> Run {
        listen_switching(secs, sounds, slow, None)
    }

    /// ...asking for another model at `switch.0` seconds, whose runs take 0.25 s and
    /// whose hop is `switch.1`.
    fn listen_switching(
        secs: f64,
        sounds: impl Fn(f64) -> bool,
        slow: (usize, u64),
        switch: Option<(f64, usize)>,
    ) -> Run {
        listen_to(secs, sounds, slow, switch, |_| None)
    }

    /// ...with a deck, made at the start.
    fn listen_to(
        secs: f64,
        sounds: impl Fn(f64) -> bool,
        slow: (usize, u64),
        switch: Option<(f64, usize)>,
        deck: impl Fn(Instant) -> Option<Arc<crate::loopdeck::Deck>>,
    ) -> Run {
        let n = (secs * RATE) as usize;
        // a slow ramp: the level says which frame it is
        let level = |k: usize| 0.1 + 0.8 * k as f32 / n as f32;
        let x: Vec<f32> = (0..2 * n)
            .map(|i| {
                if sounds(i as f64 / 2.0 / RATE) {
                    level(i / 2)
                } else {
                    0.0
                }
            })
            .collect();
        let heard = Heard::default();
        let t0 = Instant::now();
        let deck = deck(t0);
        let io = Io {
            capture: Box::new(Source { t0, x, pos: 0 }),
            playback: Box::new(Speaker {
                free: t0,
                heard: heard.clone(),
            }),
            regrab: Box::new(|| {}),
            cleanup: Box::new(|| {}),
            route: "test".into(),
            output: "test".into(),
            hint: None,
        };
        let ctl = Control::new("bass", 1.0, 1.0);
        let sep: Box<dyn Separator + Send> = Box::new(Slow { runs: 0, slow });
        let st = Streamer::new(sep, HOP, AHEAD, HOP / 10);
        let running = Arc::new(AtomicBool::new(true));
        if let Some((at, _)) = switch {
            let c = ctl.clone();
            std::thread::spawn(move || {
                wait_until(t0 + Duration::from_secs_f64(at));
                c.request_model("big", "Big");
            });
        }
        run(io, running, st, ctl.clone(), None, deck, 0.06, |_| {
            let (_, hop) = switch.ok_or_else(|| anyhow::anyhow!("no other model"))?;
            let sep: Box<dyn Separator + Send> = Box::new(Big(0));
            Ok((Streamer::new(sep, hop, AHEAD, HOP / 10), "bass", Vec::new()))
        })
        .unwrap();
        std::thread::sleep(Duration::from_millis(600)); // the player's own queue
        let heard = heard.lock().unwrap();
        let mut lags = Vec::new();
        for (t, b) in heard.iter() {
            for (i, v) in b.iter().enumerate().filter(|(_, v)| **v > 0.05) {
                let played = (v - 0.1) as f64 / 0.8 * n as f64 / RATE;
                let at = (*t - t0).as_secs_f64() + i as f64 / RATE;
                lags.push((played, at - played));
            }
        }
        Run { lags, ctl }
    }

    struct Run {
        /// For each frame heard: when the source played it, and how much later it was heard.
        lags: Vec<(f64, f64)>,
        ctl: Arc<Control>,
    }

    #[test]
    fn a_song_is_heard_to_its_end_and_the_lag_shown_is_the_lag() {
        // sound from 0.5 to 1.47 s, silence, and another song from 2.6 s
        let r = listen(3.6, |t| (0.5..1.47).contains(&t) || t > 2.6, (0, 0));
        let first: Vec<_> = r.lags.iter().filter(|l| l.0 < 2.0).collect();
        let sound = first.len() as f64 / RATE;
        assert!((sound - 0.97).abs() < 0.002, "{sound} s of 0.97 heard");
        // two hops and the lookahead
        let want = start_lag(HOP, AHEAD, 0.06);
        assert!((want - 0.7).abs() < 1e-3);
        for (at, lag) in &r.lags {
            assert!((lag - want).abs() < 0.06, "{at}: {lag}, not {want}");
        }
        assert!((r.ctl.lag() - want).abs() < 0.06, "shown: {}", r.ctl.lag());
        assert_eq!(r.ctl.dropouts.load(Ordering::Relaxed), 0);
    }

    struct NoNet;
    impl crate::beats::BeatModel for NoNet {
        fn run(&mut self, _: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
            anyhow::bail!("no network")
        }
    }

    /// A player that plays, but for `PAUSED` seconds in.
    struct Remote(Instant);
    const PAUSED: std::ops::Range<f64> = 1.5..3.0;
    impl crate::loopdeck::Source for Remote {
        fn pause(&self) -> bool {
            true
        }
        fn play(&self) -> bool {
            true
        }
        fn now(&self) -> Option<crate::loopdeck::Now> {
            let t = self.0.elapsed().as_secs_f64();
            let at = if t < PAUSED.end {
                t.min(PAUSED.start)
            } else {
                t - PAUSED.end + PAUSED.start
            };
            Some(crate::loopdeck::Now {
                song: crate::songmap::Song {
                    id: "x".into(),
                    title: "X".into(),
                    ..Default::default()
                },
                ms: (at * 1e3) as i64,
                playing: !PAUSED.contains(&t),
                len_ms: 100_000,
            })
        }
    }

    /// Paused in the player (as a media key does): silent at once, not when the pause has
    /// come through, though the player is only asked every 2 s. Then all that was on its
    /// way is heard, once, and what follows without a hole.
    #[test]
    fn a_pause_in_the_player_is_heard_at_once() {
        pauses_and_plays_on((0, 0));
    }

    /// A run that comes late while what was buffered plays on isn't heard: there's a
    /// margin, as live has (a busy Mac, 2026-12-30: 70 ms late, 0.36 s of silence).
    #[test]
    fn a_late_run_after_a_pause_is_not_heard() {
        std::thread::scope(|s| {
            for run in [10, 12, 15, 18] {
                s.spawn(move || pauses_and_plays_on((run, 170)));
            }
        });
    }

    fn pauses_and_plays_on(slow: (usize, u64)) {
        let deck = |t0| {
            let l = crate::looper::Looper::new(Box::new(NoNet));
            let d = crate::loopdeck::Deck::new(l, Box::new(Remote(t0)), Box::new(|| {}));
            d.watch(Duration::from_secs(2));
            Some(d)
        };
        let r = listen_to(7.0, |t| !PAUSED.contains(&t), slow, None, deck);
        let heard_at = |l: &(f64, f64)| l.0 + l.1;
        let before: Vec<_> = r.lags.iter().filter(|l| heard_at(l) < 2.5).collect();
        let stopped = before.iter().map(|l| heard_at(l)).fold(0.0, f64::max);
        assert!(stopped - PAUSED.start < 0.35, "silent at {stopped}");
        let left = PAUSED.start - before.last().unwrap().0;
        assert!(left > 0.3, "{left} s was on its way");
        // every frame is heard once (but for the fades)
        let mut last = 0f64;
        for l in &r.lags {
            let step = l.0 - last;
            let pause = last < PAUSED.start + 0.03 && l.0 > PAUSED.end - 0.03;
            assert!(
                last == 0.0 || pause || (-0.012..0.012).contains(&step),
                "from {last} to {}",
                l.0
            );
            last = l.0;
        }
        let on = r.lags.iter().map(heard_at).filter(|t| *t > 2.5);
        let on: Vec<f64> = on.collect();
        assert!(on[0] - PAUSED.end < 0.35, "plays on at {}", on[0]);
        // (where the pause was, it may wait for the next run: this model barely keeps up)
        for w in r.lags.windows(2) {
            let hole = heard_at(&w[1]) - heard_at(&w[0]);
            let paused = w[0].0 < PAUSED.start && heard_at(&w[1]) < 2.5 + PAUSED.end - 2.0;
            let seam = w[0].0 < PAUSED.start + 0.03 && w[1].0 > PAUSED.end - 0.03;
            let most = if seam { 0.3 } else { 0.015 };
            assert!(paused || hole < most, "a hole of {hole} s at {}", w[0].0);
        }
        assert_eq!(r.ctl.dropouts.load(Ordering::Relaxed), 0);
        // live again: the lag is measured, and right
        let last = r.lags.last().unwrap().1;
        assert!((r.ctl.lag() - last).abs() < 0.06, "{} {last}", r.ctl.lag());
        assert!((last - r.lags[0].1).abs() < 0.4, "{last}");
    }

    /// A model too slow for the first one's hop, switched to while playing: with its own
    /// hop it keeps up.
    #[test]
    fn a_bigger_model_takes_longer_hops() {
        // The player had time in hand from a longer first run, so the new model's first
        // stems come before it has given up on them (the second), or after.
        std::thread::scope(|s| {
            for first in [100, 130] {
                s.spawn(move || switches_to_longer_hops(first));
            }
        });
    }

    fn switches_to_longer_hops(first: u64) {
        let hop = HOP * 7 / 4; // 0.35 s
        let r = listen_switching(4.5, |_| true, (1, first), Some((1.0, hop)));
        assert!((r.ctl.hop() - 0.35).abs() < 1e-3, "{}", r.ctl.hop());
        assert_eq!(r.ctl.overruns.load(Ordering::Relaxed), 0);
        // at most the gap of the switch itself, and then a steady delay
        let n = r.ctl.dropouts.load(Ordering::Relaxed);
        assert!(n <= 1, "first run {first} ms: {n} dropouts");
        let late: Vec<f64> = r.lags.iter().filter(|l| l.0 > 2.5).map(|l| l.1).collect();
        let (min, max) = late
            .iter()
            .fold((f64::MAX, 0f64), |(a, b), l| (a.min(*l), b.max(*l)));
        assert!(
            late.len() > RATE as usize && max - min < 0.06,
            "first run {first} ms: {min} {max}"
        );
    }

    #[test]
    fn a_dropout_is_a_silence_not_a_slow_run() {
        // over the hop, but the buffer covers it (started mid-song, it has the first
        // run's time in hand as well as a hop)
        let r = listen(2.0, |_| true, (5, 215));
        assert_eq!(r.ctl.overruns.load(Ordering::Relaxed), 1);
        assert_eq!(r.ctl.dropouts.load(Ordering::Relaxed), 0);
        // far over: heard once, and everything after it comes later
        let r = listen(3.0, |_| true, (5, 700));
        assert_eq!(r.ctl.dropouts.load(Ordering::Relaxed), 1);
        let last = r.lags.last().unwrap().1;
        assert!(last > start_lag(HOP, AHEAD, 0.06) + 0.4, "{last}");
        assert!((r.ctl.lag() - last).abs() < 0.06, "{} {last}", r.ctl.lag());
    }
}
