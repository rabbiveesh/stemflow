//! Windows I/O through WASAPI (Windows 10 2004+).
//!
//! Process loopback records one app's output, but unlike the Mac's process taps it
//! doesn't silence the original, and it records what the volume mixer lets through: an
//! app muted there records as silence. Its samples are floats, though, so we turn the app
//! down by 100 dB ([`DUCK`]), out of earshot, and our copy up again by as much, which
//! loses nothing (`stemflow mute-test`, also run in CI).
//!
//! One thread records the app and keeps it turned down, one plays our mix, and rings
//! connect them to the shared code; resampling happens on its threads. COM objects stay
//! on the thread that made them.
//!
//! Windows remembers an app's volume, so if we're killed the app stays silent. Nothing
//! else sets a volume that low, so [`theirs`] recognises it: the next `live` puts it
//! right, and so does `stemflow restore`.

use super::resample::Rs;
use super::{Capture, Io, Playback};
use crate::model::SAMPLE_RATE;
use anyhow::{bail, ensure, Context, Result};
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use windows::Win32::Devices::FunctionDiscovery::PKEY_Device_FriendlyName;
use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Media::Audio::*;
use windows::Win32::Media::Multimedia::WAVE_FORMAT_IEEE_FLOAT;
use windows::Win32::System::Com::StructuredStorage::{
    PROPVARIANT, PROPVARIANT_0, PROPVARIANT_0_0, PROPVARIANT_0_0_0,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CoTaskMemFree, BLOB, CLSCTX_ALL, COINIT_MULTITHREADED,
    STGM_READ,
};
use windows::Win32::System::Console::{
    SetConsoleCtrlHandler, CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT,
};
use windows::Win32::System::Diagnostics::ToolHelp::{
    CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W, TH32CS_SNAPPROCESS,
};
use windows::Win32::System::Threading::AvSetMmThreadCharacteristicsW;
use windows::Win32::System::Variant::VT_BLOB;
use windows_core::{implement, w, Interface, Ref, BOOL, PWSTR};

pub mod mute_test;

/// How far the app is turned down while we play it: -100 dB.
const DUCK: f32 = 1e-5;

/// Closing the console window or shutting down ends the process as soon as the handlers
/// return, so give the app its sound back in one. (Call after `ctrlc::set_handler`: the
/// last handler added runs first.)
pub fn on_close() {
    unsafe extern "system" fn handler(event: u32) -> BOOL {
        if [CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT].contains(&event) {
            super::release();
        }
        false.into()
    }
    let _ = unsafe { SetConsoleCtrlHandler(Some(handler), true) };
}

/// Set up COM on this thread.
fn com() -> Result<()> {
    unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.ok()?;
    Ok(())
}

/// A string COM allocated for us.
unsafe fn take(s: PWSTR) -> String {
    let v = String::from_utf16_lossy(s.as_wide());
    CoTaskMemFree(Some(s.as_ptr() as *const _));
    v
}

struct Process {
    pid: u32,
    parent: u32,
    exe: String,
}

fn processes() -> Result<Vec<Process>> {
    let mut out = Vec::new();
    unsafe {
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)?;
        let mut e = PROCESSENTRY32W {
            dwSize: std::mem::size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default()
        };
        let mut more = Process32FirstW(snap, &mut e).is_ok();
        while more {
            let n = e.szExeFile.iter().position(|&c| c == 0);
            out.push(Process {
                pid: e.th32ProcessID,
                parent: e.th32ParentProcessID,
                exe: String::from_utf16_lossy(&e.szExeFile[..n.unwrap_or(e.szExeFile.len())]),
            });
            more = Process32NextW(snap, &mut e).is_ok();
        }
        let _ = CloseHandle(snap);
    }
    Ok(out)
}

/// The topmost process with `needle` (lower case) in its name at or above `pid`: Spotify
/// plays from a child of its main process, and may start another one any time.
fn root(ps: &[Process], pid: u32, needle: &str) -> Option<u32> {
    let find = |pid| {
        ps.iter()
            .find(|p| p.pid == pid && p.exe.to_lowercase().contains(needle))
    };
    let mut p = find(pid)?;
    // (ids get reused, so a parent chain can loop)
    for _ in 0..32 {
        match find(p.parent) {
            Some(up) if up.pid != p.pid => p = up,
            _ => break,
        }
    }
    Some(p.pid)
}

/// The volume the user gave an app whose mixer says `v`: more, if we left it turned down.
fn theirs(v: f32) -> f32 {
    if v > 0.0 && v <= 1.5 * DUCK {
        (v / DUCK).min(1.0)
    } else {
        v
    }
}

/// An app's entry in the volume mixer. Its volume goes back to the user's on drop.
struct Session {
    pid: u32,
    /// The main process of the app it belongs to (see [`root`]).
    app: u32,
    exe: String,
    id: String,
    playing: bool,
    volume: ISimpleAudioVolume,
    /// The user's volume and mute.
    was: (f32, bool),
}

impl Session {
    fn set(&self, volume: f32, mute: bool) -> Result<()> {
        unsafe {
            self.volume.SetMasterVolume(volume, std::ptr::null())?;
            self.volume.SetMute(mute, std::ptr::null())?;
        }
        Ok(())
    }

    /// Keep it turned down. True if it wasn't: it's new, or the user moved its volume,
    /// which then is the volume our copy plays at.
    fn duck(&mut self) -> Result<bool> {
        let v = unsafe { self.volume.GetMasterVolume()? };
        let want = self.was.0 * DUCK;
        if (v - want).abs() <= 0.01 * want {
            return Ok(false);
        }
        self.was.0 = theirs(v);
        unsafe {
            self.volume
                .SetMasterVolume(self.was.0 * DUCK, std::ptr::null())?;
        }
        Ok(v > 0.0)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // the mute is the user's to change while we run
        let mute = unsafe { self.volume.GetMute() }.map_or(self.was.1, |m| m.as_bool());
        if let Err(e) = self.set(self.was.0, mute) {
            eprintln!(
                "stemflow: couldn't restore {}'s volume ({e:#}); check the volume mixer",
                self.exe
            );
        }
    }
}

/// The mixer entries, on any output, of apps whose executable's name contains `needle`,
/// except those `held` already. Also the names of everything there.
fn sessions(needle: &str, held: &[Session]) -> Result<(Vec<Session>, Vec<String>)> {
    let needle = needle.to_lowercase();
    let ps = processes()?;
    let (mut out, mut names) = (Vec::new(), Vec::new());
    unsafe {
        let devices: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
        let outputs = devices.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE)?;
        for d in 0..outputs.GetCount()? {
            let manager: IAudioSessionManager2 = outputs.Item(d)?.Activate(CLSCTX_ALL, None)?;
            let list = manager.GetSessionEnumerator()?;
            for i in 0..list.GetCount()? {
                let s: IAudioSessionControl2 = list.GetSession(i)?.cast()?;
                let Ok(pid) = s.GetProcessId() else { continue };
                let Some(p) = ps.iter().find(|p| p.pid == pid) else {
                    continue;
                };
                names.push(p.exe.clone());
                let Some(app) = root(&ps, pid, &needle) else {
                    continue;
                };
                let state = s.GetState()?;
                let id = take(s.GetSessionInstanceIdentifier()?);
                if pid == std::process::id()
                    || state == AudioSessionStateExpired
                    || held.iter().any(|h| h.id == id)
                {
                    continue;
                }
                let volume: ISimpleAudioVolume = s.cast()?;
                let was = (
                    theirs(volume.GetMasterVolume()?),
                    volume.GetMute()?.as_bool(),
                );
                out.push(Session {
                    pid,
                    app,
                    exe: p.exe.clone(),
                    id,
                    playing: state == AudioSessionStateActive,
                    volume,
                    was,
                });
            }
        }
    }
    names.sort();
    names.dedup();
    Ok((out, names))
}

pub fn restore(grab: &str) -> Result<()> {
    com()?;
    let (found, names) = sessions(grab, &[])?;
    if found.is_empty() {
        bail!(
            "`{grab}` isn't in the volume mixer (start it first). There now: {}",
            names.join(", ")
        );
    }
    for s in &found {
        let now = unsafe { s.volume.GetMasterVolume()? };
        println!(
            "{}: volume {:.0}% (was {}%)",
            s.exe,
            100.0 * s.was.0,
            100.0 * now
        );
    }
    Ok(()) // dropping them sets it
}

fn stereo(rate: u32) -> WAVEFORMATEX {
    let frame = 2 * std::mem::size_of::<f32>();
    WAVEFORMATEX {
        wFormatTag: WAVE_FORMAT_IEEE_FLOAT as u16,
        nChannels: 2,
        nSamplesPerSec: rate,
        nAvgBytesPerSec: rate * frame as u32,
        nBlockAlign: frame as u16,
        wBitsPerSample: 32,
        cbSize: 0,
    }
}

/// `ms` in WASAPI's 100 ns units.
fn hns(ms: i64) -> i64 {
    ms * 10_000
}

/// Tells the thread that asked for the loopback client that it's ready.
#[implement(IActivateAudioInterfaceCompletionHandler)]
struct Ready(mpsc::Sender<()>);

impl IActivateAudioInterfaceCompletionHandler_Impl for Ready_Impl {
    fn ActivateCompleted(
        &self,
        _op: Ref<IActivateAudioInterfaceAsyncOperation>,
    ) -> windows_core::Result<()> {
        let _ = self.0.send(());
        Ok(())
    }
}

/// Records what a process and its children play, on whichever outputs, in stereo.
struct Loopback {
    client: IAudioClient,
    capture: IAudioCaptureClient,
}

impl Loopback {
    fn start(pid: u32, rate: u32) -> Result<Self> {
        let mut params = AUDIOCLIENT_ACTIVATION_PARAMS {
            ActivationType: AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK,
            Anonymous: AUDIOCLIENT_ACTIVATION_PARAMS_0 {
                ProcessLoopbackParams: AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS {
                    TargetProcessId: pid,
                    ProcessLoopbackMode: PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE,
                },
            },
        };
        // The blob is `params`, on our stack: never let the variant free it.
        let arg = ManuallyDrop::new(PROPVARIANT {
            Anonymous: PROPVARIANT_0 {
                Anonymous: ManuallyDrop::new(PROPVARIANT_0_0 {
                    vt: VT_BLOB,
                    Anonymous: PROPVARIANT_0_0_0 {
                        blob: BLOB {
                            cbSize: std::mem::size_of_val(&params) as u32,
                            pBlobData: (&raw mut params).cast(),
                        },
                    },
                    ..Default::default()
                }),
            },
        });
        let (tx, rx) = mpsc::channel();
        let ready: IActivateAudioInterfaceCompletionHandler = Ready(tx).into();
        unsafe {
            let op = ActivateAudioInterfaceAsync(
                VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
                &IAudioClient::IID,
                Some(&*arg),
                &ready,
            )
            .context("process loopback (needs Windows 10 2004 or later)")?;
            rx.recv_timeout(Duration::from_secs(10))
                .context("Windows never opened the process loopback")?;
            let mut hr = windows_core::HRESULT(0);
            let mut unknown = None;
            op.GetActivateResult(&mut hr, &mut unknown)?;
            hr.ok()
                .context("process loopback (needs Windows 10 2004 or later)")?;
            let client: IAudioClient = unknown.context("no loopback client")?.cast()?;
            client
                .Initialize(
                    AUDCLNT_SHAREMODE_SHARED,
                    AUDCLNT_STREAMFLAGS_LOOPBACK
                        | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                        | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                    hns(200),
                    0,
                    &stereo(rate),
                    // (The mixer's volume for stemflow applies to this recording as well
                    // as to our output, so turning stemflow down there counts twice. A
                    // session of its own for this stream didn't change that.)
                    None,
                )
                .context("opening the loopback")?;
            let capture: IAudioCaptureClient = client.GetService()?;
            client.Start()?;
            Ok(Self { client, capture })
        }
    }

    /// Everything recorded since the last call, a packet (about 10 ms) at a time.
    fn read(&self, mut each: impl FnMut(&mut [f32])) -> Result<()> {
        let mut x = Vec::new();
        unsafe {
            while self.capture.GetNextPacketSize()? > 0 {
                let (mut data, mut frames, mut flags) = (std::ptr::null_mut(), 0, 0);
                self.capture
                    .GetBuffer(&mut data, &mut frames, &mut flags, None, None)?;
                let n = 2 * frames as usize;
                x.clear();
                if flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0 || data.is_null() {
                    x.resize(n, 0.0);
                } else {
                    x.extend_from_slice(std::slice::from_raw_parts(data.cast(), n));
                }
                self.capture.ReleaseBuffer(frames)?;
                each(&mut x);
            }
        }
        Ok(())
    }
}

impl Drop for Loopback {
    fn drop(&mut self) {
        let _ = unsafe { self.client.Stop() };
    }
}

/// Turn a packet of the ducked app up again. A packet from while it wasn't ducked would
/// come out 100 dB too loud, so those are never boosted: `settling` is just after a
/// volume change (silence, as we can't tell which packets are which), and anything
/// louder than a ducked app can be stays as it is.
fn boost(x: &mut [f32], settling: bool) {
    if settling {
        x.fill(0.0);
    } else if x.iter().all(|v| v.abs() < 8.0 * DUCK) {
        x.iter_mut().for_each(|v| *v = (*v / DUCK).clamp(-1.0, 1.0));
    }
}

/// How long recorded audio may still be from before a volume change.
const SETTLE: Duration = Duration::from_millis(100);

/// Counters the audio threads leave for `regrab`.
#[derive(Default)]
struct Stats {
    /// Captured frames dropped because the reader fell 2 s behind.
    dropped: AtomicU64,
    /// Times the output had too little to play after playback had started.
    underruns: AtomicU64,
}

/// The app being recorded.
struct App {
    /// Its main process: we record that one's whole tree.
    pid: u32,
    held: Vec<Session>,
    /// None while it's being reopened.
    loopback: Option<Loopback>,
    /// When we last changed its volume.
    changed: Instant,
}

impl App {
    /// The app `needle` names, turned down and being recorded, if it's in the mixer.
    fn find(needle: &str, rate: u32) -> Result<Option<App>> {
        let (mut found, _) = sessions(needle, &[])?;
        let Some(pid) = found
            .iter()
            .find(|s| s.playing)
            .or(found.first())
            .map(|s| s.app)
        else {
            return Ok(None);
        };
        // Recording our own ancestor would record us too, and howl.
        let ps = processes()?;
        let mut up = std::process::id();
        for _ in 0..32 {
            ensure!(
                up != pid,
                "`{needle}` is running stemflow, so it can't also be the app to capture"
            );
            match ps.iter().find(|p| p.pid == up) {
                Some(p) => up = p.parent,
                None => break,
            }
        }
        found.retain(|s| s.app == pid);
        let mut app = App {
            pid,
            held: found,
            loopback: None,
            changed: Instant::now(),
        };
        app.duck()?;
        app.loopback = Some(Loopback::start(pid, rate)?);
        Ok(Some(app))
    }

    fn duck(&mut self) -> Result<()> {
        for s in &mut self.held {
            if s.duck()? {
                self.changed = Instant::now();
            }
        }
        Ok(())
    }

    /// Turn down what it opened since. False once it has quit.
    fn follow(&mut self, needle: &str) -> Result<bool> {
        let ps = processes()?;
        if !ps.iter().any(|p| p.pid == self.pid) {
            return Ok(false);
        }
        let (new, _) = sessions(needle, &self.held)?;
        self.held
            .extend(new.into_iter().filter(|s| s.app == self.pid));
        self.duck()?;
        Ok(true)
    }

    fn describe(&self) -> String {
        let name = self.held.first().map_or("app", |s| &s.exe);
        format!("{name} [{}]", self.pid)
    }
}

/// Lets the capture thread be stopped, and waited for while it restores the volume.
#[derive(Default)]
struct Stop {
    asked: AtomicBool,
    done: Mutex<bool>,
    cv: Condvar,
}

impl Stop {
    fn stop(&self) {
        self.asked.store(true, Ordering::SeqCst);
        let done = self.done.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self
            .cv
            .wait_timeout_while(done, Duration::from_secs(2), |d| !*d);
    }
    fn stopped(&self) {
        *self.done.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.cv.notify_all();
    }
}

/// Record the app until asked to stop. `ready` hears its name once, when it's found.
fn capture_loop(
    needle: &str,
    rate: u32,
    mut tx: rtrb::Producer<f32>,
    ready: mpsc::Sender<Result<String>>,
    stop: &Stop,
    stats: &Stats,
) -> Result<()> {
    com()?;
    let asked = || stop.asked.load(Ordering::SeqCst);
    let mut waiting = false;
    let mut app = loop {
        if asked() {
            return Ok(());
        }
        if let Some(a) = App::find(needle, rate)? {
            break Some(a);
        }
        if !waiting {
            waiting = true;
            eprintln!("stemflow: waiting for `{needle}` to open audio (start it, or press play)");
        }
        std::thread::sleep(Duration::from_millis(500));
    };
    let _ = ready.send(Ok(app.as_ref().unwrap().describe()));
    let mut looked = Instant::now();
    let mut last_error = String::new();
    while !asked() {
        std::thread::sleep(Duration::from_millis(10));
        // Look for new mixer entries, or for the app itself once it has quit.
        let look = looked.elapsed() > Duration::from_millis(500);
        if look {
            looked = Instant::now();
        }
        let r = (|| -> Result<()> {
            let Some(a) = &mut app else {
                if look {
                    app = App::find(needle, rate)?;
                    if let Some(a) = &app {
                        eprintln!("stemflow: now recording {}", a.describe());
                    }
                }
                return Ok(());
            };
            if look && !a.follow(needle)? {
                app = None;
                return Ok(());
            }
            if a.loopback.is_none() && look {
                a.loopback = Some(Loopback::start(a.pid, rate)?);
            }
            a.duck()?;
            let settling = a.changed.elapsed() < SETTLE;
            if let Some(l) = &a.loopback {
                let r = l.read(|x| {
                    boost(x, settling);
                    if tx.slots() < x.len() {
                        stats
                            .dropped
                            .fetch_add(x.len() as u64 / 2, Ordering::Relaxed);
                    } else if let Ok(c) = tx.write_chunk_uninit(x.len()) {
                        c.fill_from_iter(x.iter().copied());
                    }
                });
                if r.is_err() {
                    a.loopback = None;
                }
                r?;
            }
            Ok(())
        })();
        // Carry on: an output being unplugged fails some calls for a moment.
        if let Err(e) = r {
            let e = format!("{e:#}");
            if e != last_error {
                eprintln!("stemflow: recording `{needle}`: {e}");
                last_error = e;
            }
        }
    }
    Ok(()) // dropping `app` turns it up again
}

fn device_name(d: &IMMDevice) -> String {
    unsafe {
        d.OpenPropertyStore(STGM_READ)
            .and_then(|s| s.GetValue(&PKEY_Device_FriendlyName))
            .map(|v| v.to_string())
            .unwrap_or_default()
    }
}

/// The default output, or the one whose id is `want` or whose name contains it.
fn output_device(want: Option<&str>) -> Result<IMMDevice> {
    unsafe {
        let devices: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
        let Some(want) = want else {
            return devices
                .GetDefaultAudioEndpoint(eRender, eConsole)
                .context("Windows has no audio output");
        };
        let list = devices.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE)?;
        let mut names = Vec::new();
        for i in 0..list.GetCount()? {
            let d = list.Item(i)?;
            let name = device_name(&d);
            if take(d.GetId()?) == want || name.to_lowercase().contains(&want.to_lowercase()) {
                return Ok(d);
            }
            names.push(name);
        }
        bail!("no output device `{want}`; there are: {}", names.join(", "))
    }
}

/// The rate Windows mixes at on a device.
fn mix_rate(d: &IMMDevice) -> Result<u32> {
    unsafe {
        let c: IAudioClient = d.Activate(CLSCTX_ALL, None)?;
        let f = c.GetMixFormat()?;
        let rate = (*f).nSamplesPerSec;
        CoTaskMemFree(Some(f as *const _));
        Ok(rate)
    }
}

/// How much we keep queued in the device; the rest of `play_frames` waits in our ring.
const DEVICE_MS: u32 = 40;

/// How much has to wait in our ring before playback starts, or starts again. (The ring
/// holds 60 ms.)
const PRIME_MS: u32 = 40;

struct Output {
    device: IMMDevice,
    id: String,
    client: IAudioClient,
    render: IAudioRenderClient,
    /// The device buffer's size, frames.
    size: u32,
}

impl Output {
    fn open(want: Option<&str>, rate: u32) -> Result<Self> {
        let d = output_device(want)?;
        unsafe {
            let id = take(d.GetId()?);
            let client: IAudioClient = d.Activate(CLSCTX_ALL, None)?;
            // Windows converts if the device runs at another rate (after a switch).
            client
                .Initialize(
                    AUDCLNT_SHAREMODE_SHARED,
                    AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
                    hns(DEVICE_MS as i64),
                    0,
                    &stereo(rate),
                    None,
                )
                .context("opening the output")?;
            let size = client.GetBufferSize()?;
            let render: IAudioRenderClient = client.GetService()?;
            client.Start()?;
            Ok(Self {
                device: d,
                id,
                client,
                render,
                size,
            })
        }
    }

    /// The device is gone (headphones disconnected), not just no longer the default.
    fn gone(&self) -> bool {
        !unsafe { self.device.GetState() }.is_ok_and(|s| s == DEVICE_STATE_ACTIVE)
    }

    /// Top the device up from `rx`, with silence if it has fewer than `least` frames.
    fn fill(&self, rx: &mut rtrb::Consumer<f32>, rate: u32, least: usize) -> Result<Fill> {
        unsafe {
            let queued = self.client.GetCurrentPadding()?;
            let want = self
                .size
                .min(rate * DEVICE_MS / 1000)
                .saturating_sub(queued);
            if want == 0 {
                return Ok(Fill::Full);
            }
            let have = match rx.slots() / 2 {
                n if n < least => 0,
                n => n.min(want as usize),
            };
            // A little short isn't dry: the rest of the queue is still to play.
            if have == 0 && queued > rate / 100 {
                return Ok(Fill::Full);
            }
            let n = if have == 0 { want } else { have as u32 };
            let p = self.render.GetBuffer(n)? as *mut f32;
            let out = std::slice::from_raw_parts_mut(p, 2 * n as usize);
            if have == 0 {
                out.fill(0.0);
            } else {
                let c = rx.read_chunk(2 * have)?;
                let (a, b) = c.as_slices();
                out[..a.len()].copy_from_slice(a);
                out[a.len()..].copy_from_slice(b);
                c.commit_all();
            }
            self.render.ReleaseBuffer(n, 0)?;
            Ok(if have == 0 { Fill::Dry } else { Fill::Some })
        }
    }
}

enum Fill {
    Full,
    Some,
    Dry,
}

impl Drop for Output {
    fn drop(&mut self) {
        let _ = unsafe { self.client.Stop() };
    }
}

/// Tell `live` that the output went away, and leave what was queued for it unplayed.
fn lost(rx: &mut rtrb::Consumer<f32>) {
    super::OUTPUTS_GONE.fetch_add(1, Ordering::Relaxed);
    if let Ok(c) = rx.read_chunk(rx.slots()) {
        c.commit_all();
    }
}

/// Play the ring for as long as its other end lives, on the default output wherever that
/// moves (headphones plugged in), or on the one asked for.
fn play_loop(want: Option<String>, rate: u32, mut rx: rtrb::Consumer<f32>, stats: &Stats) {
    if com().is_err() {
        return;
    }
    let mut task = 0;
    let _ = unsafe { AvSetMmThreadCharacteristicsW(w!("Audio"), &mut task) };
    let mut out: Option<Output> = None;
    let mut looked = Instant::now();
    let (mut playing, mut told) = (false, false);
    while !rx.is_abandoned() {
        let Some(o) = &out else {
            match Output::open(want.as_deref(), rate) {
                Ok(o) => {
                    out = Some(o);
                    told = false;
                }
                Err(e) => {
                    if !told {
                        told = true;
                        eprintln!("stemflow: no output ({e:#}); trying again until there is one");
                    }
                    std::thread::sleep(Duration::from_millis(500));
                }
            }
            continue;
        };
        // After running dry, wait for a little in hand, or every late block is a gap.
        let least = if playing {
            1
        } else {
            (rate * PRIME_MS / 1000) as usize
        };
        match o.fill(&mut rx, rate, least) {
            Ok(Fill::Some) => playing = true,
            Ok(Fill::Dry) if playing => {
                playing = false;
                stats.underruns.fetch_add(1, Ordering::Relaxed);
            }
            Ok(_) => {}
            Err(_) => {
                // the device went away, or changed how it runs
                if o.gone() {
                    lost(&mut rx);
                }
                out = None;
                continue;
            }
        }
        if want.is_none() && looked.elapsed() > Duration::from_secs(1) {
            looked = Instant::now();
            let now = output_device(None).and_then(|d| Ok(unsafe { take(d.GetId()?) }));
            if now.is_ok_and(|id| id != o.id) {
                if o.gone() {
                    lost(&mut rx);
                }
                out = None;
                continue;
            }
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

struct Cap {
    rx: rtrb::Consumer<f32>,
    rs: Option<Rs>,
    /// Frames per read at the device rate (20 ms).
    chunk: usize,
}

impl Capture for Cap {
    /// Returns an empty buffer after 100 ms without audio, so callers keep their own
    /// timers going.
    fn read(&mut self) -> Result<Vec<f32>> {
        let t = Instant::now();
        loop {
            while self.rx.slots() < 2 * self.chunk {
                ensure!(!self.rx.is_abandoned(), "the recording stopped");
                if t.elapsed() > Duration::from_millis(100) {
                    return Ok(Vec::new());
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            let c = self.rx.read_chunk(2 * self.chunk)?;
            let (a, b) = c.as_slices();
            let v = [a, b].concat();
            c.commit_all();
            let v = match &mut self.rs {
                Some(rs) => rs.push(&v)?,
                None => v,
            };
            if !v.is_empty() {
                return Ok(v);
            }
        }
    }
}

struct Play {
    tx: rtrb::Producer<f32>,
    rs: Option<Rs>,
}

impl Playback for Play {
    fn write(&mut self, x: &[f32]) -> Result<()> {
        let y = match &mut self.rs {
            Some(rs) => rs.push(x)?,
            None => x.to_vec(),
        };
        let mut off = 0;
        while off < y.len() {
            ensure!(!self.tx.is_abandoned(), "the output stopped");
            let n = self.tx.slots().min(y.len() - off) & !1;
            if n == 0 {
                std::thread::sleep(Duration::from_millis(2));
                continue;
            }
            let c = self.tx.write_chunk_uninit(n)?;
            off += c.fill_from_iter(y[off..off + n].iter().copied());
        }
        Ok(())
    }
}

pub fn open(grab: &str, output: Option<String>, _name: &str, play_frames: usize) -> Result<Io> {
    com()?;
    let device = output_device(output.as_deref())?;
    let rate = mix_rate(&device)?;
    let stats = Arc::new(Stats::default());

    let (cap_tx, cap_rx) = rtrb::RingBuffer::<f32>::new(2 * 2 * rate as usize); // 2 s
    let stop = Arc::new(Stop::default());
    let (ready_tx, ready_rx) = mpsc::channel();
    {
        let (needle, stop, stats) = (grab.to_string(), stop.clone(), stats.clone());
        std::thread::Builder::new()
            .name("capture".into())
            .spawn(move || {
                let tell = ready_tx.clone();
                let r = capture_loop(&needle, rate, cap_tx, ready_tx, &stop, &stats);
                stop.stopped();
                if let Err(e) = r {
                    let _ = tell.send(Err(e));
                }
            })?;
    }
    let route = ready_rx.recv().context("the recording stopped")??;

    let frames = (play_frames as u64 * rate as u64 / SAMPLE_RATE as u64) as usize;
    let ring = frames.saturating_sub((rate * DEVICE_MS / 1000) as usize);
    let (play_tx, play_rx) = rtrb::RingBuffer::<f32>::new(2 * ring.max(rate as usize / 50));
    {
        let stats = stats.clone();
        std::thread::Builder::new()
            .name("playback".into())
            .spawn(move || play_loop(output, rate, play_rx, &stats))?;
    }

    let total = stats.clone();
    let (mut dropped, mut under) = (0u64, 0u64);
    let regrab = move || {
        let d = stats.dropped.load(Ordering::Relaxed);
        if d > dropped {
            eprintln!(
                "warning: dropped {} captured frames (reader fell behind)",
                d - dropped
            );
            dropped = d;
        }
        let u = stats.underruns.load(Ordering::Relaxed);
        if u > under + 10 {
            eprintln!("warning: {} output underruns", u - under);
            under = u;
        }
    };

    Ok(Io {
        capture: Box::new(Cap {
            rx: cap_rx,
            rs: Rs::new(rate, SAMPLE_RATE)?,
            chunk: rate as usize / 50,
        }),
        playback: Box::new(Play {
            tx: play_tx,
            rs: Rs::new(SAMPLE_RATE, rate)?,
        }),
        regrab: Box::new(regrab),
        cleanup: Box::new(move || {
            stop.stop();
            // the warnings leave out a few
            let u = total.underruns.load(Ordering::Relaxed);
            if u > 0 {
                eprintln!("stemflow: the output ran dry {u} time(s)");
            }
        }),
        route: format!("recording {route}"),
        output: format!("{} ({rate} Hz)", device_name(&device)),
        hint: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_main_process() {
        let p = |pid, parent, exe: &str| Process {
            pid,
            parent,
            exe: exe.into(),
        };
        let ps = [
            p(1, 0, "explorer.exe"),
            p(10, 1, "Spotify.exe"),
            p(11, 10, "Spotify.exe"),
            p(12, 11, "Spotify.exe"),
            // a reused id: its own grandparent
            p(20, 21, "loop.exe"),
            p(21, 20, "loop.exe"),
        ];
        assert_eq!(root(&ps, 12, "spotify"), Some(10));
        assert_eq!(root(&ps, 10, "spotify"), Some(10));
        assert_eq!(root(&ps, 1, "spotify"), None);
        assert!(root(&ps, 20, "loop").is_some());
    }

    #[test]
    fn recognises_a_volume_we_left() {
        assert_eq!(theirs(0.4), 0.4);
        assert_eq!(theirs(0.0), 0.0);
        assert_eq!(theirs(DUCK), 1.0);
        assert!((theirs(0.4 * DUCK) - 0.4).abs() < 1e-6);
    }

    #[test]
    fn boosts_only_a_ducked_app() {
        let mut x = [0.5 * DUCK, -0.25 * DUCK];
        boost(&mut x, false);
        assert!((x[0] - 0.5).abs() < 1e-6 && (x[1] + 0.25).abs() < 1e-6);
        // not turned down (yet): left alone, not made 100 dB louder
        let mut x = [0.3, 1e-6];
        boost(&mut x, false);
        assert_eq!(x, [0.3, 1e-6]);
        let mut x = [1e-6, 1e-6];
        boost(&mut x, true);
        assert_eq!(x, [0.0, 0.0]);
    }
}
