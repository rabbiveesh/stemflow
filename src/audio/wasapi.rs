//! Windows audio through WASAPI. So far only the first question of the port, as the
//! `mute-test` command: can process loopback (which records one app's output, Windows 10
//! 2004+) still hear an app whose entry in the volume mixer is muted or turned down?
//! Microsoft doesn't say, and it decides how live mode takes the original off the
//! speakers: muting its audio session, or moving it to another output.

use super::Io;
use crate::model::SAMPLE_RATE;
use anyhow::{bail, ensure, Context, Result};
use std::mem::ManuallyDrop;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};
use windows::Win32::Foundation::CloseHandle;
use windows::Win32::Media::Audio::*;
use windows::Win32::Media::Multimedia::WAVE_FORMAT_IEEE_FLOAT;
use windows::Win32::System::Com::StructuredStorage::{
    PROPVARIANT, PROPVARIANT_0, PROPVARIANT_0_0, PROPVARIANT_0_0_0,
};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, BLOB, CLSCTX_ALL, COINIT_MULTITHREADED,
};
use windows::Win32::System::Threading::{
    OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
};
use windows::Win32::System::Variant::VT_BLOB;
use windows_core::{implement, Interface, Ref, PWSTR};

pub fn open(_grab: &str, _output: Option<String>, _name: &str, _play_frames: usize) -> Result<Io> {
    bail!("live audio isn't there on Windows yet; `stemflow mute-test` checks what it needs")
}

fn exe_name(pid: u32) -> Option<String> {
    let mut buf = [0u16; 1024];
    let mut n = buf.len() as u32;
    unsafe {
        let p = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid).ok()?;
        let r = QueryFullProcessImageNameW(p, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut n);
        let _ = CloseHandle(p);
        r.ok()?;
    }
    let path = String::from_utf16_lossy(&buf[..n as usize]);
    Some(Path::new(&path).file_name()?.to_string_lossy().into_owned())
}

/// An app's entry in the volume mixer.
struct Session {
    pid: u32,
    exe: String,
    volume: ISimpleAudioVolume,
    /// Its volume and mute as we found them.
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
}

/// Windows remembers an app's mixer settings, so a test that stops half way must not
/// leave it muted.
impl Drop for Session {
    fn drop(&mut self) {
        if let Err(e) = self.set(self.was.0, self.was.1) {
            eprintln!(
                "stemflow: couldn't restore {}'s volume ({e:#}); check the volume mixer",
                self.exe
            );
        }
    }
}

/// The sessions playing now, on any output, whose executable's name contains `needle`.
/// Also the names of everything that has a session, for when none does.
fn sessions(needle: &str) -> Result<(Vec<Session>, Vec<String>)> {
    let needle = needle.to_lowercase();
    let (mut out, mut names) = (Vec::new(), Vec::new());
    unsafe {
        let devices: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
        let outputs = devices.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE)?;
        ensure!(outputs.GetCount()? > 0, "Windows has no audio output");
        for d in 0..outputs.GetCount()? {
            let manager: IAudioSessionManager2 = outputs.Item(d)?.Activate(CLSCTX_ALL, None)?;
            let list = manager.GetSessionEnumerator()?;
            for i in 0..list.GetCount()? {
                let s: IAudioSessionControl2 = list.GetSession(i)?.cast()?;
                let Ok(pid) = s.GetProcessId() else { continue };
                let Some(exe) = exe_name(pid) else { continue };
                if exe.to_lowercase().contains(&needle)
                    && pid != std::process::id()
                    && s.GetState()? == AudioSessionStateActive
                {
                    let volume: ISimpleAudioVolume = s.cast()?;
                    let was = (volume.GetMasterVolume()?, volume.GetMute()?.as_bool());
                    out.push(Session {
                        pid,
                        exe: exe.clone(),
                        volume,
                        was,
                    });
                }
                names.push(exe);
            }
        }
    }
    names.sort();
    names.dedup();
    Ok((out, names))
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

/// Records what a process and its children play, on whichever outputs, as 44.1 kHz stereo.
struct Loopback {
    client: IAudioClient,
    capture: IAudioCaptureClient,
}

impl Loopback {
    fn start(pid: u32) -> Result<Self> {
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
        let frame = 2 * std::mem::size_of::<f32>();
        let format = WAVEFORMATEX {
            wFormatTag: WAVE_FORMAT_IEEE_FLOAT as u16,
            nChannels: 2,
            nSamplesPerSec: SAMPLE_RATE,
            nAvgBytesPerSec: SAMPLE_RATE * frame as u32,
            nBlockAlign: frame as u16,
            wBitsPerSample: 32,
            cbSize: 0,
        };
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
                    2_000_000, // 200 ms, in 100 ns units
                    0,
                    &format,
                    None,
                )
                .context("opening the loopback")?;
            let capture: IAudioCaptureClient = client.GetService()?;
            client.Start()?;
            Ok(Self { client, capture })
        }
    }

    /// Everything recorded since the last call, interleaved.
    fn read(&self, out: &mut Vec<f32>) -> Result<()> {
        unsafe {
            while self.capture.GetNextPacketSize()? > 0 {
                let (mut data, mut frames, mut flags) = (std::ptr::null_mut(), 0, 0);
                self.capture
                    .GetBuffer(&mut data, &mut frames, &mut flags, None, None)?;
                let n = 2 * frames as usize;
                if flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0 || data.is_null() {
                    out.resize(out.len() + n, 0.0);
                } else {
                    out.extend_from_slice(std::slice::from_raw_parts(data.cast(), n));
                }
                self.capture.ReleaseBuffer(frames)?;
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

/// RMS level in dBFS; silence is -200.
fn rms_db(x: &[f32]) -> f32 {
    let p = x.iter().map(|v| (v * v) as f64).sum::<f64>() / x.len().max(1) as f64;
    (10.0 * p.max(1e-20).log10()) as f32
}

/// Below this the recording counts as silent.
const SILENT_DB: f32 = -90.0;

/// What the recorded levels mean for live mode: normal, muted, and at volume zero.
fn verdict(normal: f32, muted: f32, zero: f32) -> &'static str {
    // music moves a lot from one recording to the next, so only a big drop counts
    let heard = |db: f32| db > SILENT_DB && db > normal - 20.0;
    match (heard(muted), heard(zero)) {
        (true, _) => "MUTE WORKS: a muted app is still recorded, so live mode can just mute it",
        (false, true) => {
            "VOLUME ZERO WORKS: muting silences the recording, but turning the app down to 0 doesn't"
        }
        (false, false) => {
            "NEITHER WORKS: the recording goes quiet with the app, so live mode has to move it to \
             another output"
        }
    }
}

static STOP: AtomicBool = AtomicBool::new(false);

pub fn mute_test(grab: &str, seconds: f32) -> Result<()> {
    ensure!(seconds > 0.0, "--seconds must be more than 0");
    // Ctrl-C only raises a flag: this thread puts the app's volume back on its way out.
    ctrlc::set_handler(|| STOP.store(true, Ordering::SeqCst))?;
    unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.ok()?;
    let (found, names) = sessions(grab)?;
    let Some(first) = found.first() else {
        bail!(
            "`{grab}` isn't playing anything. In the volume mixer now: {}",
            names.join(", ")
        );
    };
    println!("recording {} (process {})", first.exe, first.pid);
    let pid = first.pid;
    let app: Vec<&Session> = found.iter().filter(|s| s.pid == pid).collect();
    let loopback = Loopback::start(pid)?;
    // `volume` is a share of the app's own setting, so nothing gets louder than it was
    let record = |what: &str, volume: f32, mute: bool| -> Result<f32> {
        for s in &app {
            s.set(volume * s.was.0, mute)?;
        }
        let mut x = Vec::new();
        // let the change through, and drop what was recorded before it
        let settle = Instant::now() + Duration::from_millis(500);
        let mut settled = false;
        let end = settle + Duration::from_secs_f32(seconds);
        while Instant::now() < end {
            ensure!(!STOP.load(Ordering::SeqCst), "stopped");
            std::thread::sleep(Duration::from_millis(10));
            loopback.read(&mut x)?;
            if !settled && Instant::now() >= settle {
                x.clear();
                settled = true;
            }
        }
        let db = rms_db(&x);
        let secs = x.len() as f32 / 2.0 / SAMPLE_RATE as f32;
        let level = if db > SILENT_DB {
            format!("{db:6.1} dBFS")
        } else {
            "silence".into()
        };
        println!("  {what:<16} {level}  ({secs:.1} s recorded)");
        Ok(db)
    };
    let normal = record("playing", 1.0, false)?;
    let muted = record("muted", 1.0, true)?;
    let zero = record("volume 0", 0.0, false)?;
    record("volume 10%", 0.1, false)?;
    let again = record("playing again", 1.0, false)?;
    if normal.min(again) <= SILENT_DB {
        bail!("no verdict: nothing was recorded while `{grab}` played normally (is it turned down to 0 in the volume mixer?)");
    }
    println!("{}", verdict(normal.min(again), muted, zero));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdicts() {
        assert!(verdict(-20.0, -22.0, -200.0).starts_with("MUTE WORKS"));
        assert!(verdict(-20.0, -200.0, -18.0).starts_with("VOLUME ZERO WORKS"));
        assert!(verdict(-20.0, -200.0, -200.0).starts_with("NEITHER WORKS"));
        // a quiet leftover isn't the app
        assert!(verdict(-20.0, -70.0, -80.0).starts_with("NEITHER WORKS"));
    }

    #[test]
    fn levels() {
        assert!((rms_db(&[0.1; 100]) + 20.0).abs() < 1e-3);
        assert!(rms_db(&[0.0; 100]) < SILENT_DB && rms_db(&[]) < SILENT_DB);
    }
}
