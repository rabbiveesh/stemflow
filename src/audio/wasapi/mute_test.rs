//! `stemflow mute-test`: what process loopback hears of an app that's muted or turned
//! down in the volume mixer, which `super` depends on.

use super::{com, sessions, Loopback, Session, DUCK};
use crate::model::SAMPLE_RATE;
use anyhow::{bail, ensure, Result};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// RMS level in dBFS; silence is -200.
fn rms_db(x: &[f32]) -> f32 {
    let p = x.iter().map(|v| (v * v) as f64).sum::<f64>() / x.len().max(1) as f64;
    (10.0 * p.max(1e-20).log10()) as f32
}

/// Below this the recording counts as silent.
const SILENT_DB: f32 = -90.0;

/// How many different sample values there are: turning an app down and up again costs
/// quality if its samples were rounded to 16 bits on the way, which leaves only a few.
fn distinct(x: &[f32]) -> usize {
    let mut v: Vec<u32> = x.iter().map(|v| v.to_bits()).collect();
    v.sort_unstable();
    v.dedup();
    v.len()
}

/// One state's recording, with its volume undone.
struct Take {
    db: f32,
    distinct: usize,
}

/// What the recordings mean for live mode: normal, muted, and turned down to [`DUCK`].
fn verdict(normal: &Take, muted: &Take, faint: &Take) -> &'static str {
    // music moves a lot from one recording to the next, so only a big change counts
    let heard = |t: &Take| t.db > SILENT_DB && (t.db - normal.db).abs() < 20.0;
    if heard(muted) {
        "MUTE WORKS: a muted app is still recorded, so live mode can just mute it"
    } else if heard(faint) && faint.distinct > normal.distinct / 4 {
        "TURNING DOWN WORKS: muting silences the recording, but an app turned down until it can't \
         be heard is still recorded whole"
    } else {
        "NEITHER WORKS: the recording goes quiet with the app, so live mode has to move it to \
         another output"
    }
}

static STOP: AtomicBool = AtomicBool::new(false);

pub fn run(grab: &str, seconds: f32, save: Option<&Path>) -> Result<()> {
    ensure!(seconds > 0.0, "--seconds must be more than 0");
    // Ctrl-C only raises a flag: this thread puts the app's volume back on its way out.
    ctrlc::set_handler(|| STOP.store(true, Ordering::SeqCst))?;
    com()?;
    let (found, names) = sessions(grab, &[])?;
    let Some(first) = found.iter().find(|s| s.playing) else {
        bail!(
            "`{grab}` isn't playing anything. In the volume mixer now: {}",
            names.join(", ")
        );
    };
    println!("recording {} (process {})", first.exe, first.pid);
    let app: Vec<&Session> = found.iter().filter(|s| s.app == first.app).collect();
    let loopback = Loopback::start(first.app, SAMPLE_RATE)?;
    // `volume` is a share of the app's own setting, so nothing gets louder than it was
    let record = |what: &str, volume: f32, mute: bool| -> Result<Take> {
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
            loopback.read(|p| x.extend_from_slice(p))?;
            if !settled && Instant::now() >= settle {
                x.clear();
                settled = true;
            }
        }
        // undo the volume (nothing comes back from 0)
        if volume > 0.0 {
            x.iter_mut().for_each(|v| *v /= volume);
        }
        if let Some(dir) = save {
            let spec = hound::WavSpec {
                channels: 2,
                sample_rate: SAMPLE_RATE,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            };
            let name = format!("{}.wav", what.replace(' ', "-"));
            let mut w = hound::WavWriter::create(dir.join(name), spec)?;
            x.iter().try_for_each(|&v| w.write_sample(v))?;
            w.finalize()?;
        }
        let db = rms_db(&x);
        let distinct = distinct(&x);
        let secs = x.len() as f32 / 2.0 / SAMPLE_RATE as f32;
        let level = if db > SILENT_DB {
            format!("{db:6.1} dBFS")
        } else {
            "silence".into()
        };
        println!("  {what:<16} {level:>11}  ({secs:.1} s recorded, {distinct} sample values)");
        Ok(Take { db, distinct })
    };
    println!("levels with the volume change undone:");
    let normal = record("playing", 1.0, false)?;
    let muted = record("muted", 1.0, true)?;
    record("volume 0", 0.0, false)?;
    record("volume -60 dB", 1e-3, false)?;
    let faint = record("volume -100 dB", DUCK, false)?;
    let again = record("playing again", 1.0, false)?;
    if normal.db.min(again.db) <= SILENT_DB {
        bail!(
            "no verdict: nothing was recorded while `{grab}` played normally (is it turned down \
             to 0 in the volume mixer?)"
        );
    }
    println!("{}", verdict(&normal, &muted, &faint));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdicts() {
        let t = |db, distinct| Take { db, distinct };
        let (normal, silent) = (t(-20.0, 20_000), t(-200.0, 1));
        assert!(verdict(&normal, &t(-22.0, 20_000), &silent).starts_with("MUTE WORKS"));
        assert!(verdict(&normal, &silent, &t(-18.0, 19_000)).starts_with("TURNING DOWN WORKS"));
        assert!(verdict(&normal, &silent, &silent).starts_with("NEITHER WORKS"));
        // rounded on the way: it's there, but in tatters
        assert!(verdict(&normal, &silent, &t(-18.0, 5)).starts_with("NEITHER WORKS"));
    }

    #[test]
    fn sample_values() {
        assert_eq!(distinct(&[0.1, 0.2, 0.1, -0.1]), 3);
        assert_eq!(distinct(&[]), 0);
    }

    #[test]
    fn levels() {
        assert!((rms_db(&[0.1; 100]) + 20.0).abs() < 1e-3);
        assert!(rms_db(&[0.0; 100]) < SILENT_DB && rms_db(&[]) < SILENT_DB);
    }
}
