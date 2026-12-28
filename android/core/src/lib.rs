//! JNI surface of stemflow for the Android app (`org.stemflow.app.Native`).
//!
//! The separator (LiteRT on the GPU), STFT and sliding-window streaming are the same
//! code the desktop and the bench run, pulled in by path. Two independent handles:
//!   - an engine: feed one hop of captured audio, get that hop's bass and band stems;
//!   - a mixer: turn stems into output at the current levels, with the limiter.
//!
//! They are used from different threads (worker and player), so they share nothing.
//! Looping is the desktop's deck (src/loopdeck; deck.rs here), which owns the looper.

#![allow(dead_code)]

#[path = "../../../src/beats.rs"]
mod beats;
#[path = "../../../src/bookmarks.rs"]
mod bookmarks;
#[path = "../../../src/control.rs"]
mod control;
mod deck;
#[path = "../../bench/src/litert.rs"]
mod litert;
#[path = "../../../src/loopdeck/mod.rs"]
mod loopdeck;
#[path = "../../../src/looper.rs"]
mod looper;
mod mix;
#[path = "../../../src/mixer.rs"]
mod mixer;
#[path = "../../../src/model.rs"]
mod model;
#[path = "../../../src/models.rs"]
#[allow(dead_code)] // the desktop's model scanning; the app asks only for a file's stems
mod models;
#[path = "../../../src/mono.rs"]
mod mono;
#[path = "../../../src/pace.rs"]
mod pace;
#[path = "../../../src/palette.rs"]
mod palette;
#[path = "../../../src/share.rs"]
mod share;
#[path = "../../../src/songmap.rs"]
mod songmap;
#[path = "../../../src/spec.rs"]
mod spec;
#[path = "../../../src/stream.rs"]
mod stream;
#[path = "../../../src/stretch.rs"]
mod stretch;
#[path = "../../../src/sync.rs"]
mod sync;

use anyhow::{ensure, Result};
use jni::objects::{JClass, JDoubleArray, JFloatArray, JString};
use jni::sys::{jfloat, jfloatArray, jint, jlong};
use jni::JNIEnv;
use litert::{Accel, LiteRtBeatNet, LiteRtDemucs, LiteRtRoformer};
use model::{Separator, SAMPLE_RATE};
use std::sync::atomic::Ordering;
use std::time::Instant;
use stream::Streamer;

type Engine = Streamer<Box<dyn Separator>>;

// Limiter mirrors src/audio.rs, which can't be included here (PulseAudio). It belongs
// in a shared core module once the repo is split into a workspace.

/// Block peak limiter with one block of lookahead (see src/audio.rs).
struct Limiter {
    g: f32,
}

impl Limiter {
    const CEIL: f32 = 0.97;
    /// ~6 dB/s at 20 ms blocks.
    const RELEASE: f32 = 1.014;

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

use stream::MAX_EXTRAS;

struct Mixer {
    /// gains last applied: target, band, then each extra stem
    g: [f32; 2 + MAX_EXTRAS],
    lim: Limiter,
}

impl Mixer {
    /// `bass`/`band` and each of `extras` hold `block` frames to play followed by the
    /// frames after them (the limiter's lookahead); an extra may be empty (the model has
    /// fewer). `target`: the gains to go to, for the target, the band, then each extra.
    /// Returns the `block` frames to play.
    fn mix(
        &mut self,
        bass: &[f32],
        band: &[f32],
        extras: &[Vec<f32>],
        block: usize,
        target: [f32; 2 + MAX_EXTRAS],
    ) -> Vec<f32> {
        let at = |j: usize, k: usize| match j {
            0 => bass[k],
            1 => band[k],
            j => extras
                .get(j - 2)
                .and_then(|e| e.get(k))
                .copied()
                .unwrap_or(0.0),
        };
        // only what's heard: a model rarely has every extra
        let on: Vec<usize> = (0..target.len())
            .filter(|&j| self.g[j] != 0.0 || target[j] != 0.0)
            .collect();
        let mut out = vec![0f32; 2 * block];
        for i in 0..block {
            let a = (i as f32 + 1.0) / block as f32; // ramp: no zipper noise
            for ch in 0..2 {
                let k = 2 * i + ch;
                out[k] = on
                    .iter()
                    .map(|&j| (self.g[j] + (target[j] - self.g[j]) * a) * at(j, k))
                    .sum();
            }
        }
        mono::fold_output(&mut out);
        let next_peak = (2 * block..bass.len()).fold(0f32, |m, k| {
            m.max(
                on.iter()
                    .map(|&j| target[j] * at(j, k))
                    .sum::<f32>()
                    .abs(),
            )
        });
        self.lim.apply(&mut out, next_peak);
        self.g = target;
        out
    }
}

/// `n` floats of each of `count` stems laid back to back in `arr` (extras of a
/// multi-stem model; the Kotlin side passes them flat).
fn read_extras(
    env: &mut JNIEnv,
    arr: &JFloatArray,
    offset: usize,
    n: usize,
    stride: usize,
    count: usize,
) -> Result<Vec<Vec<f32>>> {
    let len = env.get_array_length(arr)? as usize;
    let mut out = Vec::new();
    for e in 0..count.min(MAX_EXTRAS) {
        let at = e * stride + offset;
        if at + n > len {
            break;
        }
        let mut v = vec![0f32; n];
        env.get_float_array_region(arr, at as i32, &mut v)?;
        out.push(v);
    }
    Ok(out)
}

/// A model file's Stem picker entry, from src/models.rs (the app names no stems itself):
/// `name` is the file name without `_<samples>.tflite` ("bsrofo_sw_bass+vocals"). Returns
/// [stem key, label, menu rank, the stems in order...].
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_modelStem<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    name: JString<'l>,
) -> jni::sys::jobjectArray {
    let r = (|| -> Result<jni::sys::jobjectArray> {
        let name: String = env.get_string(&name)?.into();
        let m =
            models::find_name(&name).ok_or_else(|| anyhow::anyhow!("not a model name: {name}"))?;
        let key = m.stem_key();
        let rank = models::STEMS
            .iter()
            .position(|&t| t == m.target)
            .unwrap_or(0)
            * 10
            + m.extras.len();
        let mut vals = vec![key.clone(), models::stem_key_label(&key), rank.to_string()];
        vals.extend(
            std::iter::once(m.target)
                .chain(m.extras.iter().copied())
                .map(String::from),
        );
        let arr = env.new_object_array(
            vals.len() as i32,
            "java/lang/String",
            jni::objects::JObject::null(),
        )?;
        for (i, v) in vals.iter().enumerate() {
            let s = env.new_string(v)?;
            env.set_object_array_element(&arr, i as i32, s)?;
        }
        Ok(arr.into_raw())
    })();
    r.unwrap_or_else(|e| {
        throw(&mut env, e);
        std::ptr::null_mut()
    })
}

fn throw(env: &mut JNIEnv, e: anyhow::Error) {
    let _ = env.throw_new("java/lang/RuntimeException", format!("{e:#}"));
}

/// Load a `.tflite` model: BS-RoFormer if the file name starts with `bsrofo` (as the
/// export scripts name them), htdemucs otherwise. `gpu`: 0 = CPU, 1 = GPU fp32, 2 = GPU fp16.
/// Times are in seconds. Blocks for several seconds (model load + GPU kernel build).
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_engineNew<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    path: JString<'l>,
    gpu: jint,
    hop: jfloat,
    lookahead: jfloat,
    xfade: jfloat,
) -> jlong {
    let r = (|| -> Result<jlong> {
        let path: String = env.get_string(&path)?.into();
        let accel = match gpu {
            0 => Accel::Cpu,
            1 => Accel::Gpu,
            _ => Accel::GpuFp16,
        };
        let path = std::path::Path::new(&path);
        let name = path
            .file_name()
            .map_or(String::new(), |n| n.to_string_lossy().into_owned());
        let roformer = name.starts_with("bsrofo");
        let sep: Box<dyn Separator> = if roformer {
            Box::new(LiteRtRoformer::load(path, accel, 0)?)
        } else {
            Box::new(LiteRtDemucs::load(path, accel, 0)?)
        };
        let sep: Box<dyn Separator> = Box::new(mono::Input(sep));
        let secs = |s: f32| (s * SAMPLE_RATE as f32).round() as usize;
        let (hop, la, xf) = (secs(hop), secs(lookahead), secs(xfade));
        ensure!(
            hop > 0 && xf <= la,
            "crossfade must fit inside the lookahead"
        );
        ensure!(
            hop + la <= sep.window_len(),
            "hop + lookahead must fit inside the model window"
        );
        Ok(Box::into_raw(Box::new(Streamer::new(sep, hop, la, xf))) as jlong)
    })();
    r.unwrap_or_else(|e| {
        throw(&mut env, e);
        0
    })
}

/// Model `id` is the one playing (or picked): its mono input and output, as last
/// set in the panel, or `input` and `output` the first time (src/mono.rs).
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_monoSelect<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    dir: JString<'l>,
    id: JString<'l>,
    input: jni::sys::jboolean,
    output: jni::sys::jboolean,
) {
    if let Ok(d) = env.get_string(&dir) {
        bookmarks::set_state_dir(String::from(d).into());
    }
    if let Ok(id) = env.get_string(&id) {
        mono::select(&String::from(id), (input != 0, output != 0));
    }
}

/// Release an engine (model, GPU delegate and their ~1 GB). `h` is dead afterwards.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_engineFree(_: JNIEnv, _: JClass, h: jlong) {
    if h != 0 {
        drop(unsafe { Box::from_raw(h as *mut Engine) });
    }
}

/// Forget the stream so far (after a stretch of capture without separating).
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_engineReset(_: JNIEnv, _: JClass, h: jlong) {
    if h != 0 {
        let eng = unsafe { &mut *(h as *mut Engine) };
        eng.reset();
    }
}

/// Frames per hop: `process` takes and returns exactly this many stereo frames.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_engineHop(
    _: JNIEnv,
    _: JClass,
    h: jlong,
) -> jint {
    unsafe { &*(h as *const Engine) }.hop as jint
}

/// Frames the output trails the input by (the lookahead).
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_engineDelay(
    _: JNIEnv,
    _: JClass,
    h: jlong,
) -> jint {
    unsafe { &*(h as *const Engine) }.delay() as jint
}

/// One hop of interleaved stereo in; that hop's `bass` and `band` (interleaved) out.
/// Returns the compute time in seconds, 0 if the model wasn't needed (silence).
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_engineProcess<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
    input: JFloatArray<'l>,
    bass: JFloatArray<'l>,
    band: JFloatArray<'l>,
    extras: JFloatArray<'l>,
) -> jfloat {
    let r = (|| -> Result<f32> {
        let eng = unsafe { &mut *(h as *mut Engine) };
        let mut buf = vec![0f32; 2 * eng.hop];
        ensure!(
            env.get_array_length(&input)? as usize == buf.len(),
            "input is not one hop"
        );
        env.get_float_array_region(&input, 0, &mut buf)?;
        let t = Instant::now();
        let st = eng.process(&buf)?;
        let dt = t.elapsed().as_secs_f32();
        env.set_float_array_region(&bass, 0, &st.bass)?;
        env.set_float_array_region(&band, 0, &st.band)?;
        // a multi-stem model's other stems, back to back (one hop each)
        let room = env.get_array_length(&extras)? as usize;
        for (i, e) in st.extra.iter().enumerate().take(MAX_EXTRAS) {
            if room >= (i + 1) * e.len() {
                env.set_float_array_region(&extras, (i * e.len()) as i32, e)?;
            }
        }
        Ok(if eng.ran() { dt } else { 0.0 })
    })();
    r.unwrap_or_else(|e| {
        throw(&mut env, e);
        0.0
    })
}

#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_mixerNew(_: JNIEnv, _: JClass) -> jlong {
    Box::into_raw(Box::new(Mixer {
        g: [0.0; 2 + MAX_EXTRAS],
        lim: Limiter { g: 1.0 },
    })) as jlong
}

/// Mix `block` frames starting at frame `pos` of the stem buffers into `out`, as the
/// mixer is set (mix.rs), or for `plain` just the band (audio that isn't separated).
/// `ahead` more frames after the block must be present; the limiter looks at them.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_mixerMix<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
    bass: JFloatArray<'l>,
    band: JFloatArray<'l>,
    extras: JFloatArray<'l>,
    extra_count: jint,
    pos: jint,
    block: jint,
    ahead: jint,
    plain: jni::sys::jboolean,
    out: JFloatArray<'l>,
) {
    let r = (|| -> Result<()> {
        let m = unsafe { &mut *(h as *mut Mixer) };
        let (block, n) = (block as usize, 2 * (block + ahead) as usize);
        let (mut b, mut r) = (vec![0f32; n], vec![0f32; n]);
        env.get_float_array_region(&bass, 2 * pos, &mut b)?;
        env.get_float_array_region(&band, 2 * pos, &mut r)?;
        // the extras sit back to back in one array, each as long as `bass`
        let stride = env.get_array_length(&bass)? as usize;
        let ex = read_extras(
            &mut env,
            &extras,
            2 * pos as usize,
            n,
            stride,
            extra_count.max(0) as usize,
        )?;
        let g = if plain != 0 {
            control::Gains::PLAIN
        } else {
            mix::control().all_gains()
        };
        let mut gains = [0.0; 2 + MAX_EXTRAS];
        (gains[0], gains[1]) = (g.target, g.band);
        gains[2..].copy_from_slice(&g.extras);
        let o = m.mix(&b, &r, &ex, block, gains);
        env.set_float_array_region(&out, 0, &o)?;
        Ok(())
    })();
    if let Err(e) = r {
        throw(&mut env, e);
    }
}

// ---------------------------------------------------------------- lag and dropouts (src/pace.rs)
//
// The player's: it says what arrived and what it gives the speaker; how far behind that
// is and the silences heard go to the mixer's control, as on the desktop. Times are
// System.nanoTime().

fn pace<'a>(h: jlong) -> &'a mut pace::Pace {
    unsafe { &mut *(h as *mut pace::Pace) }
}

/// For a speaker buffer of `device` frames. Starts the counts afresh.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_paceNew(
    _: JNIEnv,
    _: JClass,
    device: jint,
) -> jlong {
    let c = mix::control();
    c.dropouts.store(0, Ordering::Relaxed);
    c.set_lag(0.0);
    let device = device as f64 / SAMPLE_RATE as f64;
    Box::into_raw(Box::new(pace::Pace::new(SAMPLE_RATE, device))) as jlong
}

#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_paceFree(_: JNIEnv, _: JClass, h: jlong) {
    if h != 0 {
        drop(unsafe { Box::from_raw(h as *mut pace::Pace) });
    }
}

/// `pace::Pace::arrived`: `at` is when the newest input was captured.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_paceArrived(
    _: JNIEnv,
    _: JClass,
    h: jlong,
    frames: jint,
    at: jlong,
    trail: jint,
    fresh: jni::sys::jboolean,
) {
    pace(h).arrived(frames as usize, at as f64 / 1e9, trail as usize, fresh != 0);
}

/// `pace::Pace::write`, for the block `out`: `live` is its first stem frame, or -1 for
/// a loop; `queued` the frames still to be heard before it, or -1 when not looked up
/// (the lag isn't updated then). Returns the seconds of a dropout just before it, or 0.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_paceWrite<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
    now: jlong,
    out: JFloatArray<'l>,
    live: jlong,
    queued: jlong,
) -> jfloat {
    let r = (|| -> Result<f32> {
        let mut x = vec![0f32; env.get_array_length(&out)? as usize];
        env.get_float_array_region(&out, 0, &mut x)?;
        let sounding = x.iter().any(|v| v.abs() > pace::SILENCE);
        let b = pace(h).write(
            now as f64 / 1e9,
            x.len() / 2,
            sounding,
            (live >= 0).then_some(live),
            (queued >= 0).then_some(queued as f64 / SAMPLE_RATE as f64),
        );
        let c = mix::control();
        if let Some(s) = b.lag.filter(|_| queued >= 0) {
            c.set_lag(s);
        }
        if b.dropout.is_some() {
            c.dropouts.fetch_add(1, Ordering::Relaxed);
            c.touch();
        }
        Ok(b.dropout.unwrap_or(0.0) as f32)
    })();
    r.unwrap_or_else(|e| {
        throw(&mut env, e);
        0.0
    })
}

/// `pace::Pace::written`: that block's write returned.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_paceWritten(
    _: JNIEnv,
    _: JClass,
    h: jlong,
    now: jlong,
) {
    pace(h).written(now as f64 / 1e9);
}

/// Seconds from the source to the speaker as last measured; 0 before that.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_paceLag(_: JNIEnv, _: JClass) -> jfloat {
    mix::control().lag() as f32
}

/// Dropouts heard since `paceNew`.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_paceDropouts(_: JNIEnv, _: JClass) -> jint {
    mix::control().dropouts.load(Ordering::Relaxed) as jint
}

// ---------------------------------------------------------------- looping (src/looper.rs)
//
// The player pushes every stem block it receives and, while a loop plays, reads its
// blocks from the looper instead of the live stems. A background thread runs `find`
// (Beat This! once over the last minute); the screen edits the loop and draws it.

/// LiteRT's Beat This! as the looper's model.
struct LiteRtBeats(LiteRtBeatNet);

// The interpreter is only used from one thread at a time (behind the looper's lock).
unsafe impl Send for LiteRtBeats {}

impl beats::BeatModel for LiteRtBeats {
    fn run(&mut self, spect: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        self.0.run(spect)
    }
}

fn looper<'a>(h: jlong) -> &'a looper::Looper {
    unsafe { &*(h as *const looper::Looper) }
}

/// `model`: a Beat This! LiteRT export (`beat_this_small0_1500.tflite`), run on the
/// CPU (XNNPACK) with `threads` threads; the GPU is the separator's.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperNew<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    model: JString<'l>,
    threads: jint,
) -> jlong {
    let r = (|| -> Result<jlong> {
        let model: String = env.get_string(&model)?.into();
        let net = LiteRtBeatNet::load(
            std::path::Path::new(&model),
            Accel::Cpu,
            threads.max(1) as usize,
        )?;
        ensure!(
            net.frames() == beats::FRAMES,
            "beat model takes {} frames, not {}",
            net.frames(),
            beats::FRAMES
        );
        Ok(Box::into_raw(Box::new(looper::Looper::new(Box::new(LiteRtBeats(net))))) as jlong)
    })();
    r.unwrap_or_else(|e| {
        throw(&mut env, e);
        0
    })
}

#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperFree(_: JNIEnv, _: JClass, h: jlong) {
    if h != 0 {
        drop(unsafe { Box::from_raw(h as *mut looper::Looper) });
    }
}

/// One block of stems as received (interleaved stereo), in play order.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperPush<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
    bass: JFloatArray<'l>,
    band: JFloatArray<'l>,
    extras: JFloatArray<'l>,
    extra_count: jint,
) {
    let r = (|| -> Result<()> {
        let n = env.get_array_length(&bass)? as usize;
        let (mut b, mut r) = (vec![0f32; n], vec![0f32; n]);
        env.get_float_array_region(&bass, 0, &mut b)?;
        env.get_float_array_region(&band, 0, &mut r)?;
        let ex = read_extras(&mut env, &extras, 0, n, n, extra_count.max(0) as usize)?;
        let refs: Vec<&[f32]> = ex.iter().map(|v| &v[..]).collect();
        looper(h).push(&b, &r, &refs);
        Ok(())
    })();
    if let Err(e) = r {
        throw(&mut env, e);
    }
}

/// Loop the `bars` bars ending at the bar line nearest stem frame `press`. Blocks for
/// the analysis (a few seconds on the CPU); throws if no beat was found.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_org_stemflow_app_Native_looperFind(
    mut env: JNIEnv,
    _: JClass,
    h: jlong,
    press: jlong,
    bars: jint,
    meter: jint,
    feel: jfloat,
    bpm: jfloat,
) {
    // `bpm` > 0: stay near this tempo (as decoded, before the feel), so a loop
    // that is extended or moved keeps the beat it was found with
    let d = beats::Settings::default();
    let s = beats::Settings {
        meter: meter.max(0) as usize,
        feel,
        min_bpm: if bpm > 0.0 { bpm * 0.85 } else { d.min_bpm },
        max_bpm: if bpm > 0.0 { bpm * 1.18 } else { d.max_bpm },
    };
    if let Err(e) = looper(h).find(press.max(0) as u64, bars.max(1) as usize, s) {
        throw(&mut env, e);
    }
}

/// While a loop (or the tail after it) plays: `n` frames into `bass`/`band` (stereo)
/// and `click` (mono), then advance by `advance`. Returns the buffer frame the block
/// starts at, or -1 (arrays untouched) when the live stream should play.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperRead<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
    bass: JFloatArray<'l>,
    band: JFloatArray<'l>,
    extras: JFloatArray<'l>,
    click: JFloatArray<'l>,
    n: jint,
    advance: jint,
) -> jlong {
    let r = (|| -> Result<i64> {
        let n = n as usize;
        let (mut b, mut r, mut c) = (vec![0f32; 2 * n], vec![0f32; 2 * n], vec![0f32; n]);
        let mut ex = vec![vec![0f32; 2 * n]; MAX_EXTRAS];
        let Some(at) = looper(h).read(&mut b, &mut r, &mut ex, &mut c, n, advance as usize) else {
            return Ok(-1);
        };
        env.set_float_array_region(&bass, 0, &b)?;
        env.set_float_array_region(&band, 0, &r)?;
        // the extras back to back, 2n each, as far as the array has room
        let room = env.get_array_length(&extras)? as usize;
        for (i, e) in ex.iter().enumerate() {
            if room >= (i + 1) * 2 * n {
                env.set_float_array_region(&extras, (i * 2 * n) as i32, e)?;
            }
        }
        env.set_float_array_region(&click, 0, &c)?;
        Ok(at)
    })();
    r.unwrap_or_else(|e| {
        throw(&mut env, e);
        -1
    })
}

/// Edits from the screen. `op`: 0 back to live (playing on from the loop), 1 play from
/// the top, 2 shift by `a` beats,
/// 3 set the ends to beats `a`..`b`, 4 `a` bars, 5 beat `a` is bar 1, 6 click on (`a`
/// = 1) or off, 7 re-decode with meter `a` (0 = auto) and feel `f`, 9 speed `f`,
/// transposition `a` cents, keep pitch `b`.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperEdit(
    _: JNIEnv,
    _: JClass,
    h: jlong,
    op: jint,
    a: jint,
    b: jint,
    f: jfloat,
) {
    let l = looper(h);
    match op {
        0 => l.go_live(),
        8 => l.stop(),
        1 => l.play(),
        2 => l.shift(a),
        3 => l.set_edges(a.max(0) as usize, b.max(0) as usize),
        4 => l.set_bars(a.max(1) as usize),
        5 => l.bar_one(a.max(0) as usize),
        6 => l.set_click(a != 0),
        7 => l.redecode(a.max(0) as usize, f),
        // speed f, transposition a/100 semitones, keep pitch b != 0
        9 => l.set_speed(f, a as f32 / 100.0, b != 0),
        _ => {}
    }
}

/// The loop for drawing: [playing, finding, bpm, meter, bars, from, to, start, end,
/// playhead, a, b, beats in view, bins, then (frame, bar line?, index) per beat, then
/// the peaks]. Frames are relative to `from` (f32 holds them exactly). Empty while
/// there is no loop.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperView<'l>(
    env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
    bins: jint,
) -> jfloatArray {
    let l = looper(h);
    let mut v: Vec<f32> = Vec::new();
    if let Some(w) = l.view(bins.max(1) as usize) {
        let rel = |f: f64| (f - w.from) as f32;
        v.extend([
            w.playing as u8 as f32,
            w.finding as u8 as f32,
            w.bpm,
            w.meter as f32,
            w.bars as f32,
            w.from as f32,
            rel(w.to),
            rel(w.start),
            rel(w.end),
            rel(w.playhead),
            w.a as f32,
            w.b as f32,
            w.beats.len() as f32,
            w.peaks.len() as f32,
        ]);
        for (f, bar, i) in &w.beats {
            v.extend([rel(*f), *bar as u8 as f32, *i as f32]);
        }
        v.extend(&w.peaks);
    } else if l.finding() {
        v.extend([0.0, 1.0]);
    }
    match env.new_float_array(v.len() as i32) {
        Ok(a) => {
            let _ = env.set_float_array_region(&a, 0, &v);
            a.into_raw()
        }
        Err(_) => std::ptr::null_mut(),
    }
}

/// After a model switch: re-separate the loop with the new model (`engine`), so it
/// plays in the new stems. Blocks for the runs (seconds); false without a loop.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperRestem(
    mut env: JNIEnv,
    _: JClass,
    h: jlong,
    engine: jlong,
    full: jni::sys::jboolean,
) -> jni::sys::jboolean {
    let eng = unsafe { &mut *(engine as *mut Engine) };
    match looper::restem(looper(h), eng, full != 0) {
        Ok(b) => b as jni::sys::jboolean,
        Err(e) => {
            throw(&mut env, e);
            0
        }
    }
}

/// The loop for a bookmark: [start, end, bar 1, beats per bar, bars, feel] in buffer
/// frames (doubles: frame numbers outgrow f32 after a few minutes); empty without one.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperTimes<'l>(
    env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
) -> jni::sys::jdoubleArray {
    let v: Vec<f64> = looper(h)
        .times()
        .map(|(s, e, b, m, n, f)| vec![s, e, b, m as f64, n as f64, f as f64])
        .unwrap_or_default();
    match env.new_double_array(v.len() as i32) {
        Ok(a) => {
            let _ = env.set_double_array_region(&a, 0, &v);
            a.into_raw()
        }
        Err(_) => std::ptr::null_mut(),
    }
}

/// A recalled bookmark: the loop's ends and bar 1 onto the beats nearest these frames.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperSetTimes(
    _: JNIEnv,
    _: JClass,
    h: jlong,
    start: jni::sys::jdouble,
    end: jni::sys::jdouble,
    bar1: jni::sys::jdouble,
) {
    looper(h).set_times(start, end, bar1);
}

/// The beats around the loop for a bookmark: [a, b, bar line, meter, bpm, beat
/// frames…] (indices into the beats), or empty without a loop.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperGrid<'l>(
    env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
) -> jni::sys::jdoubleArray {
    let v: Vec<f64> = looper(h)
        .grid_around(2)
        .map(|(beats, a, b, one, m, bpm)| {
            let mut v = vec![a as f64, b as f64, one as f64, m as f64, bpm as f64];
            v.extend(beats);
            v
        })
        .unwrap_or_default();
    match env.new_double_array(v.len() as i32) {
        Ok(a) => {
            let _ = env.set_double_array_region(&a, 0, &v);
            a.into_raw()
        }
        Err(_) => std::ptr::null_mut(),
    }
}

/// A recalled bookmark's own grid (beat frames), looped from beat `a` to `b` with
/// a bar line on beat `one`: no analysis.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "system" fn Java_org_stemflow_app_Native_looperLay(
    mut env: JNIEnv,
    _: JClass,
    h: jlong,
    beats: JDoubleArray,
    a: jint,
    b: jint,
    one: jint,
    meter: jint,
    bpm: jfloat,
    feel: jfloat,
) {
    let n = env.get_array_length(&beats).unwrap_or(0) as usize;
    let mut v = vec![0f64; n];
    let _ = env.get_double_array_region(&beats, 0, &mut v);
    let r = looper(h).lay(
        v,
        a.max(0) as usize,
        b.max(0) as usize,
        one.max(0) as usize,
        meter.max(1) as usize,
        bpm,
        feel,
    );
    if let Err(e) = r {
        throw(&mut env, e);
    }
}

/// The newest minute, mixed back to stereo (debugging: `--es dump 1`).
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperRecent<'l>(
    env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
) -> jfloatArray {
    let v = looper(h).recent_mix();
    match env.new_float_array(v.len() as i32) {
        Ok(a) => {
            let _ = env.set_float_array_region(&a, 0, &v);
            a.into_raw()
        }
        Err(_) => std::ptr::null_mut(),
    }
}

/// Move the loop's start by `da` beats and its end by `db`: false if the buffer
/// doesn't reach (see `Looper::nudge`).
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperNudge(
    _: JNIEnv,
    _: JClass,
    h: jlong,
    da: jint,
    db: jint,
) -> jni::sys::jboolean {
    looper(h).nudge(da as i64, db as i64) as jni::sys::jboolean
}

/// Re-take the loop's copy and beats from the buffer, keeping the loop (see
/// `Looper::refresh`): true if it now reaches further.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperRefresh(
    mut env: JNIEnv,
    _: JClass,
    h: jlong,
) -> jni::sys::jboolean {
    match looper(h).refresh() {
        Ok(b) => b as jni::sys::jboolean,
        Err(e) => {
            throw(&mut env, e);
            0
        }
    }
}

/// The last `n` frames pushed are the plain mix, not stems.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperMarkPlain(
    _: JNIEnv,
    _: JClass,
    h: jlong,
    n: jint,
) {
    looper(h).mark_plain(n.max(0) as usize);
}

/// Frames [from, to) aren't continuous song audio.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperMarkGap(
    _: JNIEnv,
    _: JClass,
    h: jlong,
    from: jlong,
    to: jlong,
) {
    looper(h).mark_gap(from, to);
}

/// Is [from, to) free of gaps?
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperContinuous(
    _: JNIEnv,
    _: JClass,
    h: jlong,
    from: jlong,
    to: jlong,
) -> jni::sys::jboolean {
    looper(h).continuous(from, to) as jni::sys::jboolean
}

/// Is what's playing now still the plain mix?
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperPlainNow(
    _: JNIEnv,
    _: JClass,
    h: jlong,
) -> jni::sys::jboolean {
    looper(h).plain_now() as jni::sys::jboolean
}

/// Does the loop still contain plain mix to separate?
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperNeedsStems(
    _: JNIEnv,
    _: JClass,
    h: jlong,
) -> jni::sys::jboolean {
    looper(h).restem_range(false).is_some() as jni::sys::jboolean
}

/// Frames pushed so far (the newest frame the buffer has).
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_looperTotal(
    _: JNIEnv,
    _: JClass,
    h: jlong,
) -> jlong {
    looper(h).total() as jlong
}

/// How many stems the engine's model gives per run (1, or 2 for bass + vocals).
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_engineStems(
    _: JNIEnv,
    _: JClass,
    h: jlong,
) -> jint {
    unsafe { &*(h as *const Engine) }.stems() as jint
}

/// Send this process's stderr into a pipe and return its read end (-1 if that
/// failed, or off Android), for the app to log line by line. Android throws stderr
/// away, and the shared code (the loop deck, the looper, the song map) says what it
/// does there: the phone's log had none of it, not even why a loop failed
/// (2026-12-02). Once per process; a second call returns -1.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_stderrPipe(
    _env: JNIEnv,
    _class: JClass,
) -> jint {
    #[cfg(target_os = "android")]
    {
        static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if DONE.swap(true, std::sync::atomic::Ordering::SeqCst) {
            return -1;
        }
        let mut fds = [0 as libc::c_int; 2];
        unsafe {
            if libc::pipe(fds.as_mut_ptr()) != 0 {
                return -1;
            }
            if libc::dup2(fds[1], 2) < 0 {
                libc::close(fds[0]);
                libc::close(fds[1]);
                return -1;
            }
            libc::close(fds[1]);
        }
        fds[0]
    }
    #[cfg(not(target_os = "android"))]
    {
        -1
    }
}
