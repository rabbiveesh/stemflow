//! The mixer (src/mixer.rs, over src/control.rs) for the app: the desktop's strips,
//! mutes and solos, and its choice of model by the instruments split out. There is one,
//! whether stemflow is on or off; the Stems screen draws `mixPanel` and sends its lines.
//!
//! A model switch is asked for in the control state. While stemflow is on, the worker
//! takes it (`mixTake`), loads the model and says how it went (`mixSwitched`,
//! `mixFailed`); while it's off there's nothing to load, and `mixSettle` takes it up.

use crate::control::{self, Control};
use crate::models::{self, Model};
use crate::{bookmarks, throw};
use anyhow::{Context, Result};
use jni::objects::{JClass, JObjectArray, JString};
use jni::sys::jstring;
use jni::JNIEnv;
use std::sync::{Arc, Mutex, OnceLock};

static CONTROL: OnceLock<Arc<Control>> = OnceLock::new();
static MODELS: Mutex<Vec<Model>> = Mutex::new(Vec::new());

/// The mix; bass solo until `mixInit` has said which models there are.
pub fn control() -> &'static Arc<Control> {
    CONTROL.get_or_init(|| Control::new("bass", 1.0, 0.0))
}

fn list() -> Vec<Model> {
    MODELS.lock().unwrap().clone()
}

/// The model in `<name>_<samples>.tflite`; `file` is that without `.tflite`, its id.
fn model(file: &str) -> Option<Model> {
    let (name, samples) = file.rsplit_once('_')?;
    let secs = samples.parse::<u32>().ok()? as f32 / crate::model::SAMPLE_RATE as f32;
    let mut m = models::find_name(name)?;
    m.id = file.into();
    // (two exports of one model differ by their window)
    m.label = format!("{} · {secs:.1} s window", m.label);
    Some(m)
}

fn strings(env: &mut JNIEnv, a: &JObjectArray) -> Result<Vec<String>> {
    (0..env.get_array_length(a)?)
        .map(|i| {
            let s = JString::from(env.get_object_array_element(a, i)?);
            let s: String = env.get_string(&s)?.into();
            Ok(s)
        })
        .collect()
}

fn out(env: &mut JNIEnv, s: Option<String>) -> jstring {
    s.and_then(|s| env.new_string(s).ok())
        .map_or(std::ptr::null_mut(), |s| s.into_raw())
}

/// The models there are now (`files`, without `.tflite`), and the first time the mix as
/// it was left in `dir`. An app that has none yet starts with model `first` and `lines`
/// (its settings from before the mixer).
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_mixInit<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    dir: JString<'l>,
    files: JObjectArray<'l>,
    first: JString<'l>,
    lines: JObjectArray<'l>,
) {
    let r = (|| -> Result<()> {
        let dir: String = env.get_string(&dir)?.into();
        bookmarks::set_state_dir(dir.into());
        let mut ms: Vec<Model> = strings(&mut env, &files)?
            .iter()
            .filter_map(|f| model(f))
            .collect();
        let rank = |m: &Model| models::STEMS.iter().position(|s| *s == m.target);
        ms.sort_by_key(|m| (rank(m), m.id.clone()));
        *MODELS.lock().unwrap() = ms.clone();

        let c = control();
        if ms.is_empty() || ms.iter().any(|m| m.id == c.model()) {
            return Ok(());
        }
        // the first time, or the model it had is gone
        let new = c.model().is_empty();
        let saved = control::load_model().filter(|_| new);
        let old: String = env.get_string(&first)?.into();
        let find = |id: &str| ms.iter().find(|m| m.id == id);
        let m = saved
            .as_deref()
            .and_then(find)
            .or_else(|| find(&old))
            .unwrap_or(&ms[0]);
        if new && saved.is_some() {
            c.start(m);
        } else {
            c.choose_model(m); // (for the worker, or `mixSettle`)
        }
        if new && saved.is_none() {
            c.settle(&ms);
            for l in strings(&mut env, &lines)? {
                c.mix_command(&l, &ms)?;
            }
            c.save_mix();
        }
        Ok(())
    })();
    if let Err(e) = r {
        throw(&mut env, e);
    }
}

/// A `mix ...` line from the panel: null when done, else why it can't be.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_mixLine<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    line: JString<'l>,
) -> jstring {
    let r = (|| -> Result<()> {
        let line: String = env.get_string(&line)?.into();
        let line = line.trim();
        let line = line.strip_prefix("mix ").unwrap_or(line);
        control().mix_command(line, &list())?;
        control().save_mix();
        Ok(())
    })();
    out(&mut env, r.err().map(|e| format!("{e:#}")))
}

/// Jump to a named mix ("solo", "full", "nobass", "novocals"; `Control::snap`).
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_mixSnap<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    name: JString<'l>,
) {
    if let Ok(name) = env.get_string(&name) {
        let _ = control().snap(&String::from(name));
        control().save_mix();
    }
}

/// Stemflow is off: a model asked for is the model, with nothing to load.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_mixSettle(_: JNIEnv, _: JClass) {
    control().settle(&list());
}

/// The worker: the model (id) to load now, or null.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_mixTake<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
) -> jstring {
    out(&mut env, control().take_request())
}

/// The worker: model `id` is loaded.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_mixSwitched<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    id: JString<'l>,
) {
    let r = (|| -> Result<()> {
        let id: String = env.get_string(&id)?.into();
        let m = list()
            .into_iter()
            .find(|m| m.id == id)
            .with_context(|| format!("no model `{id}`"))?;
        control().switched(&m.id, m.target, &m.extras);
        Ok(())
    })();
    if let Err(e) = r {
        throw(&mut env, e);
    }
}

/// The worker: model `id` didn't load, and the one before it plays on.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_mixFailed<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    id: JString<'l>,
    why: JString<'l>,
) {
    let mut get = |s: &JString| env.get_string(s).map(String::from).unwrap_or_default();
    let (id, why) = (get(&id), get(&why));
    control().switch_failed(&id, &anyhow::anyhow!(why));
}

/// The model playing (its id), or the one to start with; "" for none.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_mixModel<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
) -> jstring {
    out(&mut env, Some(control().model()))
}

/// The mixer as JSON (`mixer::MixPanel`), `info` its small print.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_mixPanel<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    info: JString<'l>,
) -> jstring {
    let info = env.get_string(&info).map(String::from).unwrap_or_default();
    let p = control().mix_panel(&list(), &info).json();
    out(&mut env, Some(p))
}

/// What's heard, in words ("Bass solo", "Vocals 35%").
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_mixDescribe<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
) -> jstring {
    out(&mut env, Some(control().describe()))
}
