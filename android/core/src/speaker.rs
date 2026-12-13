//! Spotify Connect for the app (src/connect.rs, shared with the desktop): the phone
//! is a speaker in Spotify's device list while stemflow is on. As the only input it
//! needs no capture route (no Shizuku, no screen capture permission): `connectRead`
//! keeps time. With a capture route, `connectMix` adds it into what's captured.

use crate::connect::{Connect, Opts};
use jni::objects::{JClass, JFloatArray, JString};
use jni::sys::{jint, jlong};
use jni::JNIEnv;

fn speaker(h: jlong) -> &'static Connect {
    unsafe { &*(h as *const Connect) }
}

/// Start the speaker as `name`, keeping its login in `dir`. A handle for the
/// `connect*` calls and `deckNew`, never freed (see `connectStop`).
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_connectStart<'l>(
    mut env: JNIEnv<'l>,
    _: JClass<'l>,
    name: JString<'l>,
    dir: JString<'l>,
) -> jlong {
    let r = (|| -> anyhow::Result<jlong> {
        crate::deck::stderr_to_logcat();
        let name: String = env.get_string(&name)?.into();
        let dir: String = env.get_string(&dir)?.into();
        let c = crate::connect::start(Opts {
            name,
            login: false,
            dir: Some(dir.into()),
        })?;
        Ok(Box::into_raw(Box::new(c)) as jlong)
    })();
    r.unwrap_or_else(|e| {
        crate::throw(&mut env, e);
        0
    })
}

/// Leave Spotify's device list. The handle stays valid (its calls then give
/// silence), so a reader thread that is still in `connectRead` is safe: it is a
/// few hundred bytes per switch-on, never freed.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_connectStop(_: JNIEnv, _: JClass, h: jlong) {
    if h != 0 {
        speaker(h).stop();
    }
}

/// Fill `x` (interleaved stereo) at the real rate: blocks until it's due.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_connectRead<'l>(
    env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
    x: JFloatArray<'l>,
) {
    let Ok(n) = env.get_array_length(&x) else {
        return;
    };
    let mut v = vec![0f32; n as usize];
    speaker(h).read(&mut v);
    let _ = env.set_float_array_region(&x, 0, &v);
}

/// Add what Spotify sent the speaker into the first `len` samples of `x`.
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_connectMix<'l>(
    env: JNIEnv<'l>,
    _: JClass<'l>,
    h: jlong,
    x: JFloatArray<'l>,
    len: jint,
) {
    let mut v = vec![0f32; len.max(0) as usize];
    if env.get_float_array_region(&x, 0, &mut v).is_err() {
        return;
    }
    speaker(h).mix_into(&mut v);
    let _ = env.set_float_array_region(&x, 0, &v);
}

/// The speaker is the active Spotify device (playing, or paused on a track).
#[no_mangle]
pub extern "system" fn Java_org_stemflow_app_Native_connectActive(
    _: JNIEnv,
    _: JClass,
    h: jlong,
) -> jni::sys::jboolean {
    (h != 0 && speaker(h).active()) as jni::sys::jboolean
}
