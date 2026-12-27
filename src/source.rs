//! The captured app as a `loopdeck::Source`: pausing and playing it, what it plays
//! and where, seeking, and opening a recording. MPRIS on Linux; AppleScript on macOS
//! (Spotify and Music); the system media controls on Windows.

use crate::loopdeck::{Now, Source};
#[allow(unused_imports)]
use crate::songmap::Song;

/// The player for `grab` (the `--grab` app name).
pub fn for_app(grab: &str) -> Box<dyn Source> {
    Box::new(Player {
        needle: grab.to_lowercase(),
        #[cfg(target_os = "linux")]
        zeros: std::sync::atomic::AtomicU32::new(0),
    })
}

struct Player {
    needle: String,
    /// Linux: polls in a row where the player said position 0 while playing (some
    /// players never report it).
    #[cfg(target_os = "linux")]
    zeros: std::sync::atomic::AtomicU32,
}

#[cfg(target_os = "linux")]
mod mpris {
    use super::*;
    use std::collections::HashMap;
    use zbus::zvariant::{ObjectPath, OwnedValue, Value};

    const PATH: &str = "/org/mpris/MediaPlayer2";
    const PLAYER: &str = "org.mpris.MediaPlayer2.Player";

    fn text(v: &Value) -> String {
        match v {
            Value::Str(s) => s.to_string(),
            Value::ObjectPath(p) => p.to_string(),
            Value::Array(a) => a.iter().next().map(text).unwrap_or_default(),
            Value::Value(v) => text(v),
            _ => String::new(),
        }
    }

    impl Player {
        fn conn(&self) -> zbus::Result<Option<(zbus::blocking::Connection, String)>> {
            let c = zbus::blocking::Connection::session()?;
            let names: Vec<String> = c
                .call_method(
                    Some("org.freedesktop.DBus"),
                    "/org/freedesktop/DBus",
                    Some("org.freedesktop.DBus"),
                    "ListNames",
                    &(),
                )?
                .body()
                .deserialize()?;
            let name = names.into_iter().find(|n| {
                n.strip_prefix("org.mpris.MediaPlayer2.")
                    .is_some_and(|p| p.to_lowercase().contains(&self.needle))
            });
            Ok(name.map(|n| (c, n)))
        }

        /// Call `method` with `args` on the player; false if there is none.
        pub(super) fn call<B>(&self, method: &str, args: &B) -> bool
        where
            B: zbus::export::serde::ser::Serialize + zbus::zvariant::DynamicType,
        {
            let r = (|| -> zbus::Result<bool> {
                let Some((c, name)) = self.conn()? else {
                    return Ok(false);
                };
                c.call_method(Some(name.as_str()), PATH, Some(PLAYER), method, args)?;
                Ok(true)
            })();
            r.unwrap_or_else(|e| {
                eprintln!(
                    "stemflow: couldn't {method} {} over MPRIS: {e}",
                    self.needle
                );
                false
            })
        }

        fn props(&self) -> zbus::Result<Option<HashMap<String, OwnedValue>>> {
            let Some((c, name)) = self.conn()? else {
                return Ok(None);
            };
            let p: HashMap<String, OwnedValue> = c
                .call_method(
                    Some(name.as_str()),
                    PATH,
                    Some("org.freedesktop.DBus.Properties"),
                    "GetAll",
                    &(PLAYER,),
                )?
                .body()
                .deserialize()?;
            Ok(Some(p))
        }

        /// The song, with `mpris:trackid` (for SetPosition), and the position.
        pub(super) fn now_mpris(&self) -> Option<(Now, String)> {
            let p = self.props().ok()??;
            let md: HashMap<String, OwnedValue> =
                p.get("Metadata")?.try_clone().ok()?.try_into().ok()?;
            let get = |k: &str| md.get(k).map(|v| text(v)).unwrap_or_default();
            let title = get("xesam:title");
            if title.is_empty() {
                return None;
            }
            let trackid = get("mpris:trackid");
            // a recording's id: its URL (Spotify: open.spotify.com/track/…, which
            // `open` turns into spotify:track:…), else the player's track id
            let url = get("xesam:url");
            let id = if url.is_empty() { trackid.clone() } else { url };
            let us = p.get("Position").and_then(|v| i64::try_from(&**v).ok())?;
            let playing = p.get("PlaybackStatus").map(|v| text(v)).as_deref() == Some("Playing");
            // µs, as an i64 or a u64 depending on the player
            let len = md.get("mpris:length").map_or(0, |v| match &**v {
                Value::I64(x) => *x,
                Value::U64(x) => *x as i64,
                Value::Value(v) => match &**v {
                    Value::I64(x) => *x,
                    Value::U64(x) => *x as i64,
                    _ => 0,
                },
                _ => 0,
            });
            Some((
                Now {
                    song: Song {
                        id,
                        title,
                        artist: get("xesam:artist"),
                        album: get("xesam:album"),
                        ..Default::default()
                    },
                    ms: us / 1000,
                    len_ms: len / 1000,
                    playing,
                },
                trackid,
            ))
        }

        pub(super) fn set_position(&self, trackid: &str, ms: i64) -> bool {
            match ObjectPath::try_from(trackid) {
                Ok(p) => self.call("SetPosition", &(p, ms * 1000)),
                Err(_) => false,
            }
        }
    }
}

#[cfg(target_os = "linux")]
impl Source for Player {
    fn pause(&self) -> bool {
        self.call("Pause", &())
    }
    fn play(&self) -> bool {
        self.call("Play", &())
    }
    fn now(&self) -> Option<Now> {
        use std::sync::atomic::Ordering;
        let (n, _) = self.now_mpris()?;
        // A player that never reports its position (it says 0 while playing) can't
        // place anything in the song.
        if n.playing && n.ms == 0 {
            if self.zeros.fetch_add(1, Ordering::Relaxed) >= 4 {
                return None;
            }
        } else {
            self.zeros.store(0, Ordering::Relaxed);
        }
        Some(n)
    }
    fn seek(&self, ms: i64) -> bool {
        let Some((_, trackid)) = self.now_mpris() else {
            return false;
        };
        self.set_position(&trackid, ms)
    }
    fn open(&self, song: &Song) -> bool {
        let id = song.id.as_str();
        // Spotify gives its tracks as https://open.spotify.com/track/<id>
        let uri = match id.strip_prefix("https://open.spotify.com/track/") {
            Some(t) => format!("spotify:track:{}", t.split('?').next().unwrap_or(t)),
            None => id.to_string(),
        };
        !uri.is_empty() && self.call("OpenUri", &(uri,))
    }
}

#[cfg(target_os = "macos")]
impl Player {
    /// The scriptable app for the grab name.
    fn app(&self) -> Option<&'static str> {
        if self.needle.contains("spotify") {
            Some("Spotify")
        } else if self.needle.contains("music") {
            Some("Music")
        } else {
            None
        }
    }

    /// Run `body` in a `tell` to the app, only if it's running (a tell launches it);
    /// its result, or None. The first time, macOS asks whether stemflow may control
    /// the app.
    fn tell(&self, body: &str) -> Option<String> {
        let app = self.app()?;
        let script = format!(
            "if application \"{app}\" is running then\ntell application \"{app}\"\n{body}\nend tell\nend if"
        );
        match std::process::Command::new("osascript")
            .args(["-e", &script])
            .output()
        {
            Ok(o) if o.status.success() => Some(
                String::from_utf8_lossy(&o.stdout)
                    .trim_end_matches('\n')
                    .to_string(),
            ),
            Ok(o) => {
                eprintln!(
                    "stemflow: couldn't talk to {app}: {}",
                    String::from_utf8_lossy(&o.stderr).trim()
                );
                None
            }
            Err(e) => {
                eprintln!("stemflow: couldn't run osascript: {e}");
                None
            }
        }
    }
}

#[cfg(target_os = "macos")]
impl Source for Player {
    fn pause(&self) -> bool {
        self.tell("pause").is_some()
    }
    fn play(&self) -> bool {
        self.tell("play").is_some()
    }
    fn now(&self) -> Option<Now> {
        let id = if self.app()? == "Spotify" {
            "id of current track"
        } else {
            "persistent ID of current track"
        };
        // one line, tab-separated; the position in whole ms (no decimal comma); the
        // length is ms in Spotify, seconds in Music
        let len = if self.app()? == "Spotify" {
            "(duration of t)"
        } else {
            "((duration of t) * 1000)"
        };
        let out = self.tell(&format!(
            "if player state is stopped then return \"\"\n\
             set t to current track\n\
             return ({id}) & tab & (name of t) & tab & (artist of t) & tab & (album of t) & tab & \
             ((player position * 1000) as integer) & tab & (player state as text) & tab & \
             ({len} as integer)"
        ))?;
        let f: Vec<&str> = out.split('\t').collect();
        if f.len() < 6 || f[1].is_empty() {
            return None;
        }
        Some(Now {
            song: Song {
                id: f[0].into(),
                title: f[1].into(),
                artist: f[2].into(),
                album: f[3].into(),
                ..Default::default()
            },
            ms: f[4].trim().parse().ok()?,
            playing: f[5].trim() == "playing",
            len_ms: f.get(6).and_then(|x| x.trim().parse().ok()).unwrap_or(0),
        })
    }
    fn seek(&self, ms: i64) -> bool {
        self.tell(&format!(
            "set player position to {}.{:03}",
            ms / 1000,
            ms % 1000
        ))
        .is_some()
    }
    fn open(&self, song: &Song) -> bool {
        let id = song.id.as_str();
        // Spotify plays its track URIs; Music has no such thing to script
        self.app() == Some("Spotify")
            && id.starts_with("spotify:")
            && self
                .tell(&format!("play track \"{}\"", id.replace('"', "")))
                .is_some()
    }
}

/// The media controls Windows shows on its volume flyout, which most players (Spotify,
/// browsers) fill in. They name the song but don't identify it, so a bookmark is matched
/// by title, artist and album, and `open` can't play one.
#[cfg(windows)]
impl Player {
    fn session(&self) -> windows_core::Result<Option<smtc::Session>> {
        // the app's id: "Spotify.exe", or for the Store's version its package
        for s in smtc::Manager::RequestAsync()?.join()?.GetSessions()? {
            let app = s.SourceAppUserModelId()?.to_string_lossy();
            if app.to_lowercase().contains(&self.needle) {
                return Ok(Some(s));
            }
        }
        Ok(None)
    }

    /// Run `f` on the player; false if there's none, or it says no.
    fn ask(
        &self,
        what: &str,
        f: impl Fn(&smtc::Session) -> windows_core::Result<windows_future::IAsyncOperation<bool>>,
    ) -> bool {
        let r = self.session().and_then(|s| match s {
            Some(s) => f(&s)?.join(),
            None => Ok(false),
        });
        r.unwrap_or_else(|e| {
            eprintln!("stemflow: couldn't {what} {}: {e}", self.needle);
            false
        })
    }

    /// Pause or play it, and wait until it has: Spotify says yes before it does either,
    /// and loses a play that comes while it's still pausing.
    fn set_playing(&self, on: bool) -> bool {
        let (what, want) = if on {
            ("play", smtc::Status::Playing)
        } else {
            ("pause", smtc::Status::Paused)
        };
        for _ in 0..3 {
            let sent = self.ask(what, |s| {
                if on {
                    s.TryPlayAsync()
                } else {
                    s.TryPauseAsync()
                }
            });
            if !sent {
                return false;
            }
            for _ in 0..10 {
                let now = self
                    .session()
                    .and_then(|s| s.map(|s| s.GetPlaybackInfo()?.PlaybackStatus()).transpose());
                if now.is_ok_and(|n| n == Some(want)) {
                    return true;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        }
        eprintln!("stemflow: {} didn't {what} when asked", self.needle);
        false
    }

    fn now_playing(&self) -> windows_core::Result<Option<Now>> {
        let Some(s) = self.session()? else {
            return Ok(None);
        };
        let song = s.TryGetMediaPropertiesAsync()?.join()?;
        let title = song.Title()?.to_string_lossy();
        let t = s.GetTimelineProperties()?;
        let len_ms = t.EndTime()?.duration / 10_000;
        if title.is_empty() || len_ms <= 0 {
            return Ok(None);
        }
        let playing = s.GetPlaybackInfo()?.PlaybackStatus()? == smtc::Status::Playing;
        let since_ms = if playing {
            ms_since(
                t.LastUpdatedTime()?.universal_time,
                std::time::SystemTime::now(),
            )
        } else {
            0
        };
        Ok(Some(Now {
            song: Song {
                title,
                artist: song.Artist()?.to_string_lossy(),
                album: song.AlbumTitle()?.to_string_lossy(),
                ..Default::default()
            },
            ms: (t.Position()?.duration / 10_000 + since_ms).min(len_ms),
            len_ms,
            playing,
        }))
    }
}

#[cfg(windows)]
mod smtc {
    pub use windows::Media::Control::{
        GlobalSystemMediaTransportControlsSession as Session,
        GlobalSystemMediaTransportControlsSessionManager as Manager,
        GlobalSystemMediaTransportControlsSessionPlaybackStatus as Status,
    };
}

/// Milliseconds from `then` (Windows' 100 ns ticks since 1601) to `now`. Players give
/// their position as of the last time they said, which can be a whole song ago.
#[cfg(windows)]
fn ms_since(then: i64, now: std::time::SystemTime) -> i64 {
    const TO_1970_MS: i64 = 11_644_473_600_000;
    if then <= 0 {
        return 0; // never said
    }
    let now = now
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as i64);
    (now + TO_1970_MS - then / 10_000).max(0)
}

#[cfg(windows)]
impl Source for Player {
    fn pause(&self) -> bool {
        self.set_playing(false)
    }
    fn play(&self) -> bool {
        self.set_playing(true)
    }
    fn now(&self) -> Option<Now> {
        self.now_playing().ok()?
    }
    fn seek(&self, ms: i64) -> bool {
        self.ask("seek", |s| s.TryChangePlaybackPositionAsync(ms * 10_000))
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
impl Source for Player {
    fn pause(&self) -> bool {
        false
    }
    fn play(&self) -> bool {
        false
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::time::{Duration, UNIX_EPOCH};

    #[test]
    fn position_age() {
        let ticks = |ms: i64| (11_644_473_600_000 + ms) * 10_000;
        let now = UNIX_EPOCH + Duration::from_millis(5_000);
        assert_eq!(ms_since(ticks(3_500), now), 1_500);
        assert_eq!(ms_since(ticks(6_000), now), 0);
        assert_eq!(ms_since(0, now), 0);
    }
}
