# stemflow

Live bass isolation for whatever your Linux desktop is playing. Route Spotify (or
any app) through stemflow and hear just the bass line, a couple of seconds behind,
so you can learn it by ear.

It runs the bass specialist from [Demucs](https://github.com/facebookresearch/demucs)
`htdemucs_ft` through ONNX Runtime from Rust, with the STFT/iSTFT reimplemented to
match PyTorch's output (checked in CI).

```
app ──▶ [stemflow null sink] ──monitor──▶ stemflow ──▶ bass ──▶ your real output
                                           │
                       every hop: run the model on the last 7.8 s,
                       keep a slice `lookahead` before the end,
                       crossfade it onto the previous slice
```

## Requirements

- Linux with PipeWire (`pipewire-pulse`) or PulseAudio, plus `libpulse-dev` to build
- Rust (stable)
- [`uv`](https://github.com/astral-sh/uv) and `gh` for the one-time setup below
- An NVIDIA GPU for live use. On CPU one model run takes ~2.5 s, so live mode
  needs `--hop 3` or more.

## Setup

```bash
# ONNX Runtime from Microsoft's GitHub releases (+ CUDA 12 / cuDNN 9 libs for cuda)
tools/fetch-ort.sh cuda        # or: tools/fetch-ort.sh cpu

# One-time model export (CPU-only torch, ~1 GB venv). The default model is
# BS-RoFormer SW: its weights (enerjazzer/BS-ROFO-SW-Fixed on Hugging Face,
# config.yaml + model.ckpt) go in models/ext/bsrofo/, and the model class comes
# from ZFTurbo's Music-Source-Separation-Training.
tools/setup-export-env.sh
git clone --depth 1 https://github.com/ZFTurbo/Music-Source-Separation-Training tools/third_party/msst
(cd tools && .venv/bin/python -I export_bsrofo.py ../models/ext/bsrofo ../models)

cargo build --release --features cuda
./target/release/stemflow verify --sep bsrofo --device cuda   # Rust pipeline vs PyTorch
```

## Use

```bash
./target/release/stemflow live --device cuda
```

Press play in Spotify. stemflow moves Spotify's stream into its sink, and Ctrl-C
removes the sink, which puts Spotify back on your normal output.

If the output disappears while it plays (your buds disconnect), stemflow pauses the music
instead of carrying on through the speakers.

| flag | default | |
|---|---|---|
| `--grab NAME` | `spotify` | which app's streams to capture (substring of the app name) |
| `--hop S` | `1.0` | seconds of new audio per model run; compute must stay under this. Live, a model that needs longer gets longer |
| `--lookahead S` | `1.5` | future context per sample; more = cleaner but laggier |
| `--balance B` | last used, else `-1` | one line: `-1` bass solo, `0` full mix, `1` no bass (play-along) |
| `--bass P` / `--band P` | | set each level separately, in % of how loud it sounds (50 = half as loud) |
| `--window S` | `3` | BS-RoFormer context; longer needs more GPU memory, not more latency |
| `--output SINK` | default sink | where the bass plays |
| `--target STEM` | `bass` | the stem solo / full / remove act on: `vocals` (karaoke), `other`, `piano`, `lead_piano`, `comp_piano`, `guitar`, `lead_guitar`, `rhythm_guitar`, `drums` (`bsrofo` or `demucs`, and that stem's model file) |

Latency is about 3.5 s by default: lookahead (1.5) + two hops (2.0, as playback waits
for a second one before it starts). Started in the middle of a song, the model's first
run (0.3 s or so) comes on top, and the sound hardware always adds a little. The menu
shows it as measured while playing (without the hardware's part), and counts as dropouts
the silences you actually heard.
Level changes are applied as audio leaves for the speakers, so they're heard within
about 0.1 s. The last mix is remembered in `~/.local/state/stemflow/mix.json`.

### Pause and the media keys

Pause the music any way you like: a media key, your buds, the player's own button, or
stemflow's. What you hear stops at once, not when the pause has come through a few seconds
later, and play carries on from there, with what was already buffered. If you skip or seek
while it's paused, what was buffered is dropped.

While a loop plays, the same key pauses the loop where it is, and plays it on. The player is
paused under a loop, so pressing Play in the player itself does that too; **Live** (or picking
another song) is the way out of the loop.

stemflow doesn't grab the keys on a computer. They go to the player as always, and stemflow hears
the player fall silent (or start) and asks it whether it was paused. On the phone, Android
gives the headphones' buttons to the app that last started playing, so during a loop
stemflow takes them itself (it needs notification access for that). This all comes with
the loop deck, so it needs the beat model (see [Beat click](#beat-click)).

### Karaoke and other stems

`--target vocals` swaps BS-RoFormer SW's bass head for its vocals head. Everything
else stays the same: the balance runs from vocals solo to no vocals, and the
D-Bus `Bass` property and the "nobass" hotkey now mean the vocals (the `Target`
property says which stem it is). It costs the same as bass (0.62 s per 1 s hop on
an RTX 4060 laptop). Export the head once:

```bash
(cd tools && .venv/bin/python -I export_bsrofo.py ../models/ext/bsrofo ../models vocals)
./target/release/stemflow verify --sep bsrofo --device cuda --target vocals
./target/release/stemflow live --device cuda --target vocals --balance 1
```

The same goes for SW's other heads: `other` (what's left without bass, drums, vocals,
piano and guitar, which in a jazz combo is the horns), `piano`, `guitar` and `drums`.
A model file's suffix names its stem (`bsrofo_sw_other.onnx`), and the menu offers the
instruments there is a model for.

### The mixer

The menu (Mac and GNOME) has a strip per instrument that's split out: its level (0–200%,
with a notch at the original level), mute (**M**) and solo (**S**). The coloured dot puts
an instrument back into the band, at once; the names under "In the band" split one out.
Nobody picks a model for that: stemflow runs the one that splits out what you asked for
with the fewest other stems, and of two alike the one you used last. That takes a few
seconds to load, unless the model running has the instrument already. When no model has
them all, the new instrument wins and the menu says what went back into the band. On a
Mac it only uses BS-RoFormer models that have a Core ML package. The gear can still run a
given model.

It's all in `src/mixer.rs`: the panel is declared there once, both UIs draw it, and tests
hold that every command has a control and every field is drawn. `mix panel` on the control
socket (or D-Bus `MixPanel`) reads it and `mix ...` lines (D-Bus `Send`) change it. The mix
is remembered in `~/.local/state/stemflow/mix.json`.

To look at the UIs without audio or models: `tools/ui-demo.py` serves sample scenes on the
session bus for GNOME, and `Stemflow --snapshot <dir> tools/ui-demo.json` draws the Mac's
as PNGs (CI does, as the `mac-ui` artifact).

### Lead and rhythm guitar

`lead_guitar` and `rhythm_guitar` split the guitar: a fine-tune of SW (trained on bandstand
takes of a lead guitar over a rhythm guitar through many amp and effect rigs,
`out/scripts/pianolr_train.py`) whose lead head finds the lead and whose whole-guitar head minus
the lead is the rhythm. It retrained SW's last 4 layers, so its export branches after SW's
shared layers; its stems can share a pass with SW's own (`bass,lead_guitar`). Export from the
checkpoint (lead and rhythm as one two-stem model, each with its own level in the menu, or one
at a time):

```bash
(cd tools && .venv/bin/python -I export_bsrofo.py ../models/ext/bsrofo ../models lead_guitar,rhythm_guitar --finetune <heads_best.pt>)
(cd tools && .venv/bin/python -I export_bsrofo.py ../models/ext/bsrofo ../models lead_guitar --finetune <heads_best.pt>)
./target/release/stemflow verify --sep bsrofo --device cuda --target lead_guitar
(cd tools && .venv/bin/python -I export_bsrofo_coreml.py ../models/ext/bsrofo ../models lead_guitar,rhythm_guitar 3 --finetune <heads_best.pt>)
```

On an M5 the Core ML package takes 0.24 s per 1 s hop (p99 0.25 s), within 56 dB of the CPU
output; the two-stem package costs the same as one stem.

### Piano lead and chords

`lead_piano` and `comp_piano` split the piano into its melody and its chords: fine-tunes of SW
on bandstand piano takes (`out/scripts/pianolr_train*.py`). A checkpoint trains one head: the
lead, with the chords as SW's piano minus it, or (`comp_primary`) the chords, with the lead as
SW's piano minus them. Without a whole-piano head of its own, the whole piano is SW's stock piano
head on SW's own last layers. Export and verify as for the guitar, e.g.

```bash
(cd tools && .venv/bin/python -I export_bsrofo.py ../models/ext/bsrofo ../models lead_piano,comp_piano --finetune <heads_best.pt>)
./target/release/stemflow verify --sep bsrofo --device cuda --target comp_piano
```

For the phone, `android/tools/export_bsrofo_litert.py` takes the same `--finetune`.

### Every instrument at once

A model holds up to eight stems, which is every instrument: bass, vocals, drums, lead and
rhythm guitar, piano lead and chords, and the rest. `--finetune` goes in once per fine-tune,
and each adds its own retrained layers after the ones it shares with SW:

```bash
(cd tools && .venv/bin/python -I export_bsrofo.py ../models/ext/bsrofo ../models \
  bass,vocals,drums,lead_guitar,rhythm_guitar,lead_piano,comp_piano,other \
  --finetune <guitar heads.pt> --finetune <piano heads.pt>)
```

The Core ML and phone exporters take the same arguments. The menu calls it "every instrument";
it runs when no smaller model has all the instruments you've split out. On an RTX 4060 laptop a
run takes 1.08 s (0.84 s for bass, vocals and the piano's two), so stemflow gives it 1.3 s of
music at a time, for about 0.6 s more delay. The loop buffer keeps
every stem, so with this model it takes about 240 MB (130 MB with four stems).

### Beat click

`stemflow live` can mix a click into what you hear on every beat (higher on bar 1), to judge the beat tracking that bar-snapped looping will build on. It needs `models/beats/beat_this_final0_1500.onnx`: Beat This! (CPJKU, MIT), exported by

```bash
tools/.venv/bin/python -I tools/export_beat_this.py models/beats tools/.venv-gpu/lib/python3.10/site-packages
```

Switch it on from the menu's gear ("Click on every beat") or `busctl --user set-property org.stemflow.Control /org/stemflow/Control org.stemflow.Control Click b true`. `Meter` (beats per bar, 0 = auto) and `Feel` (0.5 half time, 1, 2 double time) set the bar lines and the beat; `Beats` says what the tracker found. Every 3 s it re-analyses the last 30 s of input (about 0.35 s on the GPU while separating). The input runs ahead of what you hear by the separator's lookahead, so the click comes from audio already analysed. A change of tempo or meter has to show up three times in a row (9 s) before the click follows it. `stemflow file --click in.wav out.wav` renders the same thing to a file.

### Looping

With the beat model in place, `stemflow live` can loop what you just heard, snapped to
the bars, from the menu's buttons and the loop window (Mac and GNOME: it stays open while
you play), or Android's Loops tab:

- **1 bar · 2 · 4 · 8 bars** loop the last bars heard (`⌃⌥L` / `Super+Alt+L`: 4, or
  back to live); while a loop plays they resize it. **Live** goes back.
- The **loop view**: the waveform with a bar either side, a tick on every beat,
  numbered bar lines and the playhead. Drag an end to move it (it snaps to the
  beats); right-click or hold a beat (or ⌃-click it on the Mac) to make
  it bar 1.
- **Beat · Bar · Phrase** sets what the edits step by; **Start**, **Move** (the whole
  loop, same length) and **End** move earlier ◀ or later ▶ by that much.
- **Meter** and **feel** (under **Bars**) re-find the bars; **Speed** (40–120%), **Pitch** (±12
  semitones), **Keep pitch**, **Click**, and **From the top**.
- With the player's song position (MPRIS on Linux; Spotify or Music over AppleScript
  on macOS), stemflow maps the buffer to song time, as the Android app does:
  - the song plays on, unheard, until the next phrase is buffered, then pauses, so
    moving the loop into it is instant;
  - moving or extending the loop past what was buffered seeks the player there and
    plays it through (the old loop keeps playing meanwhile);
  - **Repair** plays the loop's part of the song again and lays the loop on that;
  - **Save…** keeps the loop as a bookmark (`~/.local/state/stemflow/bookmarks.json`,
    the Android app's format), and **Bookmarks** lists them by song, with search:
    pick one to go back there (the player seeks a few seconds before it and the loop
    comes back with its bars), or rename or delete it.
  - **Show code** on one device and **Enter code…** on the other pair them, once (the
    phone can scan it instead: **Scan a computer's code**); after that the saved loops are the same on both whenever stemflow is open on the same
    Wi-Fi: saved, renamed and deleted loops all follow. See [Loops on your other
    devices](#loops-on-your-other-devices).
  - The copy button by a loop (on the phone, hold it and pick **Share**) gives a message with a code in it, to text to
    yourself or a friend; **Paste code…** takes the whole message. **Share all** puts
    every loop in one.
- **Stems only when looping** plays the plain mix while live and separates only
  what you loop, to save power.

While a loop plays stemflow pauses the app it captures (MPRIS on Linux; Spotify or
Music over AppleScript on macOS, which asks once whether stemflow may control it), so
"Live" carries on from the loop, through what was buffered after it, and the app
plays again. If the app can't be paused, "Live" jumps straight back to the live
stream.

The same commands go over the socket (`loop 4`, `loop live`, `loop top`,
`loop move <start beats> <end beats>`, `loop unit beat|bar|phrase`, `loop edges <a> <b>`,
`loop bar1 <beat>`, `loop meter 3`, `loop feel 0.5`, `loop speed 0.75`, `loop pitch -2`,
`loop keep_pitch off`, `loop click on`, `loop repair`, `loop save <name>`,
`loop recall <created>`, `loop pair`, `loop join <code>`, `loop unpair`, `loop paste <message>`, `loop playpause`, `loop stems_only on`; `loop view <bins>`
returns the loop for drawing, `loop panel` the panel, `loop share <created>|all` the
message) and D-Bus (`Loop`, `LoopView`,
`LoopPanel`, with the state as JSON in `LoopState`).

#### Loops on your other devices

`src/sync.rs` keeps the bookmarks of paired devices (phone, Mac, Linux) the same,
straight between them over the local network, encrypted; there's no server or account.

- It's on the network only while a code is shown or something is paired. macOS asks
  once whether Stemflow may find devices on the local network: allow it. A firewall
  needs UDP and TCP port 47815 open.
- Players and capture run a little early or late, each device its own way. The first
  time a loop from another device is played, stemflow finds its beats in what it hears
  and keeps the difference on this device (`hereMs`), so it lands on the beat.
- The later change wins when a loop was changed on both. Deleted loops are remembered in
  `bookmarks-gone.json`, so they don't come back; the pairings are in `sync.json`.
- A loop plays when this device's player has the song: Spotify's tracks have the same id
  everywhere.

The loop panel is declared once, in `src/loopdeck/panel.rs`: rows of items (text,
button, switch, choice, nudge, slider, loop view, share, bookmarks) that send `loop ...`
lines, which parse into one `Command` enum. The Mac and GNOME loop windows and the Android
app's Loops and Bookmarks tabs only draw what the panel says, and the Android app runs
the same deck through JNI (`android/core/src/deck.rs`). A test fails if a command has
no control, and it regenerates `PanelKinds.swift`, `panelKinds.js` and `PanelKinds.kt`,
so a new kind of item doesn't build on the Mac until `Loop.swift` draws it, nor on
Android until `LoopPanel.kt` does (Swift's `switch` and Kotlin's `when` are
exhaustive; CI compiles the Kotlin with `android/tools/kotlin-check.sh`), and fails the
test until `loop-window.js` does.

The loop itself is one state machine (`src/loopdeck/core.rs`). `src/loopdeck/sim.rs`
runs it against a fake player and clock on click tracks, with scripted tests for
bugs heard live and random sessions checked against invariants (`SIM_CASES=500
cargo test random_sessions` for a longer run, `SIM_TRACE=1` to print what happens).

## macOS (Apple Silicon)

Tested on an M5 MacBook Pro (macOS 26). Live mode taps the app with a Core Audio
process tap (macOS 14.2+), which also mutes it on the speakers while stemflow runs,
and plays the result through a private aggregate device on your output. Both belong
to the stemflow process, so Ctrl-C or a crash gives the app its sound back.

```bash
tools/fetch-ort.sh cpu          # osx-arm64 ONNX Runtime, CoreML provider included
tools/setup-export-env.sh       # then export the models as above
cargo build --release -p stemflow -p stemflow-tray
./target/release/stemflow passthrough      # no model: Spotify -> tap -> speakers, levels per second
./target/release/stemflow live             # CPU
./target/release/stemflow live --device coreml
```

- The first run asks for **System Audio Recording** permission for the app you started
  stemflow from (Terminal, iTerm, ...). Without it the tap hears silence, and stemflow
  says so once the app is playing. Over ssh there's no prompt: add the terminal (or
  `/usr/libexec/sshd-keygen-wrapper`) under System Settings > Privacy & Security >
  Screen & System Audio Recording.
- `--grab` matches the bundle id or executable name (`spotify` catches Spotify's
  audio helper). `--output` takes a device name or UID.
- Without `--output` it plays to the Mac's current output and follows it when it changes.
  If the app plays but stemflow hears nothing for about 6 s (after a sleep, say), it
  reopens its route by itself and logs why.
- Audio runs at the output device's rate (often 48 kHz) and is resampled to and from
  44.1 kHz around the pipeline.
- `--device coreml` hands what Core ML can run to the GPU / Neural Engine. The first
  load compiles the model and caches it next to the `.onnx` file. On an M5, htdemucs_ft
  takes 0.35 s per 7.8 s window this way (1.7 s on the CPU), but part of it stays on
  the CPU (~75% of a core live).
- Converted straight to Core ML, Demucs runs entirely on the GPU: 0.12 s per window,
  a tenth of the CPU time and about an eighth of the energy of the route above, at
  53 dB SDR against the CPU output. stemflow uses the package when it's there:

  ```bash
  (cd tools && .venv/bin/python -I export_htdemucs_coreml.py ../models bass)
  ```

  It's pinned to the GPU: with the Neural Engine allowed, Core ML garbles the fp16
  model. `STEMFLOW_COREML_UNITS=gpu|ane|all` overrides the choice for experiments.
- BS-RoFormer needs a Core ML package of its own: ONNX Runtime's Core ML route runs it
  slower than the CPU (2.5 s per 3 s window, too slow for live). Converted directly
  and run on the GPU it takes 0.32 s (p99 0.52 s) on an M5, within 0.1% of the CPU
  output (59 dB SDR):

  ```bash
  (cd tools && .venv/bin/python -I export_bsrofo_coreml.py ../models/ext/bsrofo ../models bass 3)
  ```

  That writes `models/bsrofo_sw_bass.t259.mlpackage` for the 3 s window (one package
  per `--window`; add `fp32` for an exact but 2.5x slower one). The first run compiles
  it in a few seconds and caches the result.
- On macOS, `live` defaults to `--device coreml`, and to BS-RoFormer when its package
  for the window is there, else `--sep demucs`.

### The app

```bash
cargo build --release
macos/install.sh            # builds ~/Applications/Stemflow.app and opens it (--login: start at login)
```

The same mixer and loop window as on GNOME; the clef in the panel starts and stops
stemflow, and the model and beat click are behind the gear. It starts `stemflow live` itself (flags from
`STEMFLOW_ARGS` in `~/.config/stemflow/env`, log in `~/Library/Logs/stemflow.log`), so
the recording permission is asked for "Stemflow". It's in the Dock and ⌘-Tab too:
clicking the Dock icon opens the loop window or brings it in front of your other windows,
and right-clicking it starts or stops stemflow. Scrolling on the icon moves the mix.
Hotkeys use ⌃⌥ where GNOME uses Super (⌘[ and ⌘] are Back and Forward in Mac apps):

| key | |
|---|---|
| `⌃⌥[` / `⌃⌥]` | toward bass solo / toward play-along |
| `⌃⌥\` | bass solo, or back to where you were |
| `⌃⌥⇧\` | no bass (play-along), or back |
| `⌃⌥B` | start / stop |
| `⌃⌥L` | loop the last 4 bars, or back to live |

### Control socket

Every platform also serves the controls on a Unix socket, one request per line and
the whole state back as JSON (`src/socket.rs` has the list):

```bash
echo "snap solo" | nc -U ~/Library/Application\ Support/stemflow/control.sock   # Linux: $XDG_RUNTIME_DIR/stemflow.sock
```

## Windows (in progress)

Needs Windows 10 2004 or later. It builds, plays an app through stemflow and runs models on
the CPU, and on NVIDIA GPUs with `tools/fetch-ort.sh cuda` and `--features cuda`, as on Linux
(BS-RoFormer takes 0.50 s per 1 s hop on an RTX 4060 laptop). Loops pause and seek the player through
Windows' media controls, which can't open a bookmarked song. In Git Bash:

```bash
tools/fetch-ort.sh cpu
cargo build --release -p stemflow -p stemflow-tray
./target/release/stemflow passthrough      # no model: Spotify -> stemflow -> speakers
```

Windows can record one app, but not take it off the speakers, and a muted app records as
silence. So while stemflow runs it turns the app down by 100 dB in the volume mixer, which
nobody hears, and turns its own copy up by as much. (`stemflow mute-test` shows what a
recording hears in each case.) If you change the app's volume in the mixer meanwhile, the
copy follows, and the app gets its volume back when stemflow stops. Windows remembers that
volume, so if stemflow was killed the app stays silent until stemflow next runs, or:

```bash
stemflow restore      # --grab for an app other than Spotify
```

`target/release/stemflow-tray.exe` (`tray/`) is the tray app, with the same mixer and loop
window as the Mac's and GNOME's, drawn from what stemflow declares. It needs
Rust 1.96 to build. It starts the `stemflow.exe` next to it, with flags from `STEMFLOW_ARGS` in
`%LOCALAPPDATA%\stemflow\env` and the log in `stemflow.log` there. The hotkeys are the Mac's, with
Ctrl+Alt for ⌃⌥. It also builds on Linux, without the icon and the hotkeys, to test its windows:

```bash
cargo test -p stemflow-tray -- --include-ignored     # pictures in target/tray
```

The control socket is `%LOCALAPPDATA%\stemflow\control.sock`. Windows redirects that folder for
anything started from a Store app (a terminal inside the Claude app, say), and sockets don't
work there: set `STEMFLOW_SOCKET` to a path in `%TEMP%`, for example.

## GNOME Shell extension (GNOME 42)

```bash
gnome/install.sh     # systemd user unit + extension; then reload the shell
```

A top-bar menu to start/stop stemflow and move the mix, plus hotkeys:

| key | |
|---|---|
| `Super+[` / `Super+]` | toward bass solo / toward play-along |
| `Super+\` | bass solo, or back to where you were |
| `Super+Shift+\` | no bass (play-along), or back |
| `Super+Alt+B` | start / stop |
| `Super+Alt+L` | loop the last 4 bars, or back to live |

The menu is the mixer (above) with the loop's buttons; "Show the loop window" opens the
rest of the loop's controls in a GTK window (`loop-window.js`, run with `gjs`). Scrolling on
the icon moves the mix too. stemflow also serves `org.stemflow.Control` on the
session bus (`busctl --user introspect org.stemflow.Control /org/stemflow/Control`),
and the unit takes extra flags from `~/.config/stemflow/env`
(`STEMFLOW_ARGS="--grab firefox"`).

To try settings offline and see whether they'd keep up live:

```bash
ffmpeg -i track.flac -ar 44100 track.wav
./target/release/stemflow file --device cuda track.wav bass.wav
```

On an RTX 4060 Laptop GPU, BS-RoFormer takes 0.62 s per 3 s window, which keeps up
with a 1 s hop. Windows of 5 s and up run out of the 8 GB in fp32.

## Notes

- **Snap Spotify on Ubuntu 22.04 with PulseAudio:** recent snaps talk to PipeWire
  directly and fail with "can't play current song" when PipeWire isn't the audio
  server. Either switch to `pipewire-pulse`, or run `sudo snap disconnect spotify:pipewire`.
- Only the separated audio is played back; nothing is recorded or saved in live mode.
  Saving streamed audio would go against most streaming services' terms.
- **Audio is stereo in and stereo out**, on every platform. The models were trained on pop
  mixes with the bass in the centre, and htdemucs_ft can miss bass panned hard to one side
  (some wide 1960s stereo, such as the Oscar Peterson Trio's *Night Train*).
- Bowed (arco) bass is mostly missed by both models; there's very little of it in
  their training data.
- The model is swappable behind the `Separator` trait in `src/model.rs`.

## Other models

BS-RoFormer SW won blind listening rounds against all of these. `--sep demucs`
runs htdemucs_ft (export with `export_htdemucs.py`; 0.33 s per 7.8 s window).

`--sep scnet` runs SCNet XL IHF (from ZFTurbo's Music-Source-Separation-Training,
Multisong bass SDR 11.94 vs 11.96 for htdemucs_ft). It takes 1.44 s per 11 s window
on an RTX 4060, so it needs `--hop 2` or more. Export it with:

```bash
git clone --depth 1 https://github.com/ZFTurbo/Music-Source-Separation-Training tools/third_party/msst
(cd tools && .venv/bin/python -I export_scnet.py ../models)
./target/release/stemflow verify --sep scnet --device cuda
```

`--sep ensemble` averages both models. In fp32 the two need about 3 GB + 5 GB of GPU
memory, so it doesn't fit on an 8 GB card yet. Since streaming is linear,
`tools/make_ab.py` builds the exact ensemble output offline from the two single-model
runs, mixed into a blind A/B/C listening set.

## License

MIT. Demucs and its pretrained weights are by Meta AI Research, under MIT. This repo
doesn't redistribute the weights; the export script downloads them.
