/* stemflow — live bass isolation control, GNOME Shell 42.
 *
 * Talks to `stemflow live` over D-Bus (org.stemflow.Control) and starts/stops it as
 * the systemd user unit stemflow.service. All the audio logic, the loudness scale and
 * the remembered levels live in stemflow; this is a remote control.
 */
const { GObject, St, Gio, GLib, Clutter, Meta, Shell } = imports.gi;
const Main = imports.ui.main;
const PanelMenu = imports.ui.panelMenu;
const ExtensionUtils = imports.misc.extensionUtils;
const Me = ExtensionUtils.getCurrentExtension();
const Mix = Me.imports.mix;
const { PLUM } = Me.imports.palette;

const BUS_NAME = 'org.stemflow.Control';
const OBJ_PATH = '/org/stemflow/Control';
const UNIT = 'stemflow.service';
const WINDOW = 'org.stemflow.LoopWindow'; // loop-window.js, on the bus while it's open
const STEP = 0.1; // hotkey / scroll step on the -1..1 line

// The clef is a -symbolic icon tinted water-blue through CSS (yellow when the GPU
// falls behind); the leaf and drops sit on top in fixed colours. The OSD gets a
// pre-coloured version.
const CLEF = `color: ${PLUM.water};`;
const CLEF_WARN = `color: ${PLUM.warn};`;
const CLEF_DIM = `color: ${PLUM.water}; opacity: 0.5;`; // starting up
function gicon(name) {
    return Gio.icon_new_for_string(`${Me.path}/icons/${name}.svg`);
}
const icon = () => gicon('stemflow-light');

const IFACE = `
<node>
  <interface name="org.stemflow.Control">
    <property name="Balance" type="d" access="readwrite"/>
    <property name="Description" type="s" access="read"/>
    <property name="Model" type="s" access="readwrite"/>
    <property name="LoopState" type="s" access="read"/>
    <method name="MixPanel"><arg type="s" direction="out"/></method>
    <method name="Send"><arg type="s" direction="in"/></method>
    <method name="Toggle"><arg type="s" direction="in"/><arg type="d" direction="out"/></method>
    <method name="Nudge"><arg type="d" direction="in"/><arg type="d" direction="out"/></method>
  </interface>
</node>`;
const ControlProxy = Gio.DBusProxy.makeProxyWrapper(IFACE);

function systemd(method, onError = null) {
    Gio.DBus.session.call(
        'org.freedesktop.systemd1', '/org/freedesktop/systemd1',
        'org.freedesktop.systemd1.Manager', method,
        new GLib.Variant('(ss)', [UNIT, 'replace']), null,
        Gio.DBusCallFlags.NONE, -1, null,
        (conn, res) => {
            try {
                conn.call_finish(res);
            } catch (e) {
                if (onError)
                    onError(e.message);
                else
                    Main.notify('stemflow', `${method} failed: ${e.message}`);
            }
        });
}

/* The model stemflow will load on start: the one last picked, as the daemon
 * remembers it (~/.local/state/stemflow/model), or '' for its default. */
function lastModel() {
    try {
        const [, bytes] = GLib.file_get_contents(
            GLib.build_filenamev([GLib.get_user_state_dir(), 'stemflow', 'model']));
        return new TextDecoder().decode(bytes).trim();
    } catch (e) {
        return '';
    }
}

/* The unit's ActiveState ('active', 'activating', 'failed', 'inactive', …). */
function unitState(cb) {
    const sd = (path, iface, method, args, done) => Gio.DBus.session.call(
        'org.freedesktop.systemd1', path, iface, method, args, null,
        Gio.DBusCallFlags.NONE, -1, null, (conn, res) => {
            try {
                done(conn.call_finish(res).deep_unpack());
            } catch (e) {
                cb('inactive'); // not loaded: it isn't running
            }
        });
    sd('/org/freedesktop/systemd1', 'org.freedesktop.systemd1.Manager', 'GetUnit',
        new GLib.Variant('(s)', [UNIT]), ([path]) =>
            sd(path, 'org.freedesktop.DBus.Properties', 'Get',
                new GLib.Variant('(ss)', ['org.freedesktop.systemd1.Unit', 'ActiveState']),
                ([v]) => cb(v.deep_unpack())));
}

const Indicator = GObject.registerClass(
class StemflowIndicator extends PanelMenu.Button {
    _init() {
        super._init(0.0, 'stemflow');
        this._proxy = null;
        // From "on" until stemflow shows up on the bus (it does once its model has
        // loaded, 5-10 s): {since, model}. _startError: why the last start failed.
        this._starting = null;
        this._startError = '';
        this._startTimer = 0;

        this._icon = new St.Widget({ layout_manager: new Clutter.BinLayout(), y_align: Clutter.ActorAlign.CENTER });
        this._clef = new St.Icon({ gicon: gicon('stemflow-clef-symbolic'), style_class: 'system-status-icon', style: CLEF });
        this._icon.add_child(this._clef);
        this._icon.add_child(new St.Icon({ gicon: gicon('stemflow-accents'), style_class: 'system-status-icon' }));
        this.add_child(this._icon);
        this.connect('scroll-event', (_a, ev) => this._onScroll(ev));

        // The menu (mix.js): the mixer panel, as stemflow declares it. Its clef starts
        // and stops stemflow.
        this.menu.box.add_style_class_name('stemflow-menu');
        this._power = new St.Icon({ gicon: gicon('stemflow-clef-symbolic'), icon_size: 24 });
        this._mix = new Mix.MixSection(this.menu, this._power, {
            send: line => this._send(line),
            power: () => this.setRunning(!this._proxy && !this._starting),
            loopWindow: () => this._toggleWindow(),
        });
        this._panel = null;
        this._loading = this._again = false;
        this._windowOpen = false;
        this._windowWatch = Gio.bus_watch_name(Gio.BusType.SESSION, WINDOW, Gio.BusNameWatcherFlags.NONE,
            () => this._windowShown(true), () => this._windowShown(false));

        // The small print, the song and the like aren't announced: read them while shown.
        this.menu.connect('open-state-changed', (_m, open) => {
            if (open) {
                this._load();
                this._timer = GLib.timeout_add_seconds(GLib.PRIORITY_DEFAULT, 1, () => {
                    this._load();
                    return GLib.SOURCE_CONTINUE;
                });
            } else if (this._timer) {
                GLib.source_remove(this._timer);
                this._timer = 0;
            }
        });

        this._watch = Gio.bus_watch_name(Gio.BusType.SESSION, BUS_NAME, Gio.BusNameWatcherFlags.NONE,
            () => this._appeared(), () => this._vanished());
        this._sync();
    }

    _appeared() {
        new ControlProxy(Gio.DBus.session, BUS_NAME, OBJ_PATH, (proxy, err) => {
            if (err) {
                log(`stemflow: ${err}`);
                return;
            }
            this._proxy = proxy;
            this._stopStarting('');
            this._propsId = proxy.connect('g-properties-changed', () => this._load());
            this._sync();
            this._load();
        });
    }

    _vanished() {
        if (this._proxy && this._propsId)
            this._proxy.disconnect(this._propsId);
        this._proxy = this._panel = null;
        this._sync();
    }

    setRunning(on) {
        if (!on) {
            this._stopStarting('');
            systemd('StopUnit');
            return;
        }
        if (this._proxy || this._starting)
            return;
        this._startError = '';
        this._starting = { since: GLib.get_monotonic_time(), model: lastModel() };
        systemd('StartUnit', e => this._stopStarting(`Couldn't start: ${e}`));
        // Tick the elapsed time, and notice the service dying before it got going.
        this._startTimer = GLib.timeout_add_seconds(GLib.PRIORITY_DEFAULT, 1, () => {
            unitState(state => {
                const secs = (GLib.get_monotonic_time() - (this._starting?.since ?? 0)) / 1e6;
                if (this._starting && secs > 2 && (state === 'failed' || state === 'inactive'))
                    this._stopStarting("stemflow stopped while starting (journalctl --user -u stemflow)");
            });
            this._sync();
            return GLib.SOURCE_CONTINUE;
        });
        this._sync();
    }

    _stopStarting(err) {
        if (this._startTimer)
            GLib.source_remove(this._startTimer);
        this._startTimer = 0;
        this._starting = null;
        this._startError = err;
        this._sync();
    }

    _set(prop, v) {
        if (this._proxy)
            this._proxy[prop] = v;
    }

    /* A line of a panel's control: `mix ...` or `loop ...`. */
    _send(line) {
        if (!this._proxy)
            return this._osdOff();
        this._proxy.SendRemote(line, (_r, err) => {
            if (err)
                Main.notify('stemflow', err.message.replace(/^.*InvalidArgs: /, ''));
            this._load();
        });
    }

    /* Read the panel and show it: one read at a time (a change announces itself
     * property by property), and once more if something changed meanwhile. */
    _load() {
        if (!this._proxy || !this.menu.isOpen)
            return;
        if (this._loading) {
            this._again = true;
            return;
        }
        this._loading = true;
        this._proxy.MixPanelRemote((res, err) => {
            this._loading = false;
            if (!this._proxy || this._gone)
                return;
            this._panel = null;
            try {
                this._panel = err ? null : JSON.parse(res[0]);
            } catch (e) {}
            this._sync();
            if (this._again) {
                this._again = false;
                this._load();
            }
        });
    }

    /* The loop window is a program of its own (GTK: a menu can't stay open while you
     * play). */
    _toggleWindow() {
        if (this._windowOpen) {
            Gio.DBus.session.call(WINDOW, '/org/stemflow/LoopWindow', 'org.freedesktop.Application', 'ActivateAction',
                new GLib.Variant('(sava{sv})', ['quit', [], {}]), null, Gio.DBusCallFlags.NONE, -1, null, null);
            return;
        }
        this.menu.close();
        try {
            // (a launch context, so the window gets the focus)
            Gio.AppInfo.create_from_commandline(`gjs ${GLib.shell_quote(`${Me.path}/loop-window.js`)}`, 'stemflow',
                Gio.AppInfoCreateFlags.SUPPORTS_STARTUP_NOTIFICATION)
                .launch([], global.create_app_launch_context(0, -1));
        } catch (e) {
            Main.notify('stemflow', `Couldn't open the loop window: ${e.message}`);
        }
    }

    _windowShown(on) {
        this._windowOpen = on;
        this._sync();
    }

    nudge(step) {
        if (!this._proxy)
            return this._osdOff();
        this._proxy.NudgeRemote(step, () => this._osd());
    }

    // Solo or no bass (`name`), or back to where you were if already there.
    toggle(name) {
        if (!this._proxy)
            return this._osdOff();
        this._proxy.ToggleRemote(name, () => this._osd());
    }

    /* The loop's state (JSON from the daemon), or null: off, no beat model, or an
     * older daemon. */
    _loopState() {
        const j = this._proxy?.LoopState;
        if (!j)
            return null;
        try {
            return JSON.parse(j);
        } catch (e) {
            return null;
        }
    }

    /* Super+Alt+L: loop the last 4 bars, or back to live if a loop plays (or is
     * being found). */
    toggleLoop() {
        const l = this._loopState();
        if (!l)
            return this._proxy ? Main.notify('stemflow', 'No looping: no beat model') : this._osdOff();
        const live = l.playing || l.finding;
        this._send(live ? 'loop live' : 'loop 4');
        Main.osdWindowManager.show(-1, icon(), live ? 'Live' : 'Looping the last 4 bars', null);
    }

    _onScroll(ev) {
        const dir = ev.get_scroll_direction();
        if (dir === Clutter.ScrollDirection.UP || dir === Clutter.ScrollDirection.RIGHT)
            this.nudge(STEP / 2);
        else if (dir === Clutter.ScrollDirection.DOWN || dir === Clutter.ScrollDirection.LEFT)
            this.nudge(-STEP / 2);
        return Clutter.EVENT_STOP;
    }

    _osd(balance) {
        if (!this._proxy)
            return;
        const b = balance ?? this._proxy.Balance;
        // Description arrives with the property change; read it on the next tick.
        GLib.idle_add(GLib.PRIORITY_DEFAULT, () => {
            if (this._proxy)
                Main.osdWindowManager.show(-1, icon(), this._proxy.Description, (b + 1) / 2, 1);
            return GLib.SOURCE_REMOVE;
        });
    }

    _osdOff() {
        Main.osdWindowManager.show(-1, icon(), 'stemflow is off', null);
    }

    _sync() {
        const on = this._proxy !== null && this._proxy.Description !== null;
        const starting = !on && this._starting;
        // Off: the clef takes the bar's own colour (white); on: water-blue.
        this._clef.style = starting ? CLEF_DIM : on ? this._panel?.behind ? CLEF_WARN : CLEF : '';
        this._power.style = starting ? CLEF_DIM : on ? CLEF : 'opacity: 0.6;';
        if (on) {
            if (this._panel)
                this._mix.render(this._panel, this._windowOpen);
            else if (!this._loading)
                this._mix.off('This stemflow is older than its menu: cargo build --release, then stop and start it');
            return;
        }
        // Starting, or why it didn't: one line under the title.
        if (starting) {
            const secs = Math.floor((GLib.get_monotonic_time() - starting.since) / 1e6);
            this._mix.off(`Loading ${starting.model || 'the model'}… ${secs} s`);
        } else {
            this._mix.off(this._startError || 'Off: press the clef to start');
        }
    }

    destroy() {
        this._gone = true;
        if (this._timer)
            GLib.source_remove(this._timer);
        if (this._startTimer)
            GLib.source_remove(this._startTimer);
        Gio.bus_unwatch_name(this._watch);
        Gio.bus_unwatch_name(this._windowWatch);
        this._vanished();
        super.destroy();
    }
});

let indicator = null;
let settings = null;
const KEYS = ['slide-left', 'slide-right', 'toggle-solo', 'toggle-nobass', 'toggle-running', 'toggle-loop'];

function init() {
}

// The extension dir is a symlink into the repo, so a pull can bring new JS that
// reads a key the compiled schema (gschemas.compiled, built by install.sh, not
// tracked) doesn't have yet. GSettings aborts the whole gnome-shell process on
// an unknown key, so check them all first and refuse to load instead.

function enable() {
    settings = ExtensionUtils.getSettings();
    const missing = KEYS.filter(k => !settings.settings_schema.has_key(k));
    if (missing.length) {
        logError(new Error(`stemflow: compiled schema lacks ${missing.join(', ')}; ` +
            'rerun gnome/install.sh (glib-compile-schemas). Not loading.'));
        settings = null;
        return;
    }
    indicator = new Indicator();
    Main.panel.addToStatusArea('stemflow', indicator);
    const actions = {
        'slide-left': () => indicator.nudge(-STEP),
        'slide-right': () => indicator.nudge(STEP),
        'toggle-solo': () => indicator.toggle('solo'),
        'toggle-nobass': () => indicator.toggle('nobass'),
        'toggle-running': () => indicator.setRunning(!indicator._proxy && !indicator._starting),
        'toggle-loop': () => indicator.toggleLoop(),
    };
    for (const k of KEYS)
        Main.wm.addKeybinding(k, settings, Meta.KeyBindingFlags.NONE,
            Shell.ActionMode.NORMAL | Shell.ActionMode.OVERVIEW, actions[k]);
}

function disable() {
    if (!indicator)
        return;
    for (const k of KEYS)
        Main.wm.removeKeybinding(k);
    indicator.destroy();
    indicator = null;
    settings = null;
}
