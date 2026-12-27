#!/usr/bin/env gjs
/* The loop window: the loop panel stemflow declares (D-Bus `LoopPanel()`,
 * src/loopdeck/panel.rs) and the loop drawn from `LoopView(bins)`, in a GTK 4 window
 * that stays open while you play. The extension's menu opens it (extension.js); it's a
 * program of its own because the shell's menus close on a click elsewhere.
 *
 * Every row of the panel is placed by its id in `PLACES`; one it doesn't know goes
 * under the rest, so a row added in Rust is never missing. Each kind of item is drawn
 * once, in `widget`: a Rust test checks there's a case for every kind. */
imports.gi.versions.Gtk = '4.0';
imports.gi.versions.Gdk = '4.0';
const { Gdk, Gio, GLib, GObject, Gtk, Pango } = imports.gi;
const ByteArray = imports.byteArray;
const System = imports.system;

imports.searchPath.unshift(GLib.path_get_dirname(System.programInvocationName));
const KINDS = imports.panelKinds.KINDS;
const { PLUM } = imports.palette;

const APP_ID = 'org.stemflow.LoopWindow';
const IFACE = `
<node>
  <interface name="org.stemflow.Control">
    <property name="LoopState" type="s" access="read"/>
    <method name="LoopPanel"><arg type="s" direction="out"/></method>
    <method name="LoopView"><arg type="u" direction="in"/><arg type="s" direction="out"/></method>
    <method name="LoopShare"><arg type="s" direction="in"/><arg type="s" direction="out"/></method>
    <method name="Send"><arg type="s" direction="in"/></method>
  </interface>
</node>`;
const ControlProxy = Gio.DBusProxy.makeProxyWrapper(IFACE);

/* Where a row goes: the title bar, the line on top, the "Bars" popover, the column on
 * the right, or a line of the middle (rows with the same number share it).
 * null: a setting, in the menu's gear (panel.rs SETUP_ROWS). */
const PLACES = {
    now: 'title', strip: 'title', info: 'top', hint: 'hint', beat: 'bars', actions: 'bars',
    view: 0, transport: 1, grab: 1, edit: 2, units: 2, speed: 3, pitch: 4, chips: 5, bookmarks: 'side',
    share: 'side', sync: 'side', qr: 'side', scan: 'side', pair: 'side', unpair: 'side', stems_only: null, mono: null,
};

const CSS = `
window, headerbar, popover contents { background: ${PLUM.ground}; color: ${PLUM.ink}; }
headerbar { border-bottom: 1px solid ${PLUM.button}; box-shadow: none; }
.side { background: ${PLUM.side}; border-left: 1px solid ${PLUM.button}; }
label.title { font-weight: bold; }
label.small, label.dim { font-size: 9pt; color: ${PLUM.soft}; font-weight: normal; }
label.caps { font-size: 8pt; font-weight: bold; color: ${PLUM.soft}; }
button { background: ${PLUM.button}; color: ${PLUM.ink}; border: none; box-shadow: none; text-shadow: none;
  border-radius: 6px; padding: 4px 10px; min-height: 22px; }
button:hover { background: ${PLUM.pressed}; }
button:disabled { background: ${PLUM.dim}; color: ${PLUM.faint}; }
button:checked, button.on { background: ${PLUM.green}; color: ${PLUM.dark}; }
button.accent:not(:disabled) { background: ${PLUM.live}; color: ${PLUM.dark}; }
button.flat, windowcontrols button { background: transparent; }
button.flat:hover { background: ${PLUM.button}; }
button.mark { padding: 4px 6px; }
button.icon { padding: 4px 5px; min-width: 16px; }
button.mark label { font-weight: normal; font-size: 9pt; }
entry { background: ${PLUM.dark}; color: ${PLUM.ink}; border: 1px solid ${PLUM.button}; box-shadow: none; }
scale trough { background: ${PLUM.track}; min-height: 8px; border-radius: 4px; border: none; }
scale highlight { background: ${PLUM.green}; min-height: 8px; border-radius: 4px; border: none; margin: 0; }
scale { min-height: 20px; padding: 6px 8px; }
scale slider { background: ${PLUM.ink}; border: none; box-shadow: none; min-width: 16px; min-height: 16px;
  margin: -4px; border-radius: 50%; }
`;

const rgb = c => [1, 3, 5].map(i => parseInt(c.slice(i, i + 2), 16) / 255);
const [GREEN, SOFT, LIVE, DARK] = [PLUM.green, PLUM.soft, PLUM.live, PLUM.dark].map(rgb);

function box(children, vertical = false, spacing = 6) {
    const b = new Gtk.Box({ spacing, orientation: vertical ? Gtk.Orientation.VERTICAL : Gtk.Orientation.HORIZONTAL });
    for (const c of children)
        b.append(c);
    return b;
}

function label(text, css, props = {}) {
    return new Gtk.Label({ label: text, css_classes: css ? [css] : [], xalign: 0, ellipsize: Pango.EllipsizeMode.END, ...props });
}

function button(text, act, props = {}) {
    const b = new Gtk.Button({ label: text, ...props });
    b.connect('clicked', () => act(b));
    return b;
}

/* `css` on or off. */
function mark(w, css, on) {
    if (on)
        w.add_css_class(css);
    else
        w.remove_css_class(css);
}

/* The waveform of the loop with a bar either side: a tick on every beat, numbered bar
 * lines, the ends and the playhead. Drag an end to move it (it snaps to the beats);
 * right-click or hold a beat to make it bar 1. */
const LoopView = GObject.registerClass(
class StemflowLoopView extends Gtk.DrawingArea {
    _init() {
        super._init({ hexpand: true, vexpand: true, content_height: 130 });
        this.onEdges = this.onBarOne = () => {};
        this.pic = null;
        this._drag = 0; // 0 none, 1 start, 2 end
        this._dragBeat = -1;
        this.set_draw_func((_a, cr, w, h) => {
            this._draw(cr, w, h);
            cr.$dispose();
        });
        const drag = new Gtk.GestureDrag({ button: 1 });
        drag.connect('drag-begin', (_g, x) => {
            const p = this.pic;
            if (!p)
                return;
            const [s, e] = [Math.abs(x - this._x(p.start)), Math.abs(x - this._x(p.end))];
            this._drag = s < 18 && s <= e ? 1 : e < 18 ? 2 : 0;
            this._dragBeat = -1;
        });
        drag.connect('drag-update', (g, dx) => {
            if (!this._drag)
                return;
            this._dragBeat = this._nearest(g.get_start_point()[1] + dx);
            this.queue_draw();
        });
        drag.connect('drag-end', () => {
            const [p, i] = [this.pic, this._dragBeat];
            if (p && i >= 0) {
                if (this._drag === 1 && i < p.b && i !== p.a)
                    this.onEdges(i, p.b);
                if (this._drag === 2 && i > p.a && i !== p.b)
                    this.onEdges(p.a, i);
            }
            this._drag = 0;
            this.queue_draw();
        });
        this.add_controller(drag);
        const barOne = x => {
            const i = this._nearest(x);
            if (i >= 0 && !this._drag)
                this.onBarOne(i);
        };
        const right = new Gtk.GestureClick({ button: 3 });
        right.connect('pressed', (_g, _n, x) => barOne(x));
        this.add_controller(right);
        const hold = new Gtk.GestureLongPress();
        hold.connect('pressed', (_g, x) => barOne(x));
        this.add_controller(hold);
        // over an end: it can be dragged
        const move = new Gtk.EventControllerMotion();
        move.connect('motion', (_c, x) => {
            const p = this.pic;
            const near = p && [p.start, p.end].some(f => Math.abs(x - this._x(f)) < 18);
            this.set_cursor_from_name(near || this._drag ? 'ew-resize' : null);
        });
        this.add_controller(move);
    }

    _x(f) {
        return f / (this.pic?.to || 1) * this.get_width();
    }

    _nearest(px) {
        let best = null;
        for (const b of this.pic?.beats ?? []) {
            if (!best || Math.abs(this._x(b[0]) - px) < Math.abs(this._x(best[0]) - px))
                best = b;
        }
        return best ? best[2] : -1;
    }

    set(pic) {
        this.pic = pic;
        this.queue_draw();
    }

    _draw(cr, w, h) {
        cr.setSourceRGB(...DARK);
        cr.rectangle(0, 0, w, h);
        cr.fill();
        const p = this.pic;
        if (!p)
            return;
        const x = f => f / (p.to || 1) * w;
        // the loop, with the end being dragged where it would land
        let [s, e] = [x(p.start), x(p.end)];
        const d = this._drag && p.beats.find(b => b[2] === this._dragBeat);
        if (d && this._drag === 1)
            s = x(d[0]);
        else if (d)
            e = x(d[0]);
        cr.setSourceRGBA(...GREEN, 0.13);
        cr.rectangle(s, 0, e - s, h);
        cr.fill();
        // the waveform, dimmer outside the loop
        const mid = 8 + h / 2;
        const bw = w / Math.max(p.peaks.length, 1);
        for (const inside of [false, true]) {
            cr.setSourceRGBA(...(inside ? GREEN : SOFT), inside ? 0.8 : 0.35);
            p.peaks.forEach((v, k) => {
                const px = k * bw;
                if ((px >= s && px < e) === inside) {
                    const a = Math.max(v * h * 0.4, 0.5);
                    cr.rectangle(px, mid - a, Math.max(bw - 1, 0.5), 2 * a);
                }
            });
            cr.fill();
        }
        // beats and bars, bars numbered from the loop's first bar line
        cr.setFontSize(11);
        let barNo = 0;
        for (const [f, bar, i] of p.beats) {
            const px = x(f);
            cr.setSourceRGBA(...SOFT, bar ? 0.7 : 0.25);
            cr.setLineWidth(1);
            cr.moveTo(px, bar ? 0 : h - 10);
            cr.lineTo(px, h);
            cr.stroke();
            if (bar && i >= p.a) {
                barNo++;
                if (i < p.b) {
                    cr.moveTo(px + 5, 13);
                    cr.showText(`${barNo}`);
                }
            }
        }
        // the ends, with a grip, and the playhead
        cr.setSourceRGB(...GREEN);
        for (const px of [s, e]) {
            cr.rectangle(px - 1.5, 0, 3, h);
            cr.rectangle(px - 5, mid - 14, 10, 28);
        }
        cr.fill();
        if (p.playing) {
            cr.setSourceRGB(...LIVE);
            cr.rectangle(x(p.playhead) - 1, 0, 2, h);
            cr.fill();
        }
    }
});

const lines = (j, k) => j[k] || [];

/* One item of the panel: `actor`, and `update(j)` to show its JSON. */
function widget(kind, win) {
    if (!KINDS.includes(kind))
        printerr(`stemflow: no such panel item: ${kind}`);
    let j = {};
    switch (kind) {
    case 'text': {
        const actor = label('', null, { hexpand: true });
        return {
            actor, update: x => {
                actor.label = actor.tooltip_text = x.text;
                actor.css_classes = x.style === 'normal' ? [] : [x.style];
            },
        };
    }
    case 'button': {
        const actor = button('', () => win.run(lines(j, 'send'), j.ask), { hexpand: true });
        return {
            actor, update: x => {
                j = x;
                actor.label = j.label;
                actor.sensitive = j.enabled;
                mark(actor, 'accent', j.accent);
                mark(actor, 'on', j.on === true);
            },
        };
    }
    case 'switch': {
        const actor = new Gtk.CheckButton();
        let quiet = false;
        actor.connect('toggled', () => quiet || win.run(lines(j, 'send')));
        return {
            actor, update: x => {
                j = x;
                actor.label = j.label;
                actor.tooltip_text = j.tip;
                quiet = true;
                actor.active = j.on;
                quiet = false;
            },
        };
    }
    case 'choice': {
        const title = label('', 'dim');
        const row = box([], false, 4);
        let buttons = [];
        return {
            actor: box([title, row]), update: x => {
                j = x;
                title.label = j.title;
                while (buttons.length < j.options.length) {
                    const i = buttons.length;
                    buttons.push(button('', () => win.run(lines(j.options[i], 'send'))));
                    row.append(buttons[i]);
                }
                buttons.forEach((b, i) => {
                    b.visible = i < j.options.length;
                    b.label = j.options[i]?.label ?? '';
                    mark(b, 'on', i === j.selected);
                });
            },
        };
    }
    case 'nudge': {
        const name = label('', 'caps', { xalign: 0.5 });
        const pair = box([
            button('◀', () => win.run(lines(j, 'back')), { hexpand: true }),
            button('▶', () => win.run(lines(j, 'forward')), { hexpand: true }),
        ], false, 4);
        const actor = box([name, pair], true, 3);
        actor.hexpand = true;
        return {
            actor, update: x => {
                j = x;
                name.label = j.label;
                actor.tooltip_text = j.note;
            },
        };
    }
    case 'slider': {
        const name = label('', null, { width_chars: 6 });
        const value = label('', null, { width_chars: 6, xalign: 1 });
        const scale = new Gtk.Scale({ hexpand: true, draw_value: false });
        let quiet = false;
        let held = 0; // when it was last moved: don't pull it back from under the pointer
        const put = v => {
            quiet = true;
            scale.set_value(v);
            quiet = false;
        };
        scale.connect('value-changed', () => {
            if (quiet)
                return;
            let v = Math.round(scale.get_value() / j.step) * j.step;
            if (j.snap !== null && Math.abs(v - j.snap) < 2 * j.step)
                v = j.snap;
            held = GLib.get_monotonic_time();
            win.run([j.send.replace('{v}', j.step >= 1 ? `${Math.round(v)}` : v.toFixed(2))]);
        });
        return {
            actor: box([name, scale, value], false, 8), update: x => {
                const first = j.max === undefined;
                j = x;
                name.label = j.label;
                value.label = j.text;
                if (first) {
                    quiet = true;
                    scale.set_range(j.min, j.max);
                    scale.set_increments(j.step, 5 * j.step);
                    quiet = false;
                }
                if (GLib.get_monotonic_time() - held > 5e5)
                    put(j.value);
            },
        };
    }
    case 'loop_view': {
        win.view.onEdges = (a, b) => win.run([j.edges.replace('{a}', `${a}`).replace('{b}', `${b}`)]);
        win.view.onBarOne = i => win.run([j.bar1.replace('{beat}', `${i}`)]);
        return { actor: win.view, update: x => (j = x) };
    }
    case 'share': {
        const actor = button('', b => win.share(j.send, () => {
            b.label = 'Copied';
            GLib.timeout_add(GLib.PRIORITY_DEFAULT, 1500, () => {
                b.label = j.label;
                return GLib.SOURCE_REMOVE;
            });
        }), { hexpand: true, tooltip_text: 'Copy a message with the loops, to send' });
        return {
            actor, update: x => {
                if (x.label !== j.label)
                    actor.label = x.label;
                j = x;
                actor.sensitive = j.enabled;
            },
        };
    }
    case 'qr': {
        const actor = new Gtk.DrawingArea({ hexpand: true, content_height: 145 });
        actor.set_draw_func((_, cr, w, h) => {
            const n = j.rows?.length;
            if (n) {
                // whole pixels a square, or a scanner sees seams
                const px = Math.max(1, Math.floor(Math.min(w, h) / n));
                const [x0, y0] = [Math.floor((w - n * px) / 2), Math.floor((h - n * px) / 2)];
                cr.setSourceRGB(1, 1, 1);
                cr.rectangle(x0, y0, n * px, n * px);
                cr.fill();
                cr.setSourceRGB(0, 0, 0);
                j.rows.forEach((r, y) => [...r].forEach((c, x) => {
                    if (c === '1')
                        cr.rectangle(x0 + x * px, y0 + y * px, px, px);
                }));
                cr.fill();
            }
            cr.$dispose();
        });
        return {
            actor, update: x => {
                const same = `${x.rows}` === `${j.rows}`;
                j = x;
                if (!same)
                    actor.queue_draw();
            },
        };
    }
    case 'scan': // (the phone's: its row is hidden here)
        return { actor: box([]), update: () => {} };
    case 'bookmarks': {
        let key = '';
        const title = label('', 'title');
        const search = new Gtk.SearchEntry();
        const list = box([], true, 2);
        const fill = () => {
            while (list.get_first_child())
                list.remove(list.get_first_child());
            const q = search.text.toLowerCase();
            let any = false;
            for (const g of j.groups) {
                const marks = g.marks.filter(m => !q || m.search.includes(q));
                if (!marks.length)
                    continue;
                any = true;
                list.append(label(g.title, 'dim', { margin_top: 8 }));
                for (const m of marks) {
                    const play = button('', () => win.run(m.play), { hexpand: true, css_classes: ['flat', 'mark'],
                        child: label(m.label), tooltip_text: m.label });
                    const icon = (name, tip, act) => {
                        const b = button('', act, { css_classes: ['flat', 'icon'], tooltip_text: tip });
                        b.icon_name = name;
                        return b;
                    };
                    const share = icon('edit-copy-symbolic', 'Copy a message with the loop, to send', () =>
                        win.share(m.share, () => {
                            share.icon_name = 'object-select-symbolic';
                            GLib.timeout_add(GLib.PRIORITY_DEFAULT, 1500, () => {
                                share.icon_name = 'edit-copy-symbolic';
                                return GLib.SOURCE_REMOVE;
                            });
                        }));
                    list.append(box([play, share,
                        icon('document-edit-symbolic', m.rename_ask.title, () => win.run(m.rename, m.rename_ask)),
                        icon('user-trash-symbolic', 'Delete the loop', () => win.run(m.delete))], false, 0));
                }
            }
            if (!any)
                list.append(label(j.groups.length ? j.no_match : j.empty, 'dim', { wrap: true, ellipsize: 0, margin_top: 8 }));
        };
        search.connect('search-changed', fill);
        const actor = box([title, search, new Gtk.ScrolledWindow({ child: list, vexpand: true,
            hscrollbar_policy: Gtk.PolicyType.NEVER })], true, 8);
        return {
            actor, update: x => {
                const k = JSON.stringify(x);
                if (k === key)
                    return;
                key = k;
                j = x;
                title.label = j.title;
                search.placeholder_text = j.search_hint;
                fill();
            },
        };
    }
    }
    return null;
}

class LoopWindow {
    constructor(app) {
        this.view = new LoopView();
        this._proxy = null;
        this._rows = [];
        this._shape = '';
        this._hasLoop = this._busy = this._loading = this._again = false;

        this._title = box([], true, 0);
        this._title.valign = Gtk.Align.CENTER;
        this._title.width_request = 200;
        this._player = box([]);
        const header = new Gtk.HeaderBar({ title_widget: this._title });
        header.pack_start(this._player);
        this._top = box([]);
        this._top.hexpand = true;
        this._bars = box([], true, 10);
        const bars = new Gtk.MenuButton({ label: 'Bars', tooltip_text: 'When the bar lines are off',
            popover: new Gtk.Popover({ child: this._bars }) });
        this._hint = box([]);
        this._main = box([], true, 12);
        this._body = box([box([this._top, bars]), this._hint, this._main], true, 8);
        for (const m of ['margin_top', 'margin_bottom', 'margin_start', 'margin_end'])
            this._body[m] = 16;
        this._body.hexpand = true;
        this._side = box([], true);
        this._side.width_request = 250;
        this._side.hexpand = false;
        this._side.hexpand_set = true;
        this._side.css_classes = ['side'];
        this._both = box([this._body, this._side], false, 0);
        this._away = label('', 'dim', { xalign: 0.5, wrap: true, ellipsize: 0, hexpand: true, vexpand: true });
        this._stack = new Gtk.Stack({ hhomogeneous: false, vhomogeneous: false });
        this._stack.add_named(this._both, 'panel');
        this._stack.add_named(this._away, 'away');

        this.win = new Gtk.ApplicationWindow({ application: app, title: 'stemflow loop', titlebar: header,
            child: this._stack, default_width: 830, default_height: 440 });
        this._show(null);

        Gio.bus_watch_name(Gio.BusType.SESSION, 'org.stemflow.Control', Gio.BusNameWatcherFlags.NONE,
            () => new ControlProxy(Gio.DBus.session, 'org.stemflow.Control', '/org/stemflow/Control', (p, err) => {
                if (err)
                    return printerr(`stemflow: ${err}`);
                this._proxy = p;
                p.connect('g-properties-changed', () => this.load());
                this.load();
            }),
            () => {
                this._proxy = null;
                this._show(null);
            });
        // the song's position isn't announced; the loop view moves with the playhead
        GLib.timeout_add(GLib.PRIORITY_DEFAULT, 1000, () => {
            this.load();
            return GLib.SOURCE_CONTINUE;
        });
        GLib.timeout_add(GLib.PRIORITY_DEFAULT, 50, () => {
            this._poll();
            return GLib.SOURCE_CONTINUE;
        });
    }

    /* Read the panel and show it: one read at a time, and once more if something
     * changed meanwhile. */
    load() {
        if (!this._proxy)
            return;
        if (this._loading) {
            this._again = true;
            return;
        }
        this._loading = true;
        this._proxy.LoopPanelRemote((res, err) => {
            this._loading = false;
            let panel = null;
            try {
                panel = err ? null : JSON.parse(res[0]);
            } catch (e) {}
            this._show(this._proxy ? panel : null);
            if (this._again) {
                this._again = false;
                this.load();
            }
        });
    }

    _poll() {
        if (this._busy || !this._hasLoop || !this._proxy)
            return;
        this._busy = true;
        this._proxy.LoopViewRemote(Math.max(40, Math.floor(this.view.get_width() / 3)), (res, err) => {
            this._busy = false;
            let pic = null;
            try {
                pic = err ? null : JSON.parse(res[0]);
            } catch (e) {}
            if (this._hasLoop)
                this.view.set(pic);
        });
    }

    /* Send `ls`, asking for a name first (`{name}` in them) if `ask`. */
    run(ls, ask = null) {
        const go = name => {
            for (const l of ls) {
                this._proxy?.SendRemote(name === null ? l : l.replace('{name}', () => name), (_r, err) => {
                    if (err)
                        this._error(err.message.replace(/^.*InvalidArgs: /, ''));
                    this.load();
                });
            }
        };
        if (ask)
            this._askName(ask, go);
        else
            go(null);
    }

    /* The message `line` asks for, to the clipboard. */
    share(line, done) {
        this._proxy?.LoopShareRemote(line, (res, err) => {
            if (err)
                return this._error(err.message.replace(/^.*InvalidArgs: /, ''));
            this.win.get_clipboard().set_content(Gdk.ContentProvider.new_for_value(res[0]));
            done();
        });
    }

    _error(text) {
        const d = new Gtk.MessageDialog({ transient_for: this.win, modal: true, text, buttons: Gtk.ButtonsType.CLOSE });
        d.connect('response', () => d.destroy());
        d.present();
    }

    _askName(ask, done) {
        const d = new Gtk.MessageDialog({ transient_for: this.win, modal: true, text: ask.title,
            secondary_text: ask.text, buttons: Gtk.ButtonsType.CANCEL });
        d.add_button(ask.ok, Gtk.ResponseType.OK);
        d.set_default_response(Gtk.ResponseType.OK);
        const entry = new Gtk.Entry({ text: ask.value, activates_default: true });
        d.get_message_area().append(entry);
        d.connect('response', (_d, r) => {
            // (a pasted message can have line breaks, and a line is what's sent)
            const name = entry.text.replace(/\s+/g, ' ').trim();
            d.destroy();
            if (r === Gtk.ResponseType.OK && name)
                done(name);
        });
        d.present();
        entry.grab_focus();
    }

    /* Show the panel (null: no looping, or stemflow is off): built once for its shape,
     * then updated. */
    _show(panel) {
        const rows = panel?.rows ?? [];
        this._stack.visible_child_name = rows.length ? 'panel' : 'away';
        this._player.visible = this._title.visible = rows.length > 0;
        this._away.label = this._proxy ? 'No looping: there is no beat model' : 'stemflow is off';
        this._hasLoop = false;
        if (!rows.length)
            return;
        const shape = rows.map(r => `${r.id}:${r.items.map(i => i.kind).join()}`).join('|');
        if (shape !== this._shape)
            this._build(rows, shape);
        const shown = new Set(rows.filter(r => !r.hidden).map(r => PLACES[r.id]));
        this._lines.forEach((l, k) => (l.visible = shown.has(k)));
        rows.forEach((r, k) => {
            const built = this._rows[k];
            if (!built)
                return;
            built.actor.visible = !r.hidden;
            if (r.id === 'view')
                this._hasLoop = !r.hidden;
            r.items.forEach((i, n) => built.widgets[n]?.update(i));
        });
        if (!this._hasLoop)
            this.view.set(null);
    }

    _build(rows, shape) {
        for (const r of this._rows) {
            if (r) {
                r.widgets.forEach(w => r.actor.remove(w.actor));
                r.actor.unparent();
            }
        }
        this._shape = shape;
        const places = { title: this._title, top: this._top, hint: this._hint, bars: this._bars,
            side: this._side };
        for (const l of this._lines ?? [])
            l.unparent();
        this._lines = [0, 1, 2, 3, 4, 5].map(() => box([], false, 16));
        for (const l of this._lines)
            this._main.append(l);
        this._rows = rows.map(r => {
            const place = PLACES[r.id];
            if (place === null)
                return null;
            const widgets = r.items.map(i => widget(i.kind, this));
            const actor = box(widgets.map(w => w.actor));
            if (r.id === 'strip')
                this._player.append(actor);
            else
                (places[place] ?? this._lines[place] ?? this._main).append(actor);
            if (r.id === 'units')
                actor.valign = Gtk.Align.END;
            if (place === 'side') {
                for (const m of ['margin_top', 'margin_bottom', 'margin_start', 'margin_end'])
                    actor[m] = 12;
                // the list takes the height; what's under it sits close
                if (r.id !== 'bookmarks')
                    actor.margin_top = 0;
                actor.vexpand = r.id === 'bookmarks';
                widgets[0].actor.hexpand = true;
            }
            return { actor, widgets };
        });
    }
}

GLib.set_prgname('stemflow loop'); // (what the top bar calls it)
GLib.set_application_name('stemflow loop');
const app = new Gtk.Application({ application_id: APP_ID });
const quit = new Gio.SimpleAction({ name: 'quit' });
quit.connect('activate', () => app.quit());
app.add_action(quit);
app.set_accels_for_action('app.quit', ['<Control>w', '<Control>q']);
let loop = null;
app.connect('activate', () => {
    if (!loop) {
        Gtk.Settings.get_default().gtk_application_prefer_dark_theme = true;
        const css = new Gtk.CssProvider();
        // (load_from_data wants the length too in some versions of GTK)
        if (css.load_from_string)
            css.load_from_string(CSS);
        else
            css.load_from_data(ByteArray.fromString(CSS));
        Gtk.StyleContext.add_provider_for_display(Gdk.Display.get_default(), css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION);
        loop = new LoopWindow(app);
    }
    loop.win.present();
});
app.run([]);
