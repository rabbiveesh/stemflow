/* The menu's contents: the mixer panel stemflow declares (D-Bus `MixPanel()`,
 * src/mixer.rs), drawn. A strip per instrument that's split out, what's left in the
 * band to split out, the loop's buttons, and the settings behind the gear. The texts,
 * colours and the lines the controls send (`Send(line)`) all come from stemflow; a
 * Rust test checks that every field of the panel is read here. */
const { GLib, GObject, St, Clutter } = imports.gi;
const PopupMenu = imports.ui.popupMenu;
const Me = imports.misc.extensionUtils.getCurrentExtension();
const { PLUM } = Me.imports.palette;

const WIDTH = 320;

function rgb(hex) {
    return [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255);
}

/* A non-reactive menu row holding `child` (reactive children still get events). */
function holder(child) {
    const item = new PopupMenu.PopupBaseMenuItem({ activate: false, reactive: false, can_focus: false });
    item.setOrnament(PopupMenu.Ornament.HIDDEN); // (its room, too)
    item.style = 'padding: 2px 14px;';
    item.add_child(child);
    return item;
}

function box(children, vertical = false) {
    const b = new St.BoxLayout({ x_expand: true, vertical, style_class: 'stemflow-row' });
    for (const c of children)
        b.add_child(c);
    return b;
}

function button(label, style_class, act) {
    const b = new St.Button({ label, style_class, can_focus: true, y_align: Clutter.ActorAlign.CENTER });
    b.connect('clicked', () => act(b));
    return b;
}

/* An instrument's level: one thick bar with its name and its % inside. It runs to
 * `max`, with the original level (1) at a notch, `knee` of the way along. */
var LevelBar = GObject.registerClass(
class StemflowLevelBar extends St.Widget {
    _init(onChange) {
        super._init({
            layout_manager: new Clutter.BinLayout(), reactive: true, can_focus: true, track_hover: true,
            x_expand: true, height: 26, accessible_role: imports.gi.Atk.Role.SLIDER,
        });
        this._onChange = onChange;
        this._j = null;
        this._level = 1;
        this._grab = null;
        this._moved = 0; // when: for a moment, what stemflow says may be older
        this._area = new St.DrawingArea({ x_expand: true, y_expand: true });
        this._area.connect('repaint', a => this._draw(a));
        this.add_child(this._area);
        const label = align => new St.Label({
            style_class: 'stemflow-level', x_expand: true, x_align: align, y_align: Clutter.ActorAlign.CENTER,
        });
        this._name = label(Clutter.ActorAlign.START);
        this._value = label(Clutter.ActorAlign.END);
        this.add_child(this._name);
        this.add_child(this._value);
        this.connect('destroy', () => this._release());
    }

    get dragging() {
        return this._grab !== null;
    }

    update(j, max, knee) {
        this._j = j;
        [this._max, this._knee] = [max, knee];
        this._name.text = j.label;
        this.accessible_name = j.label;
        const fresh = GLib.get_monotonic_time() - this._moved > 4e5;
        this._show(...!this.dragging && fresh ? [j.level, j.text] : [this._level, this._value.text]);
    }

    _show(level, text) {
        this._level = level;
        this._value.text = this._j.loading ? 'loading…' : text;
        this.opacity = this._j.heard && !this._j.loading ? 255 : 110;
        this._area.queue_repaint();
    }

    _pos(v) {
        return v <= 1 ? v * this._knee : this._knee + (v - 1) / (this._max - 1) * (1 - this._knee);
    }

    _set(v) {
        v = Math.min(Math.max(v, 0), this._max);
        this._show(v, `${Math.round(v * 100)}%`);
        this._moved = GLib.get_monotonic_time();
        this._onChange(v);
    }

    _at(ev) {
        const [ok, x] = this.transform_stage_point(...ev.get_coords());
        if (!ok || !this._j || this._j.loading)
            return;
        const p = Math.min(Math.max(x / this.width, 0), 1);
        const k = this._knee;
        this._set(Math.abs(p - k) < 0.02 ? 1 : p < k ? p / k : 1 + (p - k) / (1 - k) * (this._max - 1));
    }

    _release() {
        this._grab?.dismiss();
        this._grab = null;
    }

    vfunc_button_press_event() {
        const ev = Clutter.get_current_event();
        if (ev.get_button() !== 1 || this._grab)
            return Clutter.EVENT_PROPAGATE;
        this._grab = global.stage.grab(this);
        this._at(ev);
        return Clutter.EVENT_STOP;
    }

    vfunc_motion_event() {
        if (this._grab)
            this._at(Clutter.get_current_event());
        return this._grab ? Clutter.EVENT_STOP : Clutter.EVENT_PROPAGATE;
    }

    vfunc_button_release_event() {
        this._release();
        return Clutter.EVENT_STOP;
    }

    vfunc_scroll_event() {
        const dir = Clutter.get_current_event().get_scroll_direction();
        const d = { [Clutter.ScrollDirection.UP]: 0.05, [Clutter.ScrollDirection.DOWN]: -0.05 }[dir];
        if (d && !this._j?.loading)
            this._set(this._level + d);
        return Clutter.EVENT_STOP;
    }

    vfunc_key_press_event(ev) {
        const d = { [Clutter.KEY_Right]: 0.05, [Clutter.KEY_Left]: -0.05 }[ev.keyval];
        if (!d || this._j?.loading)
            return super.vfunc_key_press_event(ev);
        this._set(this._level + d);
        return Clutter.EVENT_STOP;
    }

    vfunc_key_focus_in() {
        super.vfunc_key_focus_in();
        this._area.queue_repaint();
    }

    vfunc_key_focus_out() {
        super.vfunc_key_focus_out();
        this._area.queue_repaint();
    }

    _draw(area) {
        const cr = area.get_context();
        const [w, h] = area.get_surface_size();
        const r = 7;
        cr.newSubPath();
        cr.arc(w - r, r, r, -Math.PI / 2, 0);
        cr.arc(w - r, h - r, r, 0, Math.PI / 2);
        cr.arc(r, h - r, r, Math.PI / 2, Math.PI);
        cr.arc(r, r, r, Math.PI, 1.5 * Math.PI);
        cr.closePath();
        cr.clip();
        cr.setSourceRGB(...rgb(PLUM.track));
        cr.paint();
        if (this._j) {
            const x = this._pos(this._level) * w;
            cr.setSourceRGB(...rgb(this._j.fill));
            cr.rectangle(0, 0, x, h);
            cr.fill();
            cr.setSourceRGB(...rgb(this._j.bright));
            cr.rectangle(Math.max(x - 2, 0), 0, x > 0 ? 2 : 0, h);
            cr.fill();
            // the original level
            cr.setSourceRGBA(1, 1, 1, 0.35);
            const k = Math.round(this._knee * w);
            cr.rectangle(k, 0, 1, 4);
            cr.rectangle(k, h - 4, 1, 4);
            cr.fill();
            if (this.has_key_focus()) {
                cr.setSourceRGBA(1, 1, 1, 0.5);
                cr.setLineWidth(2);
                cr.rectangle(1, 1, w - 2, h - 2);
                cr.stroke();
            }
        }
        cr.$dispose();
    }
});

/* One strip: ● back into the band, the level, mute, solo. */
class StripRow {
    constructor(send) {
        this._j = null;
        const lines = t => t?.send.forEach(l => send(l));
        this._dot = new St.Widget({ style_class: 'stemflow-dot' });
        this._fold = new St.Button({ style_class: 'stemflow-flat', can_focus: true, child: this._dot,
            y_align: Clutter.ActorAlign.CENTER });
        this._fold.connect('clicked', () => lines(this._j.fold));
        this.bar = new LevelBar(v => send(this._j.send.replace('{v}', v.toFixed(3))));
        this._mute = button('M', 'stemflow-ms', () => lines(this._j.mute));
        this._solo = button('S', 'stemflow-ms', () => lines(this._j.solo));
        this.actor = box([this._fold, this.bar, this._mute, this._solo]);
    }

    update(j, max, knee) {
        this._j = j;
        this.bar.update(j, max, knee);
        // the band keeps the dot's room, so the bars line up
        this._fold.reactive = this._fold.can_focus = j.fold !== null;
        this._dot.style = j.fold ? `border-color: ${j.bright}; background-color: ${j.fold.on ? j.bright : 'transparent'};`
            : 'border-color: transparent;';
        this._fold.accessible_name = j.fold?.tip ?? '';
        for (const [b, t] of [[this._mute, j.mute], [this._solo, j.solo]]) {
            b.style = t.on ? `background-color: ${j.bright}; color: ${PLUM.dark};` : '';
            b.accessible_name = t.tip;
        }
    }
}

/* The kinds of item (src/loopdeck/panel.rs) that settings and the loop's buttons use:
 * `item`, a menu item for a setting. A Rust test checks there's a case for each. */
function settingItem(kind, send) {
    let j = {};
    const go = ls => ls.forEach(l => send(l));
    switch (kind) {
    case 'text': {
        const item = new PopupMenu.PopupMenuItem('', { reactive: false });
        return { item, update: x => (item.label.text = x.text) };
    }
    case 'switch':
    case 'button': { // (a toggle)
        const item = new PopupMenu.PopupSwitchMenuItem('', false);
        item.activate = () => go(j.send);
        return {
            item, update: x => {
                j = x;
                item.label.text = j.label;
                item.setToggleState(!!j.on);
            },
        };
    }
    case 'choice': {
        const item = new PopupMenu.PopupSubMenuMenuItem('');
        let key = '';
        return {
            item, update: x => {
                j = x;
                item.label.text = `${j.title}: ${j.options[j.selected]?.label ?? '?'}`;
                const k = JSON.stringify(j);
                if (k === key)
                    return;
                key = k;
                item.menu.removeAll();
                j.options.forEach((o, i) => {
                    const m = new PopupMenu.PopupMenuItem(o.label);
                    m.setOrnament(i === j.selected ? PopupMenu.Ornament.DOT : PopupMenu.Ornament.NONE);
                    m.label.style = `max-width: ${WIDTH - 40}px;`;
                    m.activate = () => go(o.send); // (the menu stays open)
                    item.menu.addMenuItem(m);
                });
            },
        };
    }
    }
    log(`stemflow: no such setting: ${kind}`);
    return null;
}

/* The whole panel in `menu`. `send(line)`; `power()` starts and stops stemflow;
 * `loopWindow()` shows or hides the loop window. */
var MixSection = class {
    constructor(menu, clef, { send, power, loopWindow }) {
        this._send = send;
        this._strips = new Map();
        this._stripShape = this._restShape = this._setupShape = '';
        this._settings = [];

        this._clef = clef;
        const power_ = new St.Button({ style_class: 'stemflow-flat', can_focus: true, child: clef,
            accessible_name: 'Start or stop stemflow', y_align: Clutter.ActorAlign.CENTER });
        power_.connect('clicked', () => power());
        this._title = new St.Label({ style_class: 'stemflow-title' });
        this._subtitle = new St.Label({ style_class: 'stemflow-small' });
        const text = new St.BoxLayout({ vertical: true, x_expand: true, y_align: Clutter.ActorAlign.CENTER });
        text.add_child(this._title);
        text.add_child(this._subtitle);
        this._gear = new St.Button({ style_class: 'stemflow-flat', can_focus: true, accessible_name: 'Settings',
            y_align: Clutter.ActorAlign.CENTER,
            child: new St.Icon({ icon_name: 'emblem-system-symbolic', icon_size: 16 }) });
        this._gear.connect('clicked', () => {
            this._setup.actor.visible = !this._setup.actor.visible;
        });
        const head = holder(box([power_, text, this._gear]));
        head.style += `width: ${WIDTH}px;`; // one width, whatever the texts
        menu.addMenuItem(head);

        this._setup = new PopupMenu.PopupMenuSection();
        this._setup.actor.visible = false;
        menu.addMenuItem(this._setup);

        this._stripBox = box([], true);
        this._restBox = box([], true);
        this._full = button('', 'stemflow-button', () => this._j.full.send.forEach(l => send(l)));
        this._window = button('', 'stemflow-button', () => loopWindow());
        this._full.x_expand = this._window.x_expand = true;
        this._caption = new St.Label({ style_class: 'stemflow-small' });
        this._buttons = box([]);
        this._body = [holder(this._stripBox), holder(this._restBox),
            holder(box([this._caption, this._buttons], true)), // the loop
            holder(box([this._full, this._window]))];
        this._transport = this._body[2];
        for (const i of this._body)
            menu.addMenuItem(i);
        menu.connect('open-state-changed', (_m, open) => {
            if (!open)
                this._setup.actor.visible = false;
        });
    }

    /* Not running: what there is to say about it. */
    off(text) {
        this._title.text = 'stemflow';
        this._subtitle.text = text;
        this._subtitle.style_class = 'stemflow-small';
        this._subtitle.clutter_text.line_wrap = true;
        this._gear.visible = this._setup.actor.visible = false;
        for (const i of this._body)
            i.visible = false;
    }

    render(p, windowOpen) {
        this._j = p;
        this._title.text = p.title;
        this._subtitle.text = p.subtitle;
        this._subtitle.visible = p.subtitle !== '';
        this._subtitle.style_class = p.notice ? 'stemflow-notice' : 'stemflow-small';
        // a notice can take two lines; a name is cut short
        this._subtitle.clutter_text.line_wrap = p.notice;
        if (p.behind)
            this._clef.style = `color: ${PLUM.warn};`; // dropouts, as in the top bar
        this._gear.visible = true;
        for (const i of this._body)
            i.visible = true;
        this._renderStrips(p);
        this._renderRest(p);
        this._full.label = p.full.label;
        this._full.reactive = this._full.can_focus = p.full.enabled;
        this._full.opacity = p.full.enabled ? 255 : 110;
        this._transport.visible = p.transport.length > 0;
        this._caption.text = p.transport_title;
        this._renderButtons(p.transport);
        this._window.visible = p.loop_window;
        this._window.label = windowOpen ? 'Hide the loop window' : 'Show the loop window';
        this._renderSetup(p.setup);
    }

    _renderStrips(p) {
        const shape = p.strips.map(s => s.id).join();
        if (shape !== this._stripShape) {
            this._stripShape = shape;
            this._stripBox.destroy_all_children();
            this._strips.clear();
            for (const s of p.strips) {
                const row = new StripRow(this._send);
                this._stripBox.add_child(row.actor);
                this._strips.set(s.id, row);
            }
        }
        for (const s of p.strips)
            this._strips.get(s.id).update(s, p.max, p.knee);
    }

    /* "In the band:" and a chip for each, as many to a line as fit. */
    _renderRest(p) {
        this._body[1].visible = p.rest.length > 0;
        const shape = JSON.stringify(p.rest);
        if (shape === this._restShape)
            return;
        this._restShape = shape;
        this._restBox.destroy_all_children();
        let line = null;
        let used = Infinity;
        const add = (actor, width) => {
            if (used + width > WIDTH - 30) {
                line = box([]);
                this._restBox.add_child(line);
                used = 0;
            }
            line.add_child(actor);
            used += width;
        };
        add(new St.Label({ text: p.rest_title, style_class: 'stemflow-small', y_align: Clutter.ActorAlign.CENTER }), 76);
        for (const r of p.rest) {
            const b = button(`+ ${r.label}`, 'stemflow-chip', () => r.send.forEach(l => this._send(l)));
            b.style = `color: ${r.bright};`;
            b.accessible_name = r.tip;
            add(b, 38 + 7 * r.label.length);
        }
    }

    _renderButtons(items) {
        while (this._buttons.get_n_children() < items.length) {
            const k = this._buttons.get_n_children();
            const b = button('', 'stemflow-button', () => this._j.transport[k].send.forEach(l => this._send(l)));
            b.x_expand = true;
            b.style = 'padding-left: 2px; padding-right: 2px;';
            this._buttons.add_child(b);
        }
        this._buttons.get_children().forEach((b, k) => {
            const j = items[k];
            b.visible = !!j;
            if (!j)
                return;
            b.label = j.label;
            b.reactive = b.can_focus = j.enabled;
            b.style_class = j.accent && j.enabled ? 'stemflow-button stemflow-accent' : 'stemflow-button';
            b.opacity = j.enabled ? 255 : 110;
            b.toggle_mode = j.on !== null;
            b.set_checked(!!j.on);
        });
    }

    _renderSetup(rows) {
        const shape = rows.map(r => `${r.id}:${r.items.map(i => i.kind)}`).join('|');
        if (shape !== this._setupShape) {
            this._setupShape = shape;
            this._setup.removeAll();
            this._settings = rows.map(r => r.items.map(i => {
                const s = settingItem(i.kind, this._send);
                if (s) {
                    s.item.add_style_class_name('stemflow-setting');
                    // cut short, not wider
                    s.item.label.style = i.kind === 'text' ? `max-width: ${WIDTH}px; font-size: 9pt;`
                        : `max-width: ${WIDTH - 70}px;`;
                    this._setup.addMenuItem(s.item);
                }
                return s;
            }));
        }
        rows.forEach((r, k) => r.items.forEach((i, n) => {
            const s = this._settings[k][n];
            if (!s)
                return;
            s.item.visible = !r.hidden;
            s.update(i);
        }));
    }
};
