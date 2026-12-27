#!/usr/bin/env python3
"""Try the Linux UI (the GNOME menu and the loop window) without audio, a GPU or models:
serves the scenes of ui-demo.json (kept current by `cargo test`) as org.stemflow.Control
on the session bus, and prints every line the controls send. `loop <n>` shows the looping
scene, `loop live` the live one, and a level follows its slider; nothing else reacts.

    tools/ui-demo.py [live|looping]        # needs python3-dbus and python3-gi
    gjs gnome/stemflow@veesh/loop-window.js
"""
import json
import sys
from pathlib import Path

import dbus
import dbus.service
from dbus.mainloop.glib import DBusGMainLoop
from gi.repository import GLib

NAME, PATH = "org.stemflow.Control", "/org/stemflow/Control"
PROPS = "org.freedesktop.DBus.Properties"


class Demo(dbus.service.Object):
    def __init__(self, bus, scene):
        super().__init__(bus, PATH)
        self.demo = json.loads(Path(__file__).with_name("ui-demo.json").read_text())
        self.scene = scene
        self.view = self.demo["view"]

    def props(self):
        return {
            "Balance": 0.0,
            "Description": "Vocals 35%",
            "Model": "demo",
            "LoopState": json.dumps({"playing": self.scene == "looping"}),
        }

    @dbus.service.method(PROPS, "ss", "v")
    def Get(self, _iface, name):
        return self.props()[name]

    @dbus.service.method(PROPS, "s", "a{sv}")
    def GetAll(self, _iface):
        return self.props()

    @dbus.service.signal(PROPS, "sa{sv}as")
    def PropertiesChanged(self, iface, changed, invalidated):
        pass

    @dbus.service.method(NAME, "", "s")
    def MixPanel(self):
        return json.dumps(self.demo[self.scene]["mix"])

    @dbus.service.method(NAME, "", "s")
    def LoopPanel(self):
        return json.dumps(self.demo[self.scene]["loop"])

    @dbus.service.method(NAME, "u", "s")
    def LoopView(self, _bins):
        v = self.view
        v["playhead"] = v["start"] + (v["playhead"] + 8 - v["start"]) % (v["end"] - v["start"])
        return json.dumps(v)

    @dbus.service.method(NAME, "s", "")
    def Send(self, line):
        print(line, flush=True)
        w = line.split()
        if w[0] == "loop" and w[1].isdigit():
            self.scene = "looping"
        elif w[:2] == ["loop", "live"]:
            self.scene = "live"
        elif w[:2] == ["mix", "level"]:
            for scene in ("live", "looping"):
                for s in self.demo[scene]["mix"]["strips"]:
                    if s["id"] == w[2]:
                        s.update(level=float(w[3]), text=f"{float(w[3]):.0%}")
        self.PropertiesChanged(NAME, self.props(), [])

    @dbus.service.method(NAME, "s", "d")
    def Toggle(self, name):
        print("toggle", name, flush=True)
        return 0.0

    @dbus.service.method(NAME, "d", "d")
    def Nudge(self, step):
        print("nudge", step, flush=True)
        return 0.0


DBusGMainLoop(set_as_default=True)
session = dbus.SessionBus()
owned = dbus.service.BusName(NAME, session)
Demo(session, sys.argv[1] if len(sys.argv) > 1 else "live")
GLib.MainLoop().run()
