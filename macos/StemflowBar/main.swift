// stemflow — the macOS app, the counterpart of the GNOME extension
// (gnome/stemflow@veesh/extension.js): the clef in the menu bar for the mixer, and a Dock
// icon that brings the loop window forward.
//
// Talks to `stemflow live` over its control socket (src/socket.rs) and starts / stops
// it as a child process, the way the extension uses the systemd user unit. All the
// audio logic, the loudness scale and the remembered levels live in stemflow; this
// is a remote control.
//
// Built into Stemflow.app by macos/install.sh, which writes the checkout's path into
// Info.plist (StemflowRoot).

import AppKit
import Carbon

let step = 0.1 // hotkey step on the -1..1 line (scrolling moves half of it)

// MARK: - Paths and files shared with stemflow

let home = FileManager.default.homeDirectoryForCurrentUser
let root: URL = {
    if let r = Bundle.main.object(forInfoDictionaryKey: "StemflowRoot") as? String {
        return URL(fileURLWithPath: r)
    }
    return home.appendingPathComponent("personal/stemflow")
}()

/// src/socket.rs's `path()` on macOS.
let socketPath: String = ProcessInfo.processInfo.environment["STEMFLOW_SOCKET"]
    ?? home.appendingPathComponent("Library/Application Support/stemflow/control.sock").path

/// stemflow's state dir (src/control.rs `state_file`): the model it will load on start.
func lastModel() -> String {
    let base = ProcessInfo.processInfo.environment["XDG_STATE_HOME"].map { URL(fileURLWithPath: $0) }
        ?? home.appendingPathComponent(".local/state")
    let f = base.appendingPathComponent("stemflow/model")
    return (try? String(contentsOf: f, encoding: .utf8))?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
}

/// Extra flags for `stemflow live`, as for the systemd unit: STEMFLOW_ARGS="..." in
/// ~/.config/stemflow/env.
func extraArgs() -> [String] {
    let f = home.appendingPathComponent(".config/stemflow/env")
    guard let text = try? String(contentsOf: f, encoding: .utf8) else { return [] }
    for line in text.split(separator: "\n") {
        let l = line.trimmingCharacters(in: .whitespaces)
        guard l.hasPrefix("STEMFLOW_ARGS=") else { continue }
        var v = String(l.dropFirst("STEMFLOW_ARGS=".count))
        if v.count >= 2, let q = v.first, q == "\"" || q == "'", v.last == q {
            v = String(v.dropFirst().dropLast())
        }
        return v.split(separator: " ").map(String.init)
    }
    return []
}

let logURL = home.appendingPathComponent("Library/Logs/stemflow.log")
/// Runs kept before this one: stemflow.1.log (the last) to stemflow.5.log.
let keptLogs = 5

/// The log of run `n` back (0: this one).
func logFile(_ n: Int) -> URL {
    n == 0 ? logURL : home.appendingPathComponent("Library/Logs/stemflow.\(n).log")
}

/// Keep the last runs' logs: a bug is often noticed after stemflow restarted.
func rotateLogs() {
    let fm = FileManager.default
    try? fm.removeItem(at: logFile(keptLogs))
    for n in stride(from: keptLogs - 1, through: 0, by: -1) {
        try? fm.moveItem(at: logFile(n), to: logFile(n + 1))
    }
}

/// stemflow's output to the log, each line stamped with the time it came.
final class LogWriter {
    let file: FileHandle
    let pipe = Pipe()
    var partial = Data()
    let stamp: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd HH:mm:ss.SSS"
        return f
    }()

    init?(_ url: URL) {
        FileManager.default.createFile(atPath: url.path, contents: nil)
        guard let f = try? FileHandle(forWritingTo: url) else { return nil }
        file = f
        line("stemflow started")
        pipe.fileHandleForReading.readabilityHandler = { [weak self] h in
            let d = h.availableData
            if d.isEmpty {
                h.readabilityHandler = nil // stemflow exited
                if let s = self, !s.partial.isEmpty { s.write(s.partial) }
                return
            }
            self?.take(d)
        }
    }

    func take(_ d: Data) {
        partial.append(d)
        while let nl = partial.firstIndex(of: UInt8(ascii: "\n")) {
            write(partial[partial.startIndex..<nl])
            partial.removeSubrange(partial.startIndex...nl)
        }
    }

    func line(_ s: String) { write(Data(s.utf8)) }

    func write(_ d: Data) {
        file.write(Data("\(stamp.string(from: Date())) ".utf8) + d + Data("\n".utf8))
    }
}

// MARK: - Control socket

/// One request, one JSON line back (the whole state). nil when stemflow isn't there.
func request(_ line: String) -> [String: Any]? { requestAny(line) as? [String: Any] }

/// One request, its JSON reply as parsed (`loop bookmarks` gives an array).
func requestAny(_ line: String) -> Any? {
    let fd = socket(AF_UNIX, SOCK_STREAM, 0)
    guard fd >= 0 else { return nil }
    defer { close(fd) }
    var addr = sockaddr_un()
    addr.sun_family = sa_family_t(AF_UNIX)
    let cap = MemoryLayout.size(ofValue: addr.sun_path)
    _ = withUnsafeMutablePointer(to: &addr.sun_path) {
        $0.withMemoryRebound(to: CChar.self, capacity: cap) { strncpy($0, socketPath, cap - 1) }
    }
    let ok = withUnsafePointer(to: &addr) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            connect(fd, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
        }
    }
    guard ok == 0 else { return nil }
    var tv = timeval(tv_sec: 2, tv_usec: 0)
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
    let out = Array((line + "\n").utf8)
    guard write(fd, out, out.count) == out.count else { return nil }
    var data = Data()
    var buf = [UInt8](repeating: 0, count: 65536)
    while !data.contains(UInt8(ascii: "\n")) {
        let n = read(fd, &buf, buf.count)
        if n <= 0 { break }
        data.append(buf, count: n)
    }
    return try? JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed])
}

// MARK: - The icon: GNOME's clef, recoloured, with the leaf and drops on top

let clefImage = Bundle.main.url(forResource: "stemflow-clef-symbolic", withExtension: "svg")
    .flatMap { NSImage(contentsOf: $0) }
let accentsImage = Bundle.main.url(forResource: "stemflow-accents", withExtension: "svg")
    .flatMap { NSImage(contentsOf: $0) }

/// `tint` nil: the menu bar's own text colour (off). `alpha` < 1: starting up.
func statusIcon(tint: NSColor?, alpha: CGFloat = 1) -> NSImage {
    guard let clef = clefImage, let accents = accentsImage else {
        let i = NSImage(systemSymbolName: "music.quarternote.3", accessibilityDescription: "stemflow")!
        i.isTemplate = tint == nil
        return i
    }
    let size = NSSize(width: 20, height: 20)
    let img = NSImage(size: size, flipped: false) { r in
        let colour = tint ?? .labelColor // resolved when drawn, so it follows the bar
        let tinted = NSImage(size: size, flipped: false) { rr in
            clef.draw(in: rr)
            colour.set()
            rr.fill(using: .sourceAtop)
            return true
        }
        tinted.draw(in: r, from: .zero, operation: .sourceOver, fraction: alpha)
        accents.draw(in: r, from: .zero, operation: .sourceOver, fraction: alpha)
        return true
    }
    img.accessibilityDescription = "stemflow"
    return img
}

// MARK: - Controls

/// [label  ───○───  value], live while dragging (the loop window's speed and pitch).
final class SliderRow: NSView {
    let label = lineLabel(font: .systemFont(ofSize: 12), color: Plum.ink)
    let value = lineLabel(font: .monospacedDigitSystemFont(ofSize: 12, weight: .regular), color: Plum.ink)
    let slider = NSSlider(value: 0, minValue: 0, maxValue: 1, target: nil, action: nil)
    var onChange: (Double) -> Void = { _ in }
    var dragging = false

    init(onChange: @escaping (Double) -> Void) {
        super.init(frame: NSRect(x: 0, y: 0, width: 300, height: 26))
        translatesAutoresizingMaskIntoConstraints = false
        heightAnchor.constraint(equalToConstant: 26).isActive = true
        self.onChange = onChange
        value.alignment = .right
        slider.trackFillColor = Plum.green
        slider.isContinuous = true
        slider.target = self
        slider.action = #selector(moved)
        let row = NSStackView(views: [label, slider, value])
        row.spacing = 8
        row.translatesAutoresizingMaskIntoConstraints = false
        addSubview(row)
        NSLayoutConstraint.activate([
            row.leadingAnchor.constraint(equalTo: leadingAnchor),
            row.trailingAnchor.constraint(equalTo: trailingAnchor),
            row.centerYAnchor.constraint(equalTo: centerYAnchor),
            label.widthAnchor.constraint(equalToConstant: 46),
            value.widthAnchor.constraint(equalToConstant: 46),
        ])
    }
    required init?(coder: NSCoder) { fatalError() }

    @objc func moved() {
        let ev = NSApp.currentEvent
        dragging = ev?.type == .leftMouseDragged || ev?.type == .leftMouseDown
        if ev?.type == .leftMouseUp { dragging = false }
        onChange(slider.doubleValue)
    }

    func set(_ v: Double, _ text: String) {
        if !dragging { slider.doubleValue = v }
        value.stringValue = text
    }
}

class ClosureButton: NSButton {
    var handler: () -> Void = {}
    convenience init(title: String, handler: @escaping () -> Void) {
        self.init(frame: .zero)
        self.title = title
        self.handler = handler
        target = self
        action = #selector(fire)
    }
    @objc func fire() { handler() }
}

final class ClosureItem: NSMenuItem {
    var handler: () -> Void = {}
    convenience init(_ title: String, handler: @escaping () -> Void) {
        self.init(title: title, action: #selector(fire), keyEquivalent: "")
        self.target = self
        self.handler = handler
    }
    @objc func fire() { handler() }
}

// MARK: - On-screen display (GNOME's OSD for hotkeys)

final class HUD {
    let panel: NSPanel
    let text = NSTextField(labelWithString: "")
    let bar = NSProgressIndicator()
    var hideWork: DispatchWorkItem?

    init() {
        panel = NSPanel(contentRect: NSRect(x: 0, y: 0, width: 240, height: 84),
                        styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: true)
        panel.level = .statusBar
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.ignoresMouseEvents = true
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .transient]
        let fx = NSVisualEffectView(frame: panel.contentRect(forFrameRect: panel.frame))
        fx.material = .hudWindow
        fx.state = .active
        fx.wantsLayer = true
        fx.layer?.cornerRadius = 14
        text.alignment = .center
        text.font = .systemFont(ofSize: 15, weight: .medium)
        bar.style = .bar
        bar.isIndeterminate = false
        bar.minValue = 0
        bar.maxValue = 1
        let stack = NSStackView(views: [text, bar])
        stack.orientation = .vertical
        stack.spacing = 10
        stack.translatesAutoresizingMaskIntoConstraints = false
        fx.addSubview(stack)
        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: fx.leadingAnchor, constant: 20),
            stack.trailingAnchor.constraint(equalTo: fx.trailingAnchor, constant: -20),
            stack.centerYAnchor.constraint(equalTo: fx.centerYAnchor),
        ])
        panel.contentView = fx
    }

    func show(_ message: String, level: Double?) {
        text.stringValue = message
        bar.isHidden = level == nil
        bar.doubleValue = level ?? 0
        if let s = NSScreen.main {
            let f = s.visibleFrame
            panel.setFrameOrigin(NSPoint(x: f.midX - panel.frame.width / 2, y: f.minY + 120))
        }
        panel.alphaValue = 1
        panel.orderFrontRegardless()
        hideWork?.cancel()
        let w = DispatchWorkItem { [weak self] in
            NSAnimationContext.runAnimationGroup({ $0.duration = 0.3; self?.panel.animator().alphaValue = 0 },
                                                completionHandler: { self?.panel.orderOut(nil) })
        }
        hideWork = w
        DispatchQueue.main.asyncAfter(deadline: .now() + 1.5, execute: w)
    }
}

// MARK: - The panel under the icon

/// Drops down from the menu bar icon, over full-screen apps too. macOS keeps the windows
/// of an app with a Dock icon off another app's full-screen Space, an NSPopover included,
/// unless they are panels that open without activating their app. It closes on a click
/// elsewhere, Escape, or a switch to another app or Space.
final class DropPanel: NSPanel {
    var onOpen: () -> Void = {}
    private weak var button: NSStatusBarButton?
    private var monitors: [Any] = []

    init(_ view: NSView) {
        super.init(contentRect: .zero, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: true)
        level = .statusBar
        collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary]
        appearance = NSAppearance(named: .darkAqua)
        isOpaque = false
        backgroundColor = .clear
        hasShadow = true
        animationBehavior = .none
        view.wantsLayer = true
        view.layer?.cornerRadius = 12
        view.layer?.masksToBounds = true
        contentView = view
        let nc = NSWorkspace.shared.notificationCenter
        for n in [NSWorkspace.didActivateApplicationNotification, NSWorkspace.activeSpaceDidChangeNotification] {
            nc.addObserver(self, selector: #selector(dismiss), name: n, object: nil)
        }
    }

    override var canBecomeKey: Bool { true } // a borderless one can't by default
    override func cancelOperation(_ sender: Any?) { dismiss() }

    /// The icon's rectangle on the screen.
    private var icon: NSRect? {
        guard let b = button, let w = b.window else { return nil }
        return w.convertToScreen(b.convert(b.bounds, to: nil))
    }

    func open(under b: NSStatusBarButton, size: NSSize) {
        button = b
        guard let icon else { return }
        // (while a full-screen app hides the menu bar, the icon is above the screen)
        let screen = (b.window?.screen ?? NSScreen.main)?.frame ?? icon
        let x = max(screen.minX + 8, min(icon.midX - size.width / 2, screen.maxX - size.width - 8))
        let top = min(icon.minY, screen.maxY) - 5
        setFrame(NSRect(x: x, y: top - size.height, width: size.width, height: size.height), display: true)
        onOpen()
        makeKeyAndOrderFront(nil)
        let clicks: NSEvent.EventTypeMask = [.leftMouseDown, .rightMouseDown, .otherMouseDown]
        // The icon closes it itself, on mouse up.
        monitors = [
            NSEvent.addGlobalMonitorForEvents(matching: clicks) { [unowned self] _ in
                if self.icon?.contains(NSEvent.mouseLocation) != true { dismiss() }
            },
            NSEvent.addLocalMonitorForEvents(matching: clicks) { [unowned self] ev in
                if ev.window !== self && ev.window !== button?.window { dismiss() }
                return ev
            },
        ].compactMap { $0 }
    }

    /// A new height, from the top edge down.
    func resize(_ size: NSSize) {
        guard isVisible, frame.size != size else { return }
        setFrame(NSRect(x: frame.minX, y: frame.maxY - size.height, width: size.width, height: size.height), display: true)
    }

    @objc func dismiss() {
        monitors.forEach(NSEvent.removeMonitor)
        monitors = []
        orderOut(nil)
    }
}

// MARK: - Global hotkeys (Carbon: no Accessibility permission needed)

/// ⌃⌥ instead of GNOME's Super: ⌘[ / ⌘] are Back / Forward in most Mac apps.
let hotkeys: [(id: UInt32, key: Int, mods: Int, name: String)] = [
    (1, kVK_ANSI_LeftBracket, controlKey | optionKey, "slide-left"),
    (2, kVK_ANSI_RightBracket, controlKey | optionKey, "slide-right"),
    (3, kVK_ANSI_Backslash, controlKey | optionKey, "toggle-solo"),
    (4, kVK_ANSI_Backslash, controlKey | optionKey | shiftKey, "toggle-nobass"),
    (5, kVK_ANSI_B, controlKey | optionKey, "toggle-running"),
    (6, kVK_ANSI_L, controlKey | optionKey, "toggle-loop"),
]
var hotkeyRefs: [EventHotKeyRef?] = []

func registerHotkeys() {
    var spec = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
    InstallEventHandler(GetApplicationEventTarget(), { _, event, _ -> OSStatus in
        var hk = EventHotKeyID()
        GetEventParameter(event, EventParamName(kEventParamDirectObject), EventParamType(typeEventHotKeyID),
                          nil, MemoryLayout<EventHotKeyID>.size, nil, &hk)
        let id = hk.id
        DispatchQueue.main.async { Controller.shared.hotkey(id) }
        return noErr
    }, 1, &spec, nil, nil)
    for h in hotkeys {
        var ref: EventHotKeyRef?
        RegisterEventHotKey(UInt32(h.key), UInt32(h.mods), EventHotKeyID(signature: OSType(0x5354_464C), id: h.id),
                            GetApplicationEventTarget(), 0, &ref)
        hotkeyRefs.append(ref)
    }
}

// MARK: - The menu bar item

/// Clicking the icon opens the mixer (Mix.swift) in a panel: it keeps one width, its rows
/// don't move under the pointer, and it can stay open while you play. The loop has a
/// window of its own (Loop.swift). The settings (model, mono, beat click, log, quit) are
/// behind the gear, or a right-click on the icon.
final class Controller: NSObject, NSMenuDelegate, NSWindowDelegate {
    static let shared = Controller()

    let item = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
    let settings = NSMenu()
    let mix = MixView { Controller.shared.send($0) }
    lazy var panel = DropPanel(mix)
    /// The mixer as last read.
    var mixPanel: [String: Any]?
    let hud = HUD()

    var state: [String: Any]? // nil: stemflow isn't running
    var child: Process?
    var logWriter: LogWriter?
    var starting: (since: Date, model: String)?
    var startError = ""
    var wantRunning = false
    let queue = DispatchQueue(label: "stemflow.socket")

    // the loop's window (Loop.swift)
    let loopSec = LoopSection { Controller.shared.send($0) }
    lazy var loopWindow = makeLoopWindow()
    var loopOpen = false
    let viewQueue = DispatchQueue(label: "stemflow.loopview")
    var viewBusy = false
    var loopState: [String: Any]? { state?["loop"] as? [String: Any] }

    var isOn: Bool { state != nil }
    var isOnOrStarting: Bool { state != nil || starting != nil }

    func setup() {
        // Keeps its place in the bar across relaunches; without it every reinstall
        // puts the icon at the far left, where the notch can hide it.
        item.autosaveName = "stemflow"
        item.button?.image = statusIcon(tint: nil)
        item.button?.target = self
        item.button?.action = #selector(clicked)
        item.button?.sendAction(on: [.leftMouseUp, .rightMouseUp])
        settings.delegate = self
        settings.autoenablesItems = false

        buildPanel()

        // Scrolling on the icon moves the mix.
        NSEvent.addLocalMonitorForEvents(matching: .scrollWheel) { ev in
            guard ev.window == self.item.button?.window else { return ev }
            let d = ev.scrollingDeltaY + ev.scrollingDeltaX
            if abs(d) > 0.5 { self.nudge(d > 0 ? step / 2 : -step / 2) }
            return nil
        }

        let t = Timer(timeInterval: 1, repeats: true) { _ in self.poll() }
        RunLoop.main.add(t, forMode: .common) // keeps ticking while the panel is open
        // The loop view moves with the playhead while its window shows it.
        let v = Timer(timeInterval: 0.05, repeats: true) { _ in self.pollView() }
        RunLoop.main.add(v, forMode: .common)
        registerHotkeys()
        poll()
    }

    // MARK: talking to stemflow

    func poll() {
        queue.async {
            let s = request("state")
            DispatchQueue.main.async { self.got(s) }
        }
    }

    func pollView() {
        guard loopOpen, loopSec.hasLoop, !viewBusy else { return }
        viewBusy = true
        let bins = Int(loopSec.view.bounds.width / 2)
        viewQueue.async {
            let j = request("loop view \(bins)")
            DispatchQueue.main.async {
                self.viewBusy = false
                self.loopSec.view.pic = LoopPic(j)
            }
        }
    }

    func send(_ line: String, then: (() -> Void)? = nil) {
        queue.async {
            let s = request(line)
            DispatchQueue.main.async {
                if let e = s?["error"] as? String { self.hud.show(e, level: nil) }
                self.got(s)
                then?()
            }
        }
    }

    func got(_ s: [String: Any]?) {
        let was = state != nil
        state = s
        if s != nil && starting != nil { stopStarting("") }
        if s == nil && was { mixPanel = nil }
        sync()
        loadMix()
        loadLoop()
    }

    func loop(_ cmd: String) { send("loop \(cmd)") }

    /// ⌃⌥L: loop the last 4 bars, or back to live if a loop plays (or is being found).
    func toggleLoop() {
        guard let l = loopState else { return hud.show(isOn ? "No looping: no beat model" : "stemflow is off", level: nil) }
        if l["playing"] as? Bool ?? false || l["finding"] as? Bool ?? false {
            loop("live")
            hud.show("Live", level: nil)
        } else {
            loop("4")
            hud.show("Looping the last 4 bars", level: nil)
        }
    }

    func nudge(_ d: Double) {
        guard isOn else { return osdOff() }
        send("nudge \(d)") { self.osd() }
    }

    /// Solo or no bass (`name`), or back to where you were if already there.
    func toggle(_ name: String) {
        guard isOn else { return osdOff() }
        send("toggle \(name)") { self.osd() }
    }

    func hotkey(_ id: UInt32) {
        switch hotkeys.first(where: { $0.id == id })?.name {
        case "slide-left": nudge(-step)
        case "slide-right": nudge(step)
        case "toggle-solo": toggle("solo")
        case "toggle-nobass": toggle("nobass")
        case "toggle-running": setRunning(!isOnOrStarting)
        case "toggle-loop": toggleLoop()
        default: break
        }
    }

    func osd() {
        guard let s = state else { return }
        hud.show(s["description"] as? String ?? "", level: ((s["balance"] as? Double ?? 0) + 1) / 2)
    }

    func osdOff() { hud.show("stemflow is off", level: nil) }

    // MARK: starting and stopping (the systemd unit's job on Linux)

    func setRunning(_ on: Bool) {
        wantRunning = on
        if !on {
            stopStarting("")
            if let c = child, c.isRunning {
                c.interrupt() // SIGINT: stemflow hands the app back to the speakers
            } else if isOn {
                send("quit") // started elsewhere (a terminal)
            }
            return
        }
        if isOnOrStarting { return }
        startError = ""
        let exe = root.appendingPathComponent("target/release/stemflow")
        guard FileManager.default.isExecutableFile(atPath: exe.path) else {
            startError = "No \(exe.path) (cargo build --release)"
            return sync()
        }
        let p = Process()
        p.executableURL = exe
        p.currentDirectoryURL = root
        p.arguments = ["live", "--models", root.appendingPathComponent("models").path] + extraArgs()
        rotateLogs()
        logWriter = LogWriter(logURL)
        if let log = logWriter {
            p.standardOutput = log.pipe
            p.standardError = log.pipe
        }
        p.terminationHandler = { proc in
            DispatchQueue.main.async { self.exited(proc) }
        }
        do {
            try p.run()
        } catch {
            startError = "Couldn't start: \(error.localizedDescription)"
            return sync()
        }
        child = p
        starting = (Date(), lastModel())
        sync()
    }

    func exited(_ p: Process) {
        guard p === child else { return }
        child = nil
        let failed = p.terminationStatus != 0 && p.terminationReason != .uncaughtSignal
        if starting != nil {
            stopStarting("stemflow stopped while starting (\(lastLogLine()))")
        } else if wantRunning && failed {
            // Like the unit's Restart=on-failure.
            DispatchQueue.main.asyncAfter(deadline: .now() + 3) {
                if self.wantRunning && self.child == nil { self.setRunning(true) }
            }
        }
        poll()
    }

    func lastLogLine() -> String {
        let text = (try? String(contentsOf: logURL, encoding: .utf8)) ?? ""
        // without the time stamp
        return text.split(separator: "\n").last.map {
            String($0.split(separator: " ", maxSplits: 2).dropFirst(2).first ?? $0)
        } ?? "see the log"
    }

    func stopStarting(_ err: String) {
        starting = nil
        startError = err
        sync()
    }

    func quit() { NSApp.terminate(nil) } // stops stemflow on the way: applicationWillTerminate

    // MARK: the panel and the loop window

    func buildPanel() {
        mix.clef.handler = { [unowned self] in setRunning(!isOnOrStarting) }
        mix.gear.handler = { [unowned self] in showSettings() }
        mix.loopButton.handler = { [unowned self] in toggleLoopWindow() }
        mix.onResize = { [unowned self] in fit() }
        panel.onOpen = { [unowned self] in poll() }
        loopSec.reload = { [unowned self] in loadLoop() }
    }

    /// The panel's height to its shown rows (its width never changes).
    func fit() { panel.resize(mixSize()) }

    func mixSize() -> NSSize {
        mix.layoutSubtreeIfNeeded()
        return NSSize(width: MixView.width, height: mix.fittingSize.height)
    }

    @objc func clicked() {
        let ev = NSApp.currentEvent
        if ev?.type == .rightMouseUp || ev?.modifierFlags.contains(.control) == true { return showSettings() }
        if panel.isVisible { return panel.dismiss() }
        guard let b = item.button else { return }
        sync(mixer: true)
        panel.open(under: b, size: mixSize())
    }

    /// The panel's settings (as last read), then the app's own.
    func showSettings() {
        settings.removeAllItems()
        for row in mix.setup where !(row["hidden"] as? Bool ?? false) {
            for i in row["items"] as? [[String: Any]] ?? [] {
                settingItems(i) { Controller.shared.send($0) }.forEach(settings.addItem)
            }
        }
        if settings.numberOfItems > 0 { settings.addItem(.separator()) }
        settings.addItem(ClosureItem("Open log") { NSWorkspace.shared.open(logURL) })
        settings.addItem(ClosureItem("Earlier logs") {
            NSWorkspace.shared.activateFileViewerSelecting([logFile(1)])
        })
        settings.addItem(ClosureItem("Quit stemflow") { Controller.shared.quit() })
        if panel.isVisible {
            settings.popUp(positioning: nil, at: NSPoint(x: 0, y: mix.gear.bounds.height + 4), in: mix.gear)
        } else if let b = item.button {
            settings.popUp(positioning: nil, at: NSPoint(x: 0, y: b.bounds.height + 5), in: b)
        }
    }

    func makeLoopWindow() -> NSWindow {
        let w = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 830, height: 440),
                         styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: true)
        w.appearance = NSAppearance(named: .darkAqua)
        w.backgroundColor = Plum.ground
        w.titlebarAppearsTransparent = true
        w.isReleasedWhenClosed = false
        w.contentView = loopSec.root
        w.contentMinSize = NSSize(width: 780, height: 400)
        w.delegate = self
        w.center()
        w.setFrameAutosaveName("loop")
        loopSec.onTitle = { [unowned w] t in if w.title != t { w.title = t } }
        return w
    }

    func toggleLoopWindow() {
        if loopOpen { loopWindow.close() } else { showLoopWindow() }
    }

    /// Open it, or bring it back from behind other windows, the Dock or ⌘H.
    func showLoopWindow() {
        loopOpen = true
        panel.dismiss()
        NSApp.activate(ignoringOtherApps: true)
        if loopWindow.isMiniaturized { loopWindow.deminiaturize(nil) }
        loopWindow.makeKeyAndOrderFront(nil)
        loadLoop()
        sync(mixer: true)
    }

    func windowWillClose(_ notification: Notification) {
        loopOpen = false
        sync(mixer: true)
    }

    /// The mixer, as stemflow declares it (`mix panel`), while it shows.
    func loadMix() {
        guard isOn, panel.isVisible || mixPanel == nil else { return }
        queue.async {
            let p = request("mix panel")
            DispatchQueue.main.async {
                guard self.isOn else { return }
                self.mixPanel = p
                self.sync(mixer: true)
            }
        }
    }

    /// The loop panel, as stemflow declares it (`loop panel`), while its window shows.
    func loadLoop() {
        guard loopOpen else { return }
        guard isOn else { return loopSec.render(nil, why: "stemflow is off") }
        guard loopState != nil else { return loopSec.render(nil, why: "No looping: there is no beat model") }
        queue.async {
            let p = request("loop panel")
            DispatchQueue.main.async { self.loopSec.render(p) }
        }
    }

    /// Show the state: `mixer`, with the mixer too (when it's fresh: an old one would
    /// pull a level back for a moment).
    func sync(mixer: Bool = false) {
        mix.windowOpen = loopOpen
        guard let s = state else {
            item.button?.image = starting != nil ? statusIcon(tint: Plum.water, alpha: 0.5) : statusIcon(tint: nil)
            mix.clef.image = statusIcon(tint: starting != nil ? Plum.water : Plum.soft, alpha: 0.6)
            if let st = starting {
                let secs = Int(Date().timeIntervalSince(st.since))
                mix.off("Loading \(st.model.isEmpty ? "the model" : st.model)… \(secs) s")
            } else {
                mix.off(startError.isEmpty ? "Off: press the clef to start" : startError)
            }
            return
        }
        let drops = s["dropouts"] as? Int ?? 0
        item.button?.image = statusIcon(tint: drops > 0 ? Plum.warn : Plum.water)
        guard mixer, let p = mixPanel else { return }
        if p["strips"] == nil {
            // an engine older than this app: say so rather than show nothing
            mix.clef.image = statusIcon(tint: Plum.water)
            return mix.off("This stemflow is older than its menu: cargo build --release, then switch it off and on")
        }
        mix.render(p) { statusIcon(tint: $0 ? Plum.warn : Plum.water) }
    }
}

// MARK: - The Dock icon and the app's menus

extension Controller: NSApplicationDelegate {
    /// Opened by hand, the app shows its window; started at login, only its icons.
    func applicationDidFinishLaunching(_ notification: Notification) {
        let how = NSAppleEventManager.shared().currentAppleEvent?.paramDescriptor(forKeyword: AEKeyword(keyAEPropData))
        if how?.enumCodeValue != OSType(keyAELaunchedAsLogInItem) { showLoopWindow() }
    }

    /// A click on the Dock icon.
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
        showLoopWindow()
        return false
    }

    /// The Dock icon's right-click menu (macOS adds Quit).
    func applicationDockMenu(_ sender: NSApplication) -> NSMenu? {
        let m = NSMenu()
        m.addItem(ClosureItem(isOnOrStarting ? "Stop stemflow" : "Start stemflow") { [unowned self] in
            setRunning(!isOnOrStarting)
        })
        return m
    }

    /// However it's quit (⌘Q, the Dock, the gear, logging out), stemflow stops with it and
    /// hands the app back to the speakers.
    func applicationWillTerminate(_ notification: Notification) {
        wantRunning = false
        if let c = child, c.isRunning {
            c.interrupt()
            c.waitUntilExit()
        }
    }

    /// The menus an app in the Dock is expected to have. Edit makes ⌘C and ⌘V work in the
    /// text fields.
    func mainMenu() -> NSMenu {
        let bar = NSMenu()
        func menu(_ title: String, _ items: [NSMenuItem]) -> NSMenu {
            let m = NSMenu(title: title)
            items.forEach(m.addItem)
            let i = NSMenuItem()
            i.submenu = m
            bar.addItem(i)
            return m
        }
        func item(_ title: String, _ action: Selector, _ key: String = "",
                  _ mods: NSEvent.ModifierFlags = .command) -> NSMenuItem {
            let i = NSMenuItem(title: title, action: action, keyEquivalent: key)
            i.keyEquivalentModifierMask = mods
            return i
        }
        _ = menu("Stemflow", [
            item("About Stemflow", #selector(NSApplication.orderFrontStandardAboutPanel(_:))),
            .separator(),
            item("Hide Stemflow", #selector(NSApplication.hide(_:)), "h"),
            item("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option]),
            item("Show All", #selector(NSApplication.unhideAllApplications(_:))),
            .separator(),
            item("Quit Stemflow", #selector(NSApplication.terminate(_:)), "q"),
        ])
        _ = menu("Edit", [
            item("Undo", Selector(("undo:")), "z"),
            item("Redo", Selector(("redo:")), "z", [.command, .shift]),
            .separator(),
            item("Cut", #selector(NSText.cut(_:)), "x"),
            item("Copy", #selector(NSText.copy(_:)), "c"),
            item("Paste", #selector(NSText.paste(_:)), "v"),
            item("Select All", #selector(NSText.selectAll(_:)), "a"),
        ])
        NSApp.windowsMenu = menu("Window", [
            ClosureItem("Show the loop window") { [unowned self] in showLoopWindow() },
            .separator(),
            item("Close", #selector(NSWindow.performClose(_:)), "w"),
            item("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"),
            item("Zoom", #selector(NSWindow.performZoom(_:))),
        ])
        return bar
    }
}

/// `Stemflow --icon <Stemflow.iconset>`: the Dock icon, for iconutil (macos/install.sh). The
/// logo on the brand's plum, like the phone's, in the shape and margins of Apple's icon grid.
func drawIcon(_ dir: String) throws {
    guard let clef = clefImage, let accents = accentsImage else { throw CocoaError(.fileNoSuchFile) }
    try FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
    for (points, scale) in [16, 32, 128, 256, 512].flatMap({ [($0, 1), ($0, 2)] }) {
        let px = points * scale
        guard let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px, bitsPerSample: 8,
                                         samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                         colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0),
            let ctx = NSGraphicsContext(bitmapImageRep: rep) else { throw CocoaError(.fileWriteUnknown) }
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = ctx
        let u = CGFloat(px) / 1024
        let tile = NSRect(x: 100 * u, y: 100 * u, width: 824 * u, height: 824 * u)
        let shape = NSBezierPath(roundedRect: tile, xRadius: 185 * u, yRadius: 185 * u)
        NSGradient(starting: Plum.button, ending: Plum.ground)?.draw(in: shape, angle: -90)
        let logo = NSRect(x: 212 * u, y: 212 * u, width: 600 * u, height: 600 * u)
        let tinted = NSImage(size: logo.size, flipped: false) { r in
            clef.draw(in: r)
            Plum.water.set()
            r.fill(using: .sourceAtop)
            return true
        }
        tinted.draw(in: logo)
        accents.draw(in: logo)
        NSGraphicsContext.restoreGraphicsState()
        let name = "icon_\(points)x\(points)\(scale == 2 ? "@2x" : "").png"
        try rep.representation(using: .png, properties: [:])?
            .write(to: URL(fileURLWithPath: dir).appendingPathComponent(name))
    }
}

// MARK: - Pictures of the UI (CI, and for looking at a change without audio or models)

/// `Stemflow --snapshot <dir> <ui-demo.json>`: the panel and the loop window drawn from
/// tools/ui-demo.json (kept current by `cargo test`), as PNGs. What doesn't fit fails it
/// (as a GitHub annotation, so it shows on the pull request).
func misfits(_ v: NSView, in name: String) -> [String] {
    var out: [String] = []
    for s in v.subviews where !s.isHidden {
        let what = "\(name): \(type(of: s)) \((s as? NSButton)?.title ?? (s as? NSTextField)?.stringValue ?? "")"
        if let b = s as? PlumButton, !b.flat, b.bounds.width + 0.5 < b.intrinsicContentSize.width {
            out.append("\(what) is cut short: \(b.bounds.width) of \(b.intrinsicContentSize.width)")
        }
        // (rounding aside; a scroll view's contents may be longer than it, and a control's
        // frame has room for its shadow, outside the rectangle it's laid out by)
        let frame = s.alignmentRect(forFrame: s.frame)
        if !(v is NSClipView) && !v.bounds.insetBy(dx: -2, dy: -4).contains(frame) {
            out.append("\(what) sticks out: \(frame) in \(v.bounds)")
        }
        if s is LevelBar && s.bounds.width < 190 { out.append("\(what) is narrow: \(s.bounds.width)") }
        if !(s is NSControl) { out += misfits(s, in: name) } // (AppKit's own parts)
    }
    return out
}

func snapshot(_ dir: String, _ demo: String) throws -> Bool {
    let data = try Data(contentsOf: URL(fileURLWithPath: demo))
    let j = try JSONSerialization.jsonObject(with: data) as? [String: Any] ?? [:]
    var fits = true
    let save = { (v: NSView, size: NSSize?, name: String) throws in
        let w = NSWindow(contentRect: NSRect(origin: .zero, size: size ?? NSSize(width: MixView.width, height: 100)),
                         styleMask: [.borderless], backing: .buffered, defer: false)
        w.appearance = NSAppearance(named: .darkAqua)
        w.contentView = v
        v.layoutSubtreeIfNeeded()
        w.setContentSize(size ?? v.fittingSize)
        v.layoutSubtreeIfNeeded()
        guard let rep = v.bitmapImageRepForCachingDisplay(in: v.bounds) else { return }
        v.cacheDisplay(in: v.bounds, to: rep)
        print("::notice title=\(name)::\(Int(v.bounds.width)) x \(Int(v.bounds.height))",
              "(needs \(Int(v.fittingSize.width)) x \(Int(v.fittingSize.height)))")
        for m in misfits(v, in: name) {
            print("::error::\(m)")
            fits = false
        }
        if size == nil && v is MixView && v.bounds.height > 360 {
            print("::error::\(name) is \(v.bounds.height) tall: the panel is meant to be small")
            fits = false
        }
        try rep.representation(using: .png, properties: [:])?
            .write(to: URL(fileURLWithPath: dir).appendingPathComponent(name + ".png"))
    }
    for scene in ["live", "looping"] {
        let s = j[scene] as? [String: Any] ?? [:]
        let mix = MixView { _ in }
        mix.gear.image = NSImage(systemSymbolName: "gearshape", accessibilityDescription: nil)
        mix.render(s["mix"] as? [String: Any] ?? [:]) { statusIcon(tint: $0 ? Plum.warn : Plum.water) }
        try save(mix, nil, "mix-\(scene)")
        let loop = LoopSection { _ in }
        loop.render(s["loop"] as? [String: Any])
        if scene == "looping" { loop.view.pic = LoopPic(j["view"] as? [String: Any]) }
        try save(loop.root, NSSize(width: 830, height: 440), "loop-\(scene)")
        let at = loop.lineViews.filter { !$0.isHidden }.map { l -> String in
            let r = l.convert(l.bounds, to: loop.root)
            return "\(Int(r.minY))+\(Int(r.height))"
        }
        print("::notice title=loop-\(scene) lines (from the bottom)::\(at.joined(separator: " "))")
        if scene == "looping" { try save(loop.bars, nil, "bars") }
    }
    let off = MixView { _ in }
    off.clef.image = statusIcon(tint: Plum.soft, alpha: 0.6)
    off.off("Off: press the clef to start")
    try save(off, nil, "mix-off")
    return fits
}

// MARK: - main

let app = NSApplication.shared
app.setActivationPolicy(.accessory) // while it only draws pictures: no Dock icon
if CommandLine.arguments.count == 3, CommandLine.arguments[1] == "--icon" {
    do {
        try drawIcon(CommandLine.arguments[2])
        exit(0)
    } catch {
        fputs("icon: \(error)\n", stderr)
        exit(1)
    }
}
if CommandLine.arguments.count == 4, CommandLine.arguments[1] == "--snapshot" {
    do {
        exit(try snapshot(CommandLine.arguments[2], CommandLine.arguments[3]) ? 0 : 1)
    } catch {
        fputs("snapshot: \(error)\n", stderr)
        exit(1)
    }
}
app.setActivationPolicy(.regular)
app.delegate = Controller.shared
app.mainMenu = Controller.shared.mainMenu()
Controller.shared.setup()
signal(SIGINT) { _ in DispatchQueue.main.async { Controller.shared.quit() } }
app.run()
