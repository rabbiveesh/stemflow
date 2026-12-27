// The loop window: the loop panel stemflow declares (`loop panel`,
// src/loopdeck/panel.rs), drawn; and the loop view, drawn from `loop view`. It's a
// window rather than part of the menu so that it can stay open while you play.

import AppKit

/// The loop as `loop view <bins>` gives it: frames from the view's left edge.
struct LoopPic {
    var playing = false
    var bpm = 0.0, meter = 4, bars = 0, a = 0, b = 0
    var to = 1.0, start = 0.0, end = 0.0, playhead = 0.0
    var beats: [(frame: Double, bar: Bool, index: Int)] = []
    var peaks: [Double] = []

    init?(_ j: [String: Any]?) {
        guard let j = j, let beats = j["beats"] as? [[Double]] else { return nil }
        let d = { (k: String) in j[k] as? Double ?? 0 }
        playing = j["playing"] as? Bool ?? false
        (bpm, meter, bars, a, b) = (d("bpm"), Int(d("meter")), Int(d("bars")), Int(d("a")), Int(d("b")))
        (to, start, end, playhead) = (max(d("to"), 1), d("start"), d("end"), d("playhead"))
        self.beats = beats.filter { $0.count == 3 }.map { ($0[0], $0[1] > 0, Int($0[2])) }
        peaks = j["peaks"] as? [Double] ?? []
    }
}

/// The waveform of the loop with a bar either side: a tick on every beat, numbered
/// bar lines, the ends and the playhead. Drag an end to move it (it snaps to the
/// beats); hold, right-click (or ⌃/⌥-click) a beat to make it bar 1.
final class LoopView: NSView {
    var pic: LoopPic? {
        didSet {
            needsDisplay = true
            if pic?.start != oldValue?.start || pic?.end != oldValue?.end { window?.invalidateCursorRects(for: self) }
        }
    }
    var onEdges: (Int, Int) -> Void = { _, _ in }
    var onBarOne: (Int) -> Void = { _ in }
    private var drag = 0 // 0 none, 1 start, 2 end
    private var dragBeat = -1

    override init(frame: NSRect) { super.init(frame: frame) }
    required init?(coder: NSCoder) { fatalError() }
    override var isFlipped: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }

    private func x(_ f: Double) -> CGFloat { CGFloat(f / (pic?.to ?? 1)) * bounds.width }

    private func nearest(_ px: CGFloat) -> Int? {
        pic?.beats.min(by: { abs(x($0.frame) - px) < abs(x($1.frame) - px) })?.index
    }

    override func mouseDown(with e: NSEvent) {
        guard let p = pic else { return }
        let px = convert(e.locationInWindow, from: nil).x
        if !e.modifierFlags.intersection([.control, .option]).isEmpty {
            if let i = nearest(px) { onBarOne(i) }
            return
        }
        let (s, en) = (x(p.start), x(p.end))
        let grab: CGFloat = 18
        drag = abs(px - s) < grab && abs(px - s) <= abs(px - en) ? 1 : abs(px - en) < grab ? 2 : 0
        dragBeat = -1
        // held still on a beat (as on the phone): that beat is bar 1
        hold?.invalidate()
        if drag == 0 {
            hold = Timer.scheduledTimer(withTimeInterval: 0.5, repeats: false) { [weak self] _ in
                guard let self else { return }
                self.hold = nil
                if let i = self.nearest(px) { self.onBarOne(i) }
            }
        }
    }

    private var hold: Timer?

    override func rightMouseDown(with e: NSEvent) {
        if let i = nearest(convert(e.locationInWindow, from: nil).x) { onBarOne(i) }
    }

    override func mouseDragged(with e: NSEvent) {
        hold?.invalidate()
        hold = nil
        guard drag != 0 else { return }
        dragBeat = nearest(convert(e.locationInWindow, from: nil).x) ?? -1
        needsDisplay = true
    }

    override func mouseUp(with e: NSEvent) {
        hold?.invalidate()
        hold = nil
        if drag != 0, dragBeat >= 0, let p = pic {
            if drag == 1 && dragBeat < p.b && dragBeat != p.a { onEdges(dragBeat, p.b) }
            if drag == 2 && dragBeat > p.a && dragBeat != p.b { onEdges(p.a, dragBeat) }
        }
        drag = 0
        dragBeat = -1
        needsDisplay = true
    }

    override func draw(_ dirty: NSRect) {
        Plum.dark.setFill()
        NSBezierPath(roundedRect: bounds, xRadius: 6, yRadius: 6).fill()
        guard let p = pic else { return }
        let (w, h) = (bounds.width, bounds.height)
        let mid = 8 + h / 2
        // the loop, with the end being dragged where it would land
        var (s, e) = (x(p.start), x(p.end))
        if drag != 0, let b = p.beats.first(where: { $0.index == dragBeat }) {
            if drag == 1 { s = x(b.frame) } else { e = x(b.frame) }
        }
        Plum.green.withAlphaComponent(0.13).setFill()
        NSRect(x: s, y: 0, width: e - s, height: h).fill(using: .sourceOver)
        // the waveform, dimmer outside the loop
        let bw = w / CGFloat(max(p.peaks.count, 1))
        for (k, v) in p.peaks.enumerated() {
            let px = CGFloat(k) * bw
            let inside = px >= s && px < e
            (inside ? Plum.green.withAlphaComponent(0.8) : Plum.soft.withAlphaComponent(0.35)).setFill()
            let a = max(CGFloat(v) * h * 0.4, 0.5)
            NSRect(x: px, y: mid - a, width: max(bw - 0.5, 0.5), height: 2 * a).fill(using: .sourceOver)
        }
        // beats and bars, bars numbered from the loop's first bar line
        let font = NSFont.systemFont(ofSize: 10, weight: .semibold)
        var barNo = 0
        for bt in p.beats {
            let px = x(bt.frame)
            Plum.soft.withAlphaComponent(bt.bar ? 0.7 : 0.25).setFill()
            NSRect(x: px, y: bt.bar ? 0 : h - 10, width: 1, height: bt.bar ? h : 10).fill(using: .sourceOver)
            if bt.bar && bt.index >= p.a {
                barNo += 1
                if bt.index < p.b {
                    ("\(barNo)" as NSString).draw(at: NSPoint(x: px + 5, y: 2),
                                                  withAttributes: [.font: font, .foregroundColor: Plum.soft])
                }
            }
        }
        // the ends, with a grip, and the playhead
        Plum.green.setFill()
        for px in [s, e] {
            NSRect(x: px - 1.5, y: 0, width: 3, height: h).fill()
            NSBezierPath(roundedRect: NSRect(x: px - 5, y: mid - 14, width: 10, height: 28), xRadius: 3, yRadius: 3).fill()
        }
        if p.playing {
            Plum.live.setFill()
            NSRect(x: x(p.playhead) - 1, y: 0, width: 2, height: h).fill()
        }
    }

    /// Over an end: it can be dragged.
    override func resetCursorRects() {
        guard let p = pic else { return }
        for f in [p.start, p.end] {
            addCursorRect(NSRect(x: x(f) - 18, y: 0, width: 36, height: bounds.height), cursor: .resizeLeftRight)
        }
    }
}

/// A one-line label that truncates rather than grow: a text that changes every
/// second (the song's time) mustn't move or resize anything.
func lineLabel(_ s: String = "", font: NSFont = .systemFont(ofSize: NSFont.smallSystemFontSize),
               color: NSColor = Plum.soft) -> NSTextField {
    let l = NSTextField(labelWithString: s)
    l.font = font
    l.textColor = color
    l.lineBreakMode = .byTruncatingTail
    l.maximumNumberOfLines = 1
    l.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
    return l
}

// MARK: - The panel

/// The loop panel as stemflow declares it (`loop panel`, src/loopdeck/panel.rs):
/// rows of items, each of a kind in PanelKind (generated from the Rust). Each kind
/// is drawn here once; the switch in `makeWidget` is exhaustive, so a kind added in
/// Rust doesn't build until it's drawn. The rows' texts, states and the lines the
/// controls send all come from stemflow.
class Widget {
    var view: NSView { NSView() }
    func update(_ j: [String: Any]) {}
}

func str(_ j: [String: Any], _ k: String) -> String { j[k] as? String ?? "" }
func lines(_ j: [String: Any], _ k: String) -> [String] { j[k] as? [String] ?? [] }

func makeWidget(_ kind: PanelKind, _ sec: LoopSection) -> Widget {
    switch kind {
    case .text: return TextWidget()
    case .button: return ButtonWidget(sec)
    case .switch: return SwitchWidget(sec)
    case .choice: return ChoiceWidget(sec)
    case .nudge: return NudgeWidget(sec)
    case .slider: return SliderWidget(sec)
    case .loopView: return LoopViewWidget(sec)
    case .share: return ShareWidget(sec)
    case .qr: return QrWidget()
    case .scan: return Widget() // (the phone's: its row is hidden here)
    case .bookmarks: return BookmarksWidget(sec)
    }
}

/// A line of text (truncated, never wrapped: rows keep their height).
final class TextWidget: Widget {
    let label = lineLabel()
    override var view: NSView { label }
    override func update(_ j: [String: Any]) {
        let t = str(j, "text")
        let style = str(j, "style")
        label.font = style == "title" ? .boldSystemFont(ofSize: NSFont.systemFontSize)
            : style == "small" ? .systemFont(ofSize: NSFont.smallSystemFontSize) : .systemFont(ofSize: NSFont.systemFontSize)
        label.textColor = style == "small" ? Plum.soft : Plum.ink
        label.stringValue = t
        label.toolTip = t
    }
}

final class ButtonWidget: Widget {
    let b = PlumButton("") {}
    var j: [String: Any] = [:]
    init(_ sec: LoopSection) {
        super.init()
        b.handler = { [unowned self, unowned sec] in
            sec.run(lines(j, "send"), ask: j["ask"] as? [String: Any])
        }
    }
    override var view: NSView { b }
    override func update(_ j: [String: Any]) {
        self.j = j
        b.show(j)
    }
}

/// Copies a message with the loops, to send.
final class ShareWidget: Widget {
    let b = PlumButton("") {}
    var j: [String: Any] = [:]
    var copied = false
    init(_ sec: LoopSection) {
        super.init()
        b.toolTip = "Copy a message with the loops, to send"
        b.handler = { [unowned self, unowned sec] in
            guard sec.copy(str(j, "send")) else { return }
            copied = true
            update(j)
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { [weak self] in
                guard let self else { return }
                self.copied = false
                self.update(self.j)
            }
        }
    }
    override var view: NSView { b }
    override func update(_ j: [String: Any]) {
        self.j = j
        var k = j
        if copied { k["label"] = "Copied" }
        b.show(k)
    }
}

/// A QR code, dark on white, for the phone to scan.
final class QrWidget: Widget {
    final class Code: NSView {
        var rows: [String] = [] { didSet { if rows != oldValue { needsDisplay = true } } }
        override var isFlipped: Bool { true }
        override var intrinsicContentSize: NSSize { NSSize(width: NSView.noIntrinsicMetric, height: 145) }
        override func draw(_ dirty: NSRect) {
            guard !rows.isEmpty else { return }
            // whole points a square, or a scanner sees seams
            let n = CGFloat(rows.count)
            let px = max(1, (min(bounds.width, bounds.height) / n).rounded(.down))
            let x0 = ((bounds.width - n * px) / 2).rounded(.down), y0 = ((bounds.height - n * px) / 2).rounded(.down)
            NSColor.white.setFill()
            NSRect(x: x0, y: y0, width: n * px, height: n * px).fill()
            NSColor.black.setFill()
            for (y, r) in rows.enumerated() {
                for (x, c) in r.enumerated() where c == "1" {
                    NSRect(x: x0 + CGFloat(x) * px, y: y0 + CGFloat(y) * px, width: px, height: px).fill()
                }
            }
        }
    }
    let code = Code()
    override init() {
        super.init()
        code.setContentHuggingPriority(.required, for: .vertical)
        code.setContentCompressionResistancePriority(.required, for: .vertical)
        code.setAccessibilityLabel("A code to scan with stemflow on the phone")
    }
    override var view: NSView { code }
    override func update(_ j: [String: Any]) { code.rows = j["rows"] as? [String] ?? [] }
}

/// A checkbox.
final class SwitchWidget: Widget {
    let b = ClosureButton(title: "") {}
    var j: [String: Any] = [:]
    init(_ sec: LoopSection) {
        super.init()
        b.setButtonType(.switch)
        b.handler = { [unowned self, unowned sec] in sec.run(lines(j, "send")) }
    }
    override var view: NSView { b }
    override func update(_ j: [String: Any]) {
        self.j = j
        b.title = str(j, "label")
        b.state = (j["on"] as? Bool ?? false) ? .on : .off
        b.toolTip = str(j, "tip")
    }
}

/// Its title and the options side by side.
final class ChoiceWidget: Widget {
    let box = NSStackView()
    let title = lineLabel()
    var buttons: [PlumButton] = []
    var options: [[String: Any]] = []
    unowned let sec: LoopSection
    init(_ sec: LoopSection) {
        self.sec = sec
        super.init()
        box.spacing = 4
        title.setContentCompressionResistancePriority(.required, for: .horizontal)
        box.addArrangedSubview(title)
    }
    override var view: NSView { box }
    override func update(_ j: [String: Any]) {
        options = j["options"] as? [[String: Any]] ?? []
        title.stringValue = str(j, "title")
        while buttons.count < options.count {
            let i = buttons.count
            let b = PlumButton("") { [unowned self] in sec.run(lines(options[i], "send")) }
            buttons.append(b)
            box.addArrangedSubview(b)
        }
        for (i, b) in buttons.enumerated() {
            b.isHidden = i >= options.count
            if !b.isHidden { b.set(str(options[i], "label"), on: i == j["selected"] as? Int) }
        }
    }
}

/// LABEL over ◀ ▶: the start, the whole loop or the end, earlier or later.
final class NudgeWidget: Widget {
    let col = NSStackView()
    let label = lineLabel(font: .systemFont(ofSize: 9, weight: .semibold))
    var j: [String: Any] = [:]
    init(_ sec: LoopSection) {
        super.init()
        let l = PlumButton("◀") { [unowned self, unowned sec] in sec.run(lines(j, "back")) }
        let r = PlumButton("▶") { [unowned self, unowned sec] in sec.run(lines(j, "forward")) }
        let buttons = NSStackView(views: [l, r])
        buttons.distribution = .fillEqually
        buttons.spacing = 4
        label.alignment = .center
        for v in [label, buttons] { col.addArrangedSubview(v) }
        col.orientation = .vertical
        col.spacing = 3
        col.alignment = .centerX
        buttons.widthAnchor.constraint(equalTo: col.widthAnchor).isActive = true
    }
    override var view: NSView { col }
    override func update(_ j: [String: Any]) {
        self.j = j
        label.stringValue = str(j, "label")
        col.toolTip = str(j, "note")
    }
}

final class SliderWidget: Widget {
    var row: SliderRow!
    var j: [String: Any] = [:]
    init(_ sec: LoopSection) {
        super.init()
        row = SliderRow { [unowned self, unowned sec] pos in
            let d = { (k: String) in self.j[k] as? Double ?? 0 }
            let (lo, hi, step) = (d("min"), d("max"), max(d("step"), 1e-6))
            var v = ((lo + pos * (hi - lo)) / step).rounded() * step
            if let snap = j["snap"] as? Double, abs(v - snap) < 2 * step { v = snap }
            let text = step >= 1 ? String(Int(v.rounded())) : String(format: "%.2f", v)
            sec.run([str(j, "send").replacingOccurrences(of: "{v}", with: text)])
        }
    }
    override var view: NSView { row }
    override func update(_ j: [String: Any]) {
        self.j = j
        let d = { (k: String) in j[k] as? Double ?? 0 }
        row.label.stringValue = str(j, "label")
        let span = d("max") - d("min")
        row.set(span > 0 ? (d("value") - d("min")) / span : 0, str(j, "text"))
    }
}

/// The loop drawn (from `loop view`, polled while the panel shows it).
final class LoopViewWidget: Widget {
    var j: [String: Any] = [:]
    let v: LoopView
    init(_ sec: LoopSection) {
        v = sec.view
        super.init()
        v.translatesAutoresizingMaskIntoConstraints = false
        v.heightAnchor.constraint(greaterThanOrEqualToConstant: 130).isActive = true
        v.setContentHuggingPriority(.init(1), for: .vertical)
        sec.view.onEdges = { [unowned self, unowned sec] a, b in
            sec.run([str(j, "edges").replacingOccurrences(of: "{a}", with: "\(a)")
                .replacingOccurrences(of: "{b}", with: "\(b)")])
        }
        sec.view.onBarOne = { [unowned self, unowned sec] i in
            sec.run([str(j, "bar1").replacingOccurrences(of: "{beat}", with: "\(i)")])
        }
    }
    override var view: NSView { v }
    override func update(_ j: [String: Any]) { self.j = j }
}

/// The saved loops, with a search field, by recording; each plays, renames or deletes.
final class BookmarksWidget: Widget {
    let col = NSStackView()
    let title = lineLabel(font: .boldSystemFont(ofSize: NSFont.systemFontSize), color: Plum.ink)
    let search = NSSearchField()
    let list = NSStackView()
    var j: [String: Any] = [:]
    unowned let sec: LoopSection
    init(_ sec: LoopSection) {
        self.sec = sec
        super.init()
        search.sendsSearchStringImmediately = true
        search.target = self
        search.action = #selector(searched)
        list.orientation = .vertical
        list.alignment = .leading
        list.spacing = 2
        let scroll = NSScrollView()
        scroll.drawsBackground = false
        scroll.hasVerticalScroller = true
        scroll.autohidesScrollers = true
        let clip = TopClip()
        clip.drawsBackground = false
        scroll.contentView = clip
        list.translatesAutoresizingMaskIntoConstraints = false
        scroll.documentView = list
        scroll.setContentHuggingPriority(.init(1), for: .vertical)
        col.orientation = .vertical
        col.alignment = .leading
        col.spacing = 8
        for v in [title, search, scroll] {
            col.addArrangedSubview(v)
            v.widthAnchor.constraint(equalTo: col.widthAnchor).isActive = true
        }
        list.widthAnchor.constraint(equalTo: clip.widthAnchor).isActive = true
    }
    override var view: NSView { col }
    @objc func searched() { fill() }
    override func update(_ j: [String: Any]) {
        // only when it changed: keeps the list still under the pointer
        if NSDictionary(dictionary: j).isEqual(to: self.j) { return }
        self.j = j
        title.stringValue = str(j, "title")
        search.placeholderString = str(j, "search_hint")
        fill()
    }
    private func icon(_ symbol: String, _ tip: String, _ act: @escaping () -> Void) -> NSButton {
        let b = ClosureButton(title: "", handler: act)
        b.isBordered = false
        b.image = NSImage(systemSymbolName: symbol, accessibilityDescription: tip)
        b.contentTintColor = Plum.soft
        b.toolTip = tip
        b.setContentHuggingPriority(.required, for: .horizontal)
        return b
    }
    func fill() {
        for v in list.arrangedSubviews { v.removeFromSuperview() }
        let q = search.stringValue.lowercased()
        let groups = j["groups"] as? [[String: Any]] ?? []
        let add = { (v: NSView) in
            self.list.addArrangedSubview(v)
            v.widthAnchor.constraint(equalTo: self.list.widthAnchor).isActive = true
        }
        var any = false
        for g in groups {
            let marks = (g["marks"] as? [[String: Any]] ?? []).filter { q.isEmpty || str($0, "search").contains(q) }
            if marks.isEmpty { continue }
            if let last = list.arrangedSubviews.last { list.setCustomSpacing(10, after: last) }
            any = true
            add(lineLabel(str(g, "title")))
            for m in marks {
                let play = PlumButton(str(m, "label"), flat: true) { [unowned self] in sec.run(lines(m, "play")) }
                play.toolTip = str(m, "label")
                play.setContentHuggingPriority(.init(1), for: .horizontal)
                play.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
                let ask = m["rename_ask"] as? [String: Any]
                var share: NSButton!
                share = icon("doc.on.doc", "Copy a message with the loop, to send") { [unowned self] in
                    guard sec.copy(str(m, "share")) else { return }
                    let b = share
                    b?.image = NSImage(systemSymbolName: "checkmark", accessibilityDescription: "Copied")
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) {
                        b?.image = NSImage(systemSymbolName: "doc.on.doc", accessibilityDescription: nil)
                    }
                }
                let row = NSStackView(views: [
                    play,
                    share,
                    icon("pencil", str(ask ?? [:], "title")) { [unowned self] in sec.run(lines(m, "rename"), ask: ask) },
                    icon("trash", "Delete the loop") { [unowned self] in sec.run(lines(m, "delete")) },
                ])
                row.spacing = 6
                add(row)
            }
        }
        if !any {
            let t = NSTextField(wrappingLabelWithString: groups.isEmpty ? str(j, "empty") : str(j, "no_match"))
            t.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
            t.textColor = Plum.soft
            add(t)
        }
    }
}

/// A clip view that starts its document at the top.
final class TopClip: NSClipView {
    override var isFlipped: Bool { true }
}

/// Closes on ⌘W: a menu bar app has no File menu to do it.
final class LoopNSWindow: NSWindow {
    override func performKeyEquivalent(with e: NSEvent) -> Bool {
        if e.modifierFlags.intersection(.deviceIndependentFlagsMask) == .command,
           e.charactersIgnoringModifiers == "w" {
            performClose(nil)
            return true
        }
        return super.performKeyEquivalent(with: e)
    }
}

/// The loop window's contents. Every row of the panel is placed by its id in `places`;
/// one it doesn't know goes under the rest, so a row added in Rust is never missing.
/// Built once for the panel's shape (row ids and item kinds) and then only updated, so
/// nothing is rebuilt under the pointer.
final class LoopSection: NSObject {
    enum Place {
        /// The window's title, the line on top, the "Bars" popover, the column on the right.
        case title, top, hint, bars, side
        /// A line of the middle: rows with the same number share it.
        case line(Int)
        /// A setting: in the menu's gear (panel.rs SETUP_ROWS).
        case setup
    }
    static let places: [String: Place] = [
        "now": .title, "info": .top, "strip": .top, "hint": .hint, "beat": .bars, "actions": .bars,
        "view": .line(0), "grab": .line(1), "transport": .line(1), "units": .line(2), "edit": .line(2),
        "speed": .line(3), "pitch": .line(4), "chips": .line(5), "bookmarks": .side,
        "share": .side, "sync": .side, "qr": .side, "scan": .side, "pair": .side, "unpair": .side,
        "stems_only": .setup, "mono": .setup,
    ]

    let send: (String) -> Void
    let view = LoopView(frame: NSRect(x: 0, y: 0, width: 500, height: 130))
    let root = PlumView(Plum.ground)
    let top = NSStackView(), hint = NSStackView(), main = NSStackView(), side = NSStackView(), bars = NSStackView()
    let away = lineLabel("", font: .systemFont(ofSize: NSFont.systemFontSize))
    var sideBox: PlumView!
    var barsButton: PlumButton!
    let barsPopover = NSPopover()
    var lineViews: [NSStackView] = []
    var rows: [(view: NSView, widgets: [Widget])?] = []
    var shape = ""
    var hasLoop = false
    var onTitle: (String) -> Void = { _ in }
    /// After a command: show the panel as it is now.
    var reload: () -> Void = {}

    init(send: @escaping (String) -> Void) {
        self.send = send
        super.init()
        for s in [main, side, bars] {
            s.orientation = .vertical
            s.alignment = .leading
        }
        main.spacing = 12
        bars.spacing = 10
        bars.edgeInsets = NSEdgeInsets(top: 14, left: 14, bottom: 14, right: 14)
        top.spacing = 8
        let vc = NSViewController()
        vc.view = bars
        barsPopover.contentViewController = vc
        barsPopover.behavior = .transient
        barsPopover.appearance = NSAppearance(named: .darkAqua)
        barsButton = PlumButton("Bars ▾") { [unowned self] in
            if barsPopover.isShown { return barsPopover.performClose(nil) }
            barsPopover.show(relativeTo: barsButton.bounds, of: barsButton, preferredEdge: .maxY)
        }
        barsButton.toolTip = "When the bar lines are off"

        let body = NSStackView(views: [top, hint, main])
        body.orientation = .vertical
        body.alignment = .leading
        body.spacing = 8
        sideBox = PlumView(Plum.side)
        for v in [body, side, sideBox!, away] as [NSView] { v.translatesAutoresizingMaskIntoConstraints = false }
        root.addSubview(body)
        root.addSubview(sideBox)
        sideBox.addSubview(side)
        root.addSubview(away)
        // the loop view takes the window's extra height (`render`)
        body.distribution = .fill
        main.setHuggingPriority(.init(1), for: .vertical)
        for v in [top, hint, main] { v.widthAnchor.constraint(equalTo: body.widthAnchor).isActive = true }
        NSLayoutConstraint.activate([
            body.leadingAnchor.constraint(equalTo: root.leadingAnchor, constant: 16),
            body.topAnchor.constraint(equalTo: root.topAnchor, constant: 14),
            body.bottomAnchor.constraint(equalTo: root.bottomAnchor, constant: -16),
            body.trailingAnchor.constraint(equalTo: sideBox.leadingAnchor, constant: -16),
            sideBox.topAnchor.constraint(equalTo: root.topAnchor),
            sideBox.bottomAnchor.constraint(equalTo: root.bottomAnchor),
            sideBox.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            sideBox.widthAnchor.constraint(equalToConstant: 250),
            side.topAnchor.constraint(equalTo: sideBox.topAnchor, constant: 14),
            side.bottomAnchor.constraint(equalTo: sideBox.bottomAnchor, constant: -12),
            side.leadingAnchor.constraint(equalTo: sideBox.leadingAnchor, constant: 12),
            side.trailingAnchor.constraint(equalTo: sideBox.trailingAnchor, constant: -12),
            away.centerXAnchor.constraint(equalTo: root.centerXAnchor),
            away.centerYAnchor.constraint(equalTo: root.centerYAnchor),
        ])
        self.body = body
    }
    private var body: NSStackView!

    /// Send `lines`, asking for a name first (`{name}` in them) if `ask` says so.
    func run(_ lines: [String], ask a: [String: Any]? = nil) {
        guard let a = a else {
            for l in lines { send(l) }
            reload()
            return
        }
        DispatchQueue.main.async { [self] in
            guard let name = ask(str(a, "title"), str(a, "text"), value: str(a, "value"), ok: str(a, "ok")) else { return }
            for l in lines { send(l.replacingOccurrences(of: "{name}", with: name)) }
            reload()
        }
    }

    /// The message `line` asks for, to the clipboard.
    func copy(_ line: String) -> Bool {
        guard let t = requestAny(line) as? String else { return false }
        NSPasteboard.general.clearContents()
        return NSPasteboard.general.setString(t, forType: .string)
    }

    /// A name from the person (nil: cancelled).
    func ask(_ title: String, _ text: String, value: String, ok: String) -> String? {
        NSApp.activate(ignoringOtherApps: true)
        let a = NSAlert()
        a.messageText = title
        a.informativeText = text
        a.addButton(withTitle: ok.isEmpty ? "OK" : ok)
        a.addButton(withTitle: "Cancel")
        let f = NSTextField(frame: NSRect(x: 0, y: 0, width: 260, height: 24))
        f.stringValue = value
        a.accessoryView = f
        a.window.initialFirstResponder = f
        guard a.runModal() == .alertFirstButtonReturn else { return nil }
        // (a pasted message can have line breaks, and a line is what's sent)
        let name = f.stringValue.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ")
        return name.isEmpty ? nil : name
    }

    /// Show the panel; nil: there's none, and `why`.
    func render(_ panel: [String: Any]?, why: String = "") {
        let rowsJ = panel?["rows"] as? [[String: Any]] ?? []
        body.isHidden = rowsJ.isEmpty
        sideBox.isHidden = rowsJ.isEmpty
        away.isHidden = !rowsJ.isEmpty
        away.stringValue = why
        hasLoop = false
        if rowsJ.isEmpty {
            view.pic = nil
            onTitle("stemflow loop")
            return
        }
        let sig = rowsJ.map { r in
            str(r, "id") + ":" + (r["items"] as? [[String: Any]] ?? []).map { str($0, "kind") }.joined(separator: ",")
        }.joined(separator: "|")
        if sig != shape { build(rowsJ, sig) }
        for (r, j) in zip(rows, rowsJ) {
            let hidden = j["hidden"] as? Bool ?? false
            let items = j["items"] as? [[String: Any]] ?? []
            if str(j, "id") == "view" { hasLoop = !hidden }
            if str(j, "id") == "now", let i = items.first { onTitle(str(i, "text")) }
            guard let r = r else { continue }
            if r.view.isHidden != hidden { r.view.isHidden = hidden }
            for (w, i) in zip(r.widgets, items) { w.update(i) }
        }
        for l in lineViews { l.isHidden = l.arrangedSubviews.allSatisfy { $0.isHidden } }
        if !hasLoop { view.pic = nil }
        // without a loop to draw, the rows stay together at the top
        main.distribution = hasLoop ? .fill : .gravityAreas
    }

    private func build(_ rowsJ: [[String: Any]], _ sig: String) {
        for s in [top, hint, main, side, bars] { s.arrangedSubviews.forEach { $0.removeFromSuperview() } }
        shape = sig
        lineViews = (0..<6).map { _ in
            let l = NSStackView()
            l.spacing = 16
            l.alignment = .bottom
            return l
        }
        let wide = { (v: NSView, s: NSStackView) in
            s.addArrangedSubview(v)
            v.widthAnchor.constraint(equalTo: s.widthAnchor).isActive = true
        }
        for l in lineViews { wide(l, main) }
        rows = rowsJ.map { j in
            let id = str(j, "id")
            let place = LoopSection.places[id]
            switch place {
            case .setup, .title: return nil
            case .top, .hint, .bars, .side, .line, nil: break
            }
            let ws: [Widget] = (j["items"] as? [[String: Any]] ?? []).map { i in
                makeWidget(PanelKind(rawValue: str(i, "kind")) ?? .text, self)
            }
            let row = NSStackView(views: ws.map { $0.view })
            row.spacing = 6
            row.distribution = ws.contains { $0 is ChoiceWidget } ? .fill : .fillEqually
            switch place {
            case .top:
                // the text takes the room, the buttons stay at the right
                row.setContentHuggingPriority(id == "info" ? .init(1) : .required, for: .horizontal)
                top.addArrangedSubview(row)
            case .hint: hint.addArrangedSubview(row)
            case .bars: bars.addArrangedSubview(row)
            case .side:
                wide(row, side)
            case .line(let n):
                // choices as wide as they are; the rest share what's left
                row.setContentHuggingPriority(id == "units" ? .required : .defaultLow, for: .horizontal)
                lineViews[n].addArrangedSubview(row)
                if id == "view" {
                    lineViews[n].setHuggingPriority(.init(1), for: .vertical)
                    for v in [row, view] {
                        v.heightAnchor.constraint(equalTo: lineViews[n].heightAnchor).isActive = true
                    }
                }
            case .setup, .title, nil: wide(row, main)
            }
            return (row, ws)
        }
        top.addArrangedSubview(barsButton)
    }
}
