// The menu bar panel's contents: the mixer stemflow declares (`mix panel`,
// src/mixer.rs), drawn. A strip per instrument that's split out, what's left in the band
// to split out, the loop's buttons, and the settings behind the gear. The texts, colours
// and the lines the controls send all come from stemflow; a Rust test checks that every
// field of the panel is read here.

import AppKit

/// "#RRGGBB"
func hex(_ s: String) -> NSColor {
    let v = Int(s.dropFirst(), radix: 16) ?? 0x808080
    return NSColor(srgbRed: CGFloat(v >> 16 & 255) / 255, green: CGFloat(v >> 8 & 255) / 255,
                   blue: CGFloat(v & 255) / 255, alpha: 1)
}

/// The muted plum both windows are in (the instruments' colours come with the panel).
enum Plum {
    static let ground = hex("#231B26"), dark = hex("#19131C"), side = hex("#1E1721"), track = hex("#352A39")
    static let button = hex("#3B2F40"), dim = hex("#2C2330"), pressed = hex("#4B3D51")
    static let ink = hex("#F4EEF2"), soft = hex("#BBAEBF"), green = hex("#B4C98A"), live = hex("#E3A46F")
}

/// A plain background.
final class PlumView: NSView {
    let color: NSColor
    init(_ color: NSColor) {
        self.color = color
        super.init(frame: .zero)
    }
    required init?(coder: NSCoder) { fatalError() }
    override func draw(_ dirty: NSRect) {
        color.setFill()
        bounds.fill()
    }
}

/// A flat rounded button: `on` green, `accent` orange, else plum.
final class PlumButton: ClosureButton {
    var fillColor = Plum.button { didSet { needsDisplay = true } }
    var ink = Plum.ink { didSet { needsDisplay = true } }
    var radius: CGFloat = 6
    var pad: CGFloat = 9
    var flat = false
    private var hover = false

    convenience init(_ title: String, flat: Bool = false, handler: @escaping () -> Void) {
        self.init(title: title, handler: handler)
        self.flat = flat
        isBordered = false
        font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        setContentHuggingPriority(.defaultLow, for: .horizontal)
        setContentCompressionResistancePriority(.init(740), for: .horizontal)
    }

    /// A `button` item of a panel.
    func show(_ j: [String: Any]) {
        isEnabled = j["enabled"] as? Bool ?? true
        set(str(j, "label"), on: j["on"] as? Bool ?? false, accent: j["accent"] as? Bool ?? false)
    }

    func set(_ label: String, on: Bool, accent: Bool = false) {
        if title != label { title = label }
        fillColor = on ? Plum.green : accent && isEnabled ? Plum.live : Plum.button
        ink = on || accent && isEnabled ? Plum.dark : Plum.ink
        setAccessibilityValue(on ? "on" : nil)
    }

    private var text: NSAttributedString {
        let p = NSMutableParagraphStyle()
        p.alignment = flat ? .left : .center
        p.lineBreakMode = .byTruncatingTail
        return NSAttributedString(string: title, attributes: [
            .font: font ?? .systemFont(ofSize: 11), .paragraphStyle: p,
            .foregroundColor: isEnabled ? ink : ink.withAlphaComponent(0.4),
        ])
    }

    override var intrinsicContentSize: NSSize {
        let s = text.size()
        return NSSize(width: ceil(s.width) + 2 * (flat ? 5 : pad), height: max(ceil(s.height) + 8, 22))
    }

    override func draw(_ dirty: NSRect) {
        let box = NSBezierPath(roundedRect: bounds, xRadius: radius, yRadius: radius)
        if !flat || hover {
            (isEnabled ? fillColor : Plum.dim).setFill()
            box.fill()
        }
        if isHighlighted || hover && isEnabled && !flat {
            NSColor.white.withAlphaComponent(isHighlighted ? 0.18 : 0.08).setFill()
            box.fill()
        }
        let h = ceil(text.size().height), p: CGFloat = flat ? 5 : 2
        text.draw(in: NSRect(x: p, y: (bounds.height - h) / 2, width: bounds.width - 2 * p, height: h))
    }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(rect: bounds, options: [.mouseEnteredAndExited, .activeAlways], owner: self))
    }
    override func mouseEntered(with e: NSEvent) { hover = true; needsDisplay = true }
    override func mouseExited(with e: NSEvent) { hover = false; needsDisplay = true }
    override var focusRingMaskBounds: NSRect { bounds }
    override func drawFocusRingMask() { NSBezierPath(roundedRect: bounds, xRadius: radius, yRadius: radius).fill() }
}

/// An instrument's level: one thick bar with its name and its % inside. It runs to
/// `max`, with the original level (1) at a notch, `knee` of the way along.
final class LevelBar: NSView {
    var onChange: (Double) -> Void = { _ in }
    private var j: [String: Any] = [:]
    private var maxLevel = 2.0, knee = 0.7
    private var level = 1.0
    private var text = ""
    private var dragging = false
    /// When it was last moved: for a moment, what stemflow says may be older.
    private var moved = Date.distantPast

    private var loading: Bool { j["loading"] as? Bool ?? false }

    func update(_ j: [String: Any], max: Double, knee: Double) {
        self.j = j
        (maxLevel, self.knee) = (max, knee)
        if !dragging && Date().timeIntervalSince(moved) > 0.4 {
            level = j["level"] as? Double ?? 1
            text = str(j, "text")
        }
        needsDisplay = true
    }

    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    override var mouseDownCanMoveWindow: Bool { false }
    override var intrinsicContentSize: NSSize { NSSize(width: NSView.noIntrinsicMetric, height: 24) }

    private func set(_ v: Double) {
        level = Swift.min(Swift.max(v, 0), maxLevel)
        text = "\(Int((level * 100).rounded()))%"
        needsDisplay = true
        moved = Date()
        onChange(level)
    }

    private func at(_ e: NSEvent) {
        let p = Double(Swift.min(Swift.max(convert(e.locationInWindow, from: nil).x / bounds.width, 0), 1))
        // it catches at the original level
        set(abs(p - knee) < 0.02 ? 1 : p < knee ? p / knee : 1 + (p - knee) / (1 - knee) * (maxLevel - 1))
    }

    override func mouseDown(with e: NSEvent) {
        if loading { return }
        dragging = true
        at(e)
    }
    override func mouseDragged(with e: NSEvent) { if dragging { at(e) } }
    override func mouseUp(with e: NSEvent) { dragging = false }

    override func scrollWheel(with e: NSEvent) {
        let d = Double(e.scrollingDeltaY - e.scrollingDeltaX) * (e.hasPreciseScrollingDeltas ? 0.004 : 0.05)
        if !loading && d != 0 { set(level + d) }
    }

    override func keyDown(with e: NSEvent) {
        switch e.specialKey {
        case .rightArrow where !loading: set(level + 0.05)
        case .leftArrow where !loading: set(level - 0.05)
        default: super.keyDown(with: e)
        }
    }

    override func draw(_ dirty: NSRect) {
        let (w, h) = (bounds.width, bounds.height)
        let heard = j["heard"] as? Bool ?? true
        NSGraphicsContext.saveGraphicsState()
        defer { NSGraphicsContext.restoreGraphicsState() }
        NSBezierPath(roundedRect: bounds, xRadius: 7, yRadius: 7).addClip()
        Plum.track.setFill()
        bounds.fill()
        let faint: CGFloat = heard && !loading ? 1 : 0.4
        let p = level <= 1 ? level * knee : knee + (level - 1) / (maxLevel - 1) * (1 - knee)
        let x = CGFloat(p) * w
        hex(str(j, "fill")).withAlphaComponent(faint).setFill()
        NSRect(x: 0, y: 0, width: x, height: h).fill(using: .sourceOver)
        if x > 0 {
            hex(str(j, "bright")).withAlphaComponent(faint).setFill()
            NSRect(x: x - 2, y: 0, width: 2, height: h).fill(using: .sourceOver)
        }
        // the original level
        NSColor.white.withAlphaComponent(0.35).setFill()
        let k = (CGFloat(knee) * w).rounded()
        for y in [0, h - 4] { NSRect(x: k, y: y, width: 1, height: 4).fill(using: .sourceOver) }

        let ink = Plum.ink.withAlphaComponent(heard && !loading ? 1 : 0.55)
        let put = { (s: String, font: NSFont, right: Bool) in
            let a = NSAttributedString(string: s, attributes: [.font: font, .foregroundColor: ink])
            let z = a.size()
            a.draw(at: NSPoint(x: right ? w - z.width - 9 : 9, y: (h - z.height) / 2))
        }
        put(str(j, "label"), .systemFont(ofSize: 12, weight: .medium), false)
        put(loading ? "loading…" : text, .monospacedDigitSystemFont(ofSize: 11, weight: .regular), true)
    }

    override var focusRingMaskBounds: NSRect { bounds }
    override func drawFocusRingMask() { NSBezierPath(roundedRect: bounds, xRadius: 7, yRadius: 7).fill() }

    override func isAccessibilityElement() -> Bool { true }
    override func accessibilityRole() -> NSAccessibility.Role? { .slider }
    override func accessibilityLabel() -> String? { str(j, "label") }
    override func accessibilityValue() -> Any? { text }
    override func accessibilityPerformIncrement() -> Bool { set(level + 0.05); return true }
    override func accessibilityPerformDecrement() -> Bool { set(level - 0.05); return true }
}

/// ●, the instrument's own colour: split out; press to put it back into the band.
final class DotButton: ClosureButton {
    var color: NSColor? { didSet { needsDisplay = true } }
    var filled = true
    override var intrinsicContentSize: NSSize { NSSize(width: 20, height: 24) }
    override func draw(_ dirty: NSRect) {
        guard let c = color else { return }
        let r = NSRect(x: bounds.midX - 6, y: bounds.midY - 6, width: 12, height: 12)
        c.withAlphaComponent(isHighlighted ? 0.5 : 1).set()
        let dot = NSBezierPath(ovalIn: r)
        if filled { dot.fill() } else { dot.stroke() }
    }
}

/// One strip: ● back into the band, the level, mute, solo.
final class StripView: NSStackView {
    private var j: [String: Any] = [:]
    private let bar = LevelBar()
    private let dot = DotButton(title: "") {}
    private let mute = PlumButton("M") {}
    private let solo = PlumButton("S") {}

    convenience init(send: @escaping (String) -> Void) {
        self.init(frame: .zero)
        spacing = 5
        let go = { [unowned self] (k: String) in
            lines(j[k] as? [String: Any] ?? [:], "send").forEach(send)
        }
        dot.isBordered = false
        dot.handler = { go("fold") }
        mute.handler = { go("mute") }
        solo.handler = { go("solo") }
        bar.onChange = { [unowned self] v in
            send(str(j, "send").replacingOccurrences(of: "{v}", with: String(format: "%.3f", v)))
        }
        for v in [dot, bar, mute, solo] as [NSView] { addArrangedSubview(v) }
        for b in [mute, solo] {
            b.font = .systemFont(ofSize: 11, weight: .bold)
            b.pad = 3
            b.widthAnchor.constraint(equalToConstant: 24).isActive = true
            b.heightAnchor.constraint(equalToConstant: 24).isActive = true
        }
        dot.setContentHuggingPriority(.required, for: .horizontal)
    }

    func update(_ j: [String: Any], max: Double, knee: Double) {
        self.j = j
        bar.update(j, max: max, knee: knee)
        let bright = hex(str(j, "bright"))
        // the band keeps the dot's room, so the bars line up
        let fold = j["fold"] as? [String: Any]
        dot.color = fold == nil ? nil : bright
        dot.filled = fold?["on"] as? Bool ?? true
        dot.isEnabled = fold != nil
        dot.toolTip = fold.map { str($0, "tip") }
        dot.setAccessibilityLabel(dot.toolTip)
        for (b, k) in [(mute, "mute"), (solo, "solo")] {
            let t = j[k] as? [String: Any] ?? [:]
            let on = t["on"] as? Bool ?? false
            b.fillColor = on ? bright : Plum.dim
            b.ink = on ? Plum.dark : Plum.soft
            b.toolTip = str(t, "tip")
            b.setAccessibilityLabel(b.toolTip)
            b.setAccessibilityValue(on ? "on" : "off")
        }
    }
}

/// The whole panel. Built once for its strips and chips, then only updated, so nothing
/// moves under the pointer.
final class MixView: NSView {
    static let width: CGFloat = 340
    private let send: (String) -> Void
    private let col = NSStackView()
    private let title = lineLabel("stemflow", font: .boldSystemFont(ofSize: NSFont.systemFontSize), color: Plum.ink)
    private let subtitle = NSTextField(wrappingLabelWithString: "")
    let clef = ClosureButton(title: "") {}
    let gear = ClosureButton(title: "") {}
    private let strips = NSStackView(), rest = NSStackView(), transport = NSStackView(), foot = NSStackView()
    private let caption = lineLabel()
    private var full: PlumButton!
    let loopButton = PlumButton("") {}
    private var stripShape: [String] = [], restShape = ""
    private var j: [String: Any] = [:]
    var windowOpen = false
    /// The settings, for the gear's menu.
    var setup: [[String: Any]] { j["setup"] as? [[String: Any]] ?? [] }
    /// After a change of height.
    var onResize: () -> Void = {}

    init(send: @escaping (String) -> Void) {
        self.send = send
        super.init(frame: NSRect(x: 0, y: 0, width: MixView.width, height: 100))
        clef.isBordered = false
        clef.toolTip = "Start or stop stemflow"
        clef.setAccessibilityLabel(clef.toolTip)
        gear.isBordered = false
        gear.image = NSImage(systemSymbolName: "gearshape", accessibilityDescription: "Settings")
        gear.contentTintColor = Plum.soft
        gear.toolTip = "Model, mono, beat click, log, quit"
        for b in [clef, gear] { b.setContentHuggingPriority(.required, for: .horizontal) }
        subtitle.font = .systemFont(ofSize: NSFont.smallSystemFontSize)
        subtitle.isSelectable = false
        let texts = NSStackView(views: [title, subtitle])
        texts.orientation = .vertical
        texts.alignment = .leading
        texts.spacing = 0
        texts.setContentHuggingPriority(.init(1), for: .horizontal)
        let head = NSStackView(views: [clef, texts, gear])
        head.spacing = 8

        for s in [strips, rest] {
            s.orientation = .vertical
            s.alignment = .leading
            s.spacing = 5
        }
        transport.spacing = 4
        transport.distribution = .fillProportionally
        full = PlumButton("") { [unowned self] in lines(j["full"] as? [String: Any] ?? [:], "send").forEach(send) }
        foot.addArrangedSubview(full)
        foot.addArrangedSubview(loopButton)
        foot.spacing = 6
        foot.distribution = .fillProportionally

        col.orientation = .vertical
        col.alignment = .leading
        col.spacing = 8
        col.translatesAutoresizingMaskIntoConstraints = false
        addSubview(col)
        for v in [head, strips, rest, caption, transport, foot] {
            col.addArrangedSubview(v)
            v.widthAnchor.constraint(equalTo: col.widthAnchor).isActive = true
        }
        col.setCustomSpacing(4, after: caption)
        subtitle.preferredMaxLayoutWidth = MixView.width - 28 - 80
        NSLayoutConstraint.activate([
            col.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 14),
            col.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -14),
            col.topAnchor.constraint(equalTo: topAnchor, constant: 12),
            col.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -12),
            widthAnchor.constraint(equalToConstant: MixView.width),
        ])
        off("")
    }
    required init?(coder: NSCoder) { fatalError() }

    /// The popover's own frame view behind this one gets the colour too, so its arrow
    /// matches.
    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        guard let frame = window?.contentView?.superview, backdrop.superview !== frame else { return }
        backdrop.frame = frame.bounds
        backdrop.autoresizingMask = [.width, .height]
        frame.addSubview(backdrop, positioned: .below, relativeTo: frame.subviews.first)
    }
    private let backdrop = PlumView(Plum.ground)

    override func draw(_ dirty: NSRect) {
        Plum.ground.setFill()
        bounds.fill()
    }

    /// Not running: what there is to say about it.
    func off(_ text: String) {
        j = [:]
        title.stringValue = "stemflow"
        subtitle.stringValue = text
        subtitle.textColor = Plum.soft
        subtitle.maximumNumberOfLines = 3
        subtitle.isHidden = text.isEmpty
        for v in [strips, rest, caption, transport, foot] { v.isHidden = true }
        onResize()
    }

    /// `icon(behind)`: the clef, yellow while the model can't keep up.
    func render(_ p: [String: Any], icon: (Bool) -> NSImage) {
        j = p
        let notice = p["notice"] as? Bool ?? false
        title.stringValue = str(p, "title")
        title.toolTip = title.stringValue
        subtitle.stringValue = str(p, "subtitle")
        subtitle.toolTip = subtitle.stringValue
        subtitle.isHidden = subtitle.stringValue.isEmpty
        subtitle.textColor = notice ? Plum.live : Plum.soft
        subtitle.maximumNumberOfLines = notice ? 3 : 1
        subtitle.cell?.truncatesLastVisibleLine = true
        clef.image = icon(p["behind"] as? Bool ?? false)

        let ss = p["strips"] as? [[String: Any]] ?? []
        let ids = ss.map { str($0, "id") }
        if ids != stripShape {
            stripShape = ids
            strips.arrangedSubviews.forEach { $0.removeFromSuperview() }
            for _ in ids {
                let v = StripView(send: send)
                strips.addArrangedSubview(v)
                v.widthAnchor.constraint(equalTo: strips.widthAnchor).isActive = true
            }
        }
        let (top, knee) = (p["max"] as? Double ?? 2, p["knee"] as? Double ?? 0.7)
        for (v, s) in zip(strips.arrangedSubviews, ss) { (v as? StripView)?.update(s, max: top, knee: knee) }
        strips.isHidden = false
        renderRest(p)

        let f = p["full"] as? [String: Any] ?? [:]
        full.isEnabled = f["enabled"] as? Bool ?? true
        full.set(str(f, "label"), on: false)
        let buttons = p["transport"] as? [[String: Any]] ?? []
        caption.isHidden = buttons.isEmpty
        caption.stringValue = str(p, "transport_title")
        transport.isHidden = buttons.isEmpty
        while transport.arrangedSubviews.count < buttons.count {
            let k = transport.arrangedSubviews.count
            let b = PlumButton("") { [unowned self] in
                let t = j["transport"] as? [[String: Any]] ?? []
                if k < t.count { lines(t[k], "send").forEach(send) }
            }
            b.pad = 5
            transport.addArrangedSubview(b)
        }
        for (k, v) in transport.arrangedSubviews.enumerated() {
            v.isHidden = k >= buttons.count
            if k < buttons.count { (v as? PlumButton)?.show(buttons[k]) }
        }
        foot.isHidden = false
        loopButton.isHidden = !(p["loop_window"] as? Bool ?? false)
        loopButton.set(windowOpen ? "Hide the loop window" : "Show the loop window", on: false)
        onResize()
    }

    /// "In the band:" and a chip for each, as many to a line as fit.
    private func renderRest(_ p: [String: Any]) {
        let rs = p["rest"] as? [[String: Any]] ?? []
        rest.isHidden = rs.isEmpty
        let shape = rs.map { str($0, "id") + str($0, "label") }.joined(separator: "|")
        if shape == restShape { return }
        restShape = shape
        rest.arrangedSubviews.forEach { $0.removeFromSuperview() }
        let lead = lineLabel(str(p, "rest_title"))
        lead.setContentCompressionResistancePriority(.required, for: .horizontal)
        var views: [NSView] = [lead]
        for r in rs {
            let b = PlumButton("+ " + str(r, "label")) { [unowned self] in lines(r, "send").forEach(send) }
            (b.fillColor, b.ink, b.radius) = (Plum.dim, hex(str(r, "bright")), 11)
            b.toolTip = str(r, "tip")
            b.setAccessibilityLabel(b.toolTip)
            b.setContentHuggingPriority(.required, for: .horizontal)
            views.append(b)
        }
        var line: NSStackView?, used: CGFloat = 0
        for v in views {
            let w = v.intrinsicContentSize.width + 5
            if line == nil || used + w > MixView.width - 28 {
                let l = NSStackView()
                l.spacing = 5
                rest.addArrangedSubview(l)
                (line, used) = (l, 0)
            }
            line?.addArrangedSubview(v)
            used += w
        }
    }
}

/// The gear's menu: a setting of the panel (`setup`), as menu items. The kinds are the
/// loop panel's (PanelKind); the ones that aren't settings have no menu item.
func settingItems(_ j: [String: Any], send: @escaping (String) -> Void) -> [NSMenuItem] {
    guard let kind = PanelKind(rawValue: str(j, "kind")) else { return [] }
    switch kind {
    case .text:
        let i = NSMenuItem(title: str(j, "text"), action: nil, keyEquivalent: "")
        i.isEnabled = false
        return [i]
    case .button, .switch:
        let i = ClosureItem(str(j, "label")) { lines(j, "send").forEach(send) }
        i.state = j["on"] as? Bool ?? false ? .on : .off
        i.toolTip = str(j, "tip")
        return [i]
    case .choice:
        let options = j["options"] as? [[String: Any]] ?? []
        let i = NSMenuItem(title: str(j, "title"), action: nil, keyEquivalent: "")
        let sub = NSMenu()
        for (k, o) in options.enumerated() {
            let m = ClosureItem(str(o, "label")) { lines(o, "send").forEach(send) }
            m.state = k == j["selected"] as? Int ? .on : .off
            sub.addItem(m)
        }
        i.submenu = sub
        return [i]
    case .nudge, .slider, .loopView, .bookmarks:
        return []
    }
}
