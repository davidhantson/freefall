import AppKit
import Combine
import SwiftUI

/// Transparent panel covering one screen at screen-saver level. Click-through
/// everywhere except over a pill (stop, cancel, now): `OverlayController`
/// turns mouse events on only while the pointer is over one. Never activates
/// Freefall. `sharingType = .none` keeps it out of ScreenCaptureKit unless the
/// user lets the model see Freefall.
final class OverlayPanel: NSPanel {
    let displayID: CGDirectDisplayID

    init(screen: NSScreen, displayID: CGDirectDisplayID) {
        self.displayID = displayID
        super.init(contentRect: screen.frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered, defer: false)
        level = .screenSaver
        isOpaque = false
        backgroundColor = .clear
        hasShadow = false
        ignoresMouseEvents = true
        isReleasedWhenClosed = false
        hidesOnDeactivate = false
        becomesKeyOnlyIfNeeded = true
        collectionBehavior = [.canJoinAllSpaces, .stationary, .fullScreenAuxiliary, .ignoresCycle]
        sharingType = .none
        setFrame(screen.frame, display: false)
    }
    /// Drive mode lets clicks through this window only while it ignores mouse events.
    override var ignoresMouseEvents: Bool {
        didSet {
            OwnWindows.set(windowNumber, ignoresMouseEvents: ignoresMouseEvents)
            OwnWindows.setKind(windowNumber, "overlay")
        }
    }
    override var canBecomeKey: Bool { true }  // Esc on the confirmation pill
    override var canBecomeMain: Bool { false }

    /// Input Freefall posted itself never reaches the pill: the agent cannot
    /// answer its own question.
    override func sendEvent(_ event: NSEvent) {
        if Self.dropsInjected(event.type, event.cgEvent) { return }
        super.sendEvent(event)
    }

    static func dropsInjected(_ type: NSEvent.EventType, _ event: CGEvent?) -> Bool {
        InjectedInput.dropsAtOwnWindow(type, event)
    }
}

/// The single communication capsule's frame.
struct CapsuleFrameKey: PreferenceKey {
    static var defaultValue: CGRect = .null
    static func reduce(value: inout CGRect, nextValue: () -> CGRect) {
        let n = nextValue()
        if !n.isNull { value = n }
    }
}

/// The Stop button's frame on the label pill or capsule.
struct StopFrameKey: PreferenceKey {
    static var defaultValue: CGRect = .null
    static func reduce(value: inout CGRect, nextValue: () -> CGRect) {
        let n = nextValue()
        if !n.isNull { value = n }
    }
}

/// Everything drawn on one screen: ink, trail, ripple, buddy and communication capsule.
struct OverlayRootView: View {
    @ObservedObject var model: BuddyModel
    /// Quartz origin of this screen (global points, top-left).
    let origin: CGPoint
    let size: CGSize
    /// Every screen (this one at `index`), for where the pill goes.
    var screens: [PillPlacement.Screen] = []
    var index = 0
    func local(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x - origin.x, y: p.y - origin.y) }

    var capsuleHere: Bool { model.capsuleScreen == index && model.indicatorKind == .capsule }

    var body: some View {
        let pose = model.pose
        let tip = local(pose.tip)
        let onThisScreen = CGRect(origin: .zero, size: size).insetBy(dx: -60, dy: -60).contains(tip)
        let visible = screens.indices.contains(index)
            ? screens[index].visible.offsetBy(dx: -origin.x, dy: -origin.y) : CGRect(origin: .zero, size: size)
        ZStack(alignment: .topLeading) {
            Color.clear
            if !model.ink.isEmpty { InkLayer(inks: model.ink, origin: origin, time: pose.time) }
            if !pose.trail.isEmpty && !Theme.Motion.reduce {
                Canvas { ctx, _ in
                    for d in pose.trail {
                        let p = local(d.point)
                        ctx.fill(Path(ellipseIn: CGRect(x: p.x - d.size / 2, y: p.y - d.size / 2, width: d.size, height: d.size)),
                                 with: .color(Theme.Palette.canopy.opacity(d.alpha)))
                    }
                }
                .allowsHitTesting(false)
            }
            if let r = model.ripple {
                let k = max(0, (pose.time - r.time) / 0.6)
                Circle().stroke(Theme.Palette.canopy, lineWidth: 2)
                    .frame(width: 26, height: 26)
                    .scaleEffect(0.4 + 1.2 * k)
                    .opacity(max(0, 0.7 * (1 - k)))
                    .position(local(r.point))
                    .allowsHitTesting(false)
            }
            if model.visible && onThisScreen {
                BuddyView(state: model.state, micLevel: model.micLevel, time: pose.time, breath: pose.breath,
                          burst: model.burstStart.map { pose.time - $0 })
                    .scaleEffect(pose.scale, anchor: UnitPoint(x: 16 / 28, y: 16 / 28))
                    .rotationEffect(.degrees(pose.tilt), anchor: UnitPoint(x: 16 / 28, y: 16 / 28))
                    .position(x: tip.x - 3 + 14 + pose.shake, y: tip.y - 3 + 14)
                    .allowsHitTesting(false)
            }
            if capsuleHere {
                ActivityCapsule(model: model, time: pose.time, visible: visible)
                    .background(GeometryReader { g in
                        Color.clear.preference(key: CapsuleFrameKey.self, value: g.frame(in: .named("overlay")))
                    })
                    // Centre in the chosen visible frame, with a fixed top.
                    .frame(width: visible.width, alignment: .top)
                    .offset(x: visible.minX, y: ActivityIndicator.capsuleAnchor(visible: visible).y)
                    .transition(.opacity)
                    .animation(Theme.Motion.snappy, value: model.indicatorKind)
            }
        }
        .coordinateSpace(name: "overlay")
        .frame(width: size.width, height: size.height, alignment: .topLeading)
        .onPreferenceChange(StopFrameKey.self) { r in
            guard model.capsuleScreen == index else { return }
            model.stopRect = r.isNull ? nil : r.offsetBy(dx: origin.x, dy: origin.y)
        }
        .onPreferenceChange(CapsuleFrameKey.self) { r in
            guard model.capsuleScreen == index else { return }
            model.capsuleRect = r.isNull ? nil : r.offsetBy(dx: origin.x, dy: origin.y)
        }
        .accessibilityHidden(!capsuleHere)
    }
}

/// All ink on one screen, drawn in one canvas. Shapes are clipped to their
/// `clip` rects (the target app's windows); labels are not, so a label next
/// to a window edge stays readable.
struct InkLayer: View {
    let inks: [BuddyModel.Ink]
    let origin: CGPoint
    let time: Double

    var body: some View {
        Canvas { ctx, size in
            for ink in inks {
                var c = ctx
                c.opacity = ink.opacity(at: time)
                let r = ink.rect.offsetBy(dx: -origin.x, dy: -origin.y)
                if let clip = ink.clip, ink.shape != "label" {
                    var p = Path()
                    for w in clip { p.addRect(w.offsetBy(dx: -origin.x, dy: -origin.y)) }
                    c.clip(to: p)
                }
                switch ink.shape {
                case "circle":
                    c.stroke(Path(ellipseIn: r), with: .color(ink.color), lineWidth: 3)
                case "highlight":
                    let p = Path(roundedRect: r.insetBy(dx: -3, dy: -3), cornerRadius: 6)
                    c.fill(p, with: .color(ink.color.opacity(0.14)))
                    c.stroke(p, with: .color(ink.color), lineWidth: 2.5)
                case "arrow":
                    guard let e = ink.end else { continue }
                    Self.arrow(&c, from: r.origin, to: CGPoint(x: e.x - origin.x, y: e.y - origin.y), color: ink.color)
                case "label":
                    Self.label(&c, ink.text ?? "", near: r, size: size, color: ink.color)
                case "text":
                    c.draw(c.resolve(Text(ink.text ?? "").font(Theme.Typography.headline).foregroundColor(ink.color)),
                           at: CGPoint(x: r.midX, y: r.midY))
                default:  // rect (inspect)
                    c.stroke(Path(roundedRect: r, cornerRadius: 6), with: .color(ink.color),
                             style: StrokeStyle(lineWidth: 2, dash: [6, 4]))
                }
            }
        }
        .allowsHitTesting(false)
    }

    static func arrow(_ c: inout GraphicsContext, from a: CGPoint, to b: CGPoint, color: Color) {
        let angle = atan2(b.y - a.y, b.x - a.x), head: CGFloat = 14
        var line = Path()
        line.move(to: a)
        line.addLine(to: CGPoint(x: b.x - cos(angle) * head * 0.6, y: b.y - sin(angle) * head * 0.6))
        c.stroke(line, with: .color(color), style: StrokeStyle(lineWidth: 3, lineCap: .round))
        var tip = Path()
        tip.move(to: b)
        tip.addLine(to: CGPoint(x: b.x - cos(angle - .pi / 7) * head, y: b.y - sin(angle - .pi / 7) * head))
        tip.addLine(to: CGPoint(x: b.x - cos(angle + .pi / 7) * head, y: b.y - sin(angle + .pi / 7) * head))
        tip.closeSubpath()
        c.fill(tip, with: .color(color))
    }

    /// A bubble below the target (above it near the bottom edge), kept on screen.
    static func label(_ c: inout GraphicsContext, _ text: String, near r: CGRect, size: CGSize, color: Color) {
        guard !text.isEmpty else { return }
        let t = c.resolve(Text(text).font(Theme.Typography.headline).foregroundColor(.white))
        let m = t.measure(in: CGSize(width: 280, height: 60))
        let w = m.width + 20, h = m.height + 10
        let below = r.maxY + 10 + h < size.height
        let x = min(max(8, r.midX - w / 2), size.width - w - 8)
        let y = below ? r.maxY + 10 : r.minY - 10 - h
        let box = CGRect(x: x, y: y, width: w, height: h)
        c.fill(Path(roundedRect: box, cornerRadius: h / 2), with: .color(color))
        c.draw(t, in: box.insetBy(dx: 10, dy: 5))
    }
}

/// One communication surface; confirmation always wins over status and text.
struct ActivityCapsule: View {
    @ObservedObject var model: BuddyModel
    let time: Double
    let visible: CGRect

    enum Slot: Equatable { case confirm, label, empty }

    static func slot(for model: BuddyModel) -> Slot {
        if model.confirm != nil { return .confirm }
        if model.indicatorKind == .capsule { return .label }
        return .empty
    }

    var message: BuddyModel.Bubble? {
        guard let b = model.bubble else { return nil }
        switch b.style {
        case .say: return b
        case .transcript: return model.state == .working || model.state == .waiting ? nil : b
        case .step: return nil  // the current step is the compact status line
        }
    }

    var body: some View {
        let width = ActivityIndicator.capsuleWidth(visible: visible)
        let alpha = model.capsuleAlpha
        let statusAlpha = ActivityIndicator.statusAlpha(proximity: alpha, state: model.state,
                                                        sharingWholeScreen: model.sharingWholeScreen,
                                                        confirmPending: model.confirm != nil)
        Group {
            if let c = model.confirm {
                confirmation(c, width: width)
            } else if Self.slot(for: model) == .label {
                let b = message
                VStack(spacing: 0) {
                    if model.state != .idle {
                        status(width: model.holdWidth.map { min(width, $0) } ?? (b == nil ? nil : width),
                               opacity: statusAlpha)
                    }
                    if let b {
                        let shown = String(b.text.prefix(b.visible(at: time)))
                        let lines = b.style == .transcript ? 3 : max(3, Int((visible.height - 70) / 18))
                        CapsuleText(text: shown, provisional: b.style == .transcript && b.transcriptFinal == false,
                                    width: max(1, width - 24), lines: lines)
                            .equatable()
                            .padding(.horizontal, 12)
                            .padding(.top, model.state == .idle ? 10 : 4)
                            .padding(.bottom, 10)
                            .opacity(alpha * b.opacity(at: time))
                            .allowsHitTesting(false)
                            .transition(.opacity)
                    }
                }
                .fixedSize(horizontal: true, vertical: true)
                .background {
                    Color.clear.floatingSurface(RoundedRectangle(cornerRadius: ActivityIndicator.radius),
                                                material: .ultraThinMaterial)
                        .opacity(statusAlpha)
                }
                .animation(Theme.Motion.snappy, value: b != nil)
            }
        }
    }

    func status(width: CGFloat?, opacity: Double) -> some View {
        let text = model.state == .working && model.bubble?.style == .step
            ? "Working · " + String((model.bubble?.text ?? "").prefix(28))
            : (model.labelText.isEmpty ? model.state.word : model.labelText)
        var row = LabelPill(state: model.state, text: text, time: time, minWidth: width,
                            sharingWholeScreen: model.sharingWholeScreen, onStop: { model.onStop?() })
        row.micLevel = model.micLevel
        row.statusOpacity = opacity
        row.maxLabelWidth = max(24, ActivityIndicator.capsuleWidth(visible: visible) - (model.showsWholeScreenBadge ? 200 : 80))
        row.showSurface = false
        return row
    }

    func confirmation(_ c: BuddyModel.Confirm, width: CGFloat) -> some View {
        var pill = ConfirmPill(summary: c.summary, remaining: c.remaining(at: time), total: c.total,
                               hovering: c.hoverStart != nil, armed: c.armed(at: time),
                               onApprove: { model.answerConfirm(true, source: $0, from: .capsule) },
                               onCancel: { model.answerConfirm(false) })
        pill.summaryWidth = max(24, width - 250)
        return pill.onContinuousHover { phase in
            if case .active = phase { model.hoverConfirm(true, on: .capsule) }
            else { model.hoverConfirm(false, on: .capsule) }
        }
    }
}

/// Owns the overlay windows and adapts the step rate to activity.
public final class OverlayController {
    public let model: BuddyModel
    /// The drawing layer: shapes, ink and the answer card (DrawOverlay.swift).
    public let drawing = DrawOverlayController()
    var panels: [OverlayPanel] = []
    var timer: Timer?
    /// Every screen as the last rebuild saw it (for the capsule's place).
    var screenFrames: [PillPlacement.Screen] = []
    /// Display identity survives screen reordering; if unplugged, choose the
    /// nearest remaining display to the original interaction anchor.
    var capsuleDisplayID: CGDirectDisplayID?
    var capsuleGeneration = -1
    var observer: NSObjectProtocol?
    var readPointer: () -> CGPoint = { Displays.pointer }
    var lastPointer: CGPoint = .zero
    var fastUntil: Double = 0
    private static let activeInterval = 1.0 / 60
    private var idleWake: AnyCancellable?
    private var stepping = false

    public init(model: BuddyModel = BuddyModel()) {
        self.model = model
    }

    public func presentConfirmation() {
        guard model.confirm != nil else { return }
        // Only a controller already shown by the app owns windows. A headless
        // session must never create panels or a display timer on a request.
        if observer != nil && (panels.isEmpty || timer == nil) { show() }
        for panel in panels { panel.orderFrontRegardless() }
        drawNow()
    }

    public func show() {
        drawing.show()
        rebuild()
        startStepping()
        if observer == nil {
            observer = NotificationCenter.default.addObserver(
                forName: NSApplication.didChangeScreenParametersNotification, object: nil, queue: .main
            ) { [weak self] _ in
                self?.drawing.rebuild()
                self?.rebuild()
            }
        }
    }

    public func hide() {
        idleWake = nil
        timer?.invalidate()
        timer = nil
        panels.forEach { $0.orderOut(nil) }
        OwnWindows.setTakingClicks([])
        drawing.hide()
    }

    /// Times `drawNow` ran (tests check it runs before slow work).
    public private(set) var draws = 0

    /// Draws every panel now and hands the frame to the window server, so a
    /// state just set is on screen before slow work that follows on the main
    /// thread (the talk key opening the microphone). Without it, the frame
    /// waits until that work returns to the run loop.
    public func drawNow() {
        draws += 1
        placeCapsule()
        for p in panels {
            p.contentView?.layoutSubtreeIfNeeded()
            p.displayIfNeeded()
        }
        CATransaction.flush()
    }

    /// Let the model see Freefall: include the overlay in screen capture.
    public func setVisibleToCapture(_ on: Bool) {
        visibleToCapture = on
        panels.forEach { $0.sharingType = on ? .readOnly : .none }
    }

    /// True when the user lets the model see Freefall: then anything on the
    /// pill can reach the model through a frame.
    public private(set) var visibleToCapture = false

    /// Window numbers to exclude from capture by id (belt and braces).
    public var windowNumbers: [Int] { panels.map(\.windowNumber) }

    func rebuild() {
        for p in panels {
            p.orderOut(nil)
            OwnWindows.set(p.windowNumber, ignoresMouseEvents: false)  // the number may go to another window of ours
        }
        let all = NSScreen.screens
        let primaryHeight = all.first?.frame.height ?? 0
        let ids = all.map { ($0.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value ?? CGMainDisplayID() }
        let screens = zip(all, ids).map { screen, id in
            let bounds = CGDisplayBounds(id)
            var visible = PillPlacement.quartz(appKit: screen.visibleFrame, primaryHeight: primaryHeight)
            let top = max(visible.minY, bounds.minY + screen.safeAreaInsets.top)
            visible = CGRect(x: visible.minX, y: top, width: visible.width, height: max(0, visible.maxY - top))
            return PillPlacement.Screen(bounds: bounds, visible: visible)
        }
        screenFrames = screens
        model.capsuleScreen = nil
        model.capsuleRect = nil
        model.stopRect = nil
        panels = zip(all, ids).enumerated().map { i, pair in
            let (screen, id) = pair
            let p = OverlayPanel(screen: screen, displayID: id)
            p.sharingType = visibleToCapture ? .readOnly : .none
            let b = CGDisplayBounds(id)
            let host = NSHostingView(rootView: OverlayRootView(model: model, origin: b.origin, size: b.size, screens: screens, index: i))
            p.contentView = host
            p.orderFrontRegardless()
            OwnWindows.set(p.windowNumber, ignoresMouseEvents: p.ignoresMouseEvents)
            return p
        }
        placeCapsule()
    }

    func startStepping() {
        lastPointer = readPointer()
        fastUntil = 0
        schedule(every: Self.activeInterval)
    }

    // Keep a repeating timer at each rate. Re-arming a one-shot after
    // drawing would add the cost of the step to every frame interval.
    private func schedule(every interval: Double) {
        timer?.invalidate()
        idleWake = nil
        let t = Timer(timeInterval: interval, repeats: true) { [weak self] timer in
            guard let self else { timer.invalidate(); return }
            self.stepping = true
            self.step()
            self.stepping = false
            guard self.timer === timer else { return }
            let next = self.nextInterval()
            if next != interval { self.schedule(every: next) }
        }
        RunLoop.main.add(t, forMode: .common)
        timer = t

        // An active timer is already running at full speed. Only listen
        // while idle, so each animated pose avoids a redundant wake-up.
        guard interval != Self.activeInterval else { return }
        idleWake = model.objectWillChange.merge(with: model.animationStarted, drawing.store.$board.dropFirst().map { _ in () })
            .sink { [weak self] _ in
                guard let self, !self.stepping, self.timer != nil else { return }
                self.schedule(every: Self.activeInterval)
            }
    }

    /// A static capsule is visible even with the buddy hidden: retain the
    /// normal resting cadence for its click targets, and wake for motion.
    func nextInterval() -> Double {
        if model.wantsFastSteps { return Self.activeInterval }
        let capsuleVisible = model.indicatorKind == .capsule
            && (model.capsuleRect.map { !$0.isNull && !$0.isEmpty } ?? false)
        let visible = model.visible || capsuleVisible
        let fast = (visible && BuddyModel.now < fastUntil) || !drawing.store.items.isEmpty
        return Self.stepInterval(visible: visible, fast: fast)
    }

    /// 60 Hz while something animates, hidden buddy or not; otherwise the
    /// idle breath at 12 Hz, or 4 Hz when the buddy is hidden.
    static func stepInterval(visible: Bool, fast: Bool) -> Double {
        if fast { return activeInterval }
        return visible ? 1.0 / 12 : 0.25
    }

    func step() {
        let pointer = readPointer()
        let now = BuddyModel.now
        // The pointer moving wakes the 60 Hz spring for the follow animation.
        if hypot(pointer.x - lastPointer.x, pointer.y - lastPointer.y) > 0.5 { fastUntil = now + 0.4 }
        lastPointer = pointer
        let tip = model.pose.tip
        model.advance(pointer: pointer, now: now)
        let pose = model.pose
        // Returning from Guide or Working can move the tip while the pointer is still.
        if hypot(pose.tip.x - tip.x, pose.tip.y - tip.y) > 0.5 { fastUntil = now + 0.4 }
        drawing.step(pointer: pointer, now: pose.time)
        placeCapsule()
        updateCapsuleAlpha(pointer: pointer)
        // Noninteractive content is always click-through; the single
        // confirmation's hover area pauses its countdown, as before.
        let clickable = Self.clickRects(confirmPending: model.confirm != nil,
                                        yields: OwnWindows.pillYields, capsule: model.capsuleRect,
                                        stop: model.state != .idle ? model.stopRect : nil)
        OwnWindows.setTakingClicks(clickable, kind: model.confirm != nil ? "confirmation pill" : "stop button")
        let over = clickable.contains { $0.contains(pointer) }
        model.pointerPolled(overPill: over,
                            overControls: Self.confirmControlMask(at: pointer, confirmPending: model.confirm != nil,
                                                                  capsule: model.capsuleRect))
        for (i, p) in panels.enumerated() {
            let takes = over && i == model.capsuleScreen
            if p.ignoresMouseEvents == takes { p.ignoresMouseEvents = !takes }
        }
        IndicatorWatch.publish(acting: ActivityIndicator.acting(model.state) || model.confirm != nil, shown: indicatorSeen())
    }

    /// `r` with the 2 pt margin a click area gets, or nil when there is no
    /// frame yet: a null or empty rect never becomes a 4 x 4 point target.
    static func paddedClickRect(_ r: CGRect?) -> CGRect? {
        guard let r, !r.isNull, !r.isEmpty else { return nil }
        return r.insetBy(dx: -2, dy: -2)
    }

    static func clickRects(confirmPending: Bool, yields: Bool, capsule: CGRect?, stop: CGRect?) -> [CGRect] {
        if yields && !confirmPending { return [] }
        return [paddedClickRect(confirmPending ? capsule : stop)].compactMap { $0 }
    }

    static func confirmControlMask(at pointer: CGPoint, confirmPending: Bool, capsule: CGRect?) -> UInt8 {
        guard confirmPending, paddedClickRect(capsule)?.contains(pointer) == true else { return 0 }
        return BuddyModel.ConfirmControl.capsule.rawValue
    }

    /// Keep a single display for the whole interaction, irrespective of
    /// pointer movement. On a display disconnect only, choose a remaining one.
    static func capsuleOwner(anchor: CGPoint, locked: CGDirectDisplayID?, screens: [PillPlacement.Screen],
                             ids: [CGDirectDisplayID]) -> Int? {
        if let locked, let i = ids.firstIndex(of: locked), screens.indices.contains(i) { return i }
        return PillPlacement.owner(tip: anchor, screens: screens)
    }

    func placeCapsule() {
        guard model.indicatorKind == .capsule else {
            if model.capsuleScreen != nil { model.capsuleScreen = nil }
            model.capsuleRect = nil
            model.stopRect = nil
            capsuleDisplayID = nil
            model.communicationAnchor = nil
            return
        }
        let ids = panels.map(\.displayID)
        guard !screenFrames.isEmpty else { return } // headless tests never create panels
        if capsuleGeneration != model.communicationGeneration {
            capsuleGeneration = model.communicationGeneration
            capsuleDisplayID = nil
        }
        guard let i = Self.capsuleOwner(anchor: model.communicationAnchor ?? readPointer(),
                                        locked: capsuleDisplayID, screens: screenFrames, ids: ids),
              ids.indices.contains(i) else { return }
        capsuleDisplayID = ids[i]
        if model.capsuleScreen != i {
            model.capsuleRect = nil
            model.stopRect = nil
            model.capsuleScreen = i
        }
    }

    func updateCapsuleAlpha(pointer: CGPoint) {
        let target: Double
        if let rect = model.capsuleRect, model.confirm == nil,
           !Theme.Accessibility.reduceTransparency, !Theme.Accessibility.increaseContrast {
            target = ActivityIndicator.proximityAlpha(rect: rect, pointer: pointer,
                                                     companion: model.visible ? model.pose.tip : nil)
        } else { target = 1 }
        // Reuse the overlay's existing frame steps; a low-pass filter, not
        // a new animation or timer for every pointer or transcript update.
        let old = model.capsuleAlpha
        let next = Theme.Motion.reduce || Theme.Accessibility.reduceTransparency || abs(old - target) < 0.01 ? target : old + (target - old) * 0.22
        if next != old { model.capsuleAlpha = next }
        // Keep the existing fast timer running until the fade settles, even
        // if the physical pointer has already come to rest.
        if next != target && model.capsuleRect != nil {
            fastUntil = max(fastUntil, BuddyModel.now + 0.4)
        }
    }

    /// The pill or capsule is on screen the way the user sees it: its panel
    /// ordered in, opaque enough, not covered, and the view drawn.
    func indicatorSeen() -> Bool {
        guard let r = model.capsuleRect, !r.isNull, !r.isEmpty, model.indicatorKind == .capsule else { return false }
        let mid = CGPoint(x: r.midX, y: r.midY)
        guard let i = model.capsuleScreen, panels.indices.contains(i), screenFrames.indices.contains(i),
              screenFrames[i].bounds.contains(mid) else { return false }
        let p = panels[i]
        let alpha = ActivityIndicator.statusAlpha(proximity: model.capsuleAlpha, state: model.state,
                                                 sharingWholeScreen: model.sharingWholeScreen,
                                                 confirmPending: model.confirm != nil)
        return ActivityIndicator.seen(.init(orderedIn: p.isVisible, alpha: Double(p.alphaValue) * alpha,
                                            occlusionVisible: p.occlusionState.contains(.visible), drawn: true))
    }
}
