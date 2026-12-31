import AppKit
import SwiftUI

/// The Drop: a circle (r 9, centre 16,16 in a 28 pt box) with a tangent point
/// at (3, 3), which is the hotspot.
public struct DropShape: Shape {
    public init() {}
    public func path(in rect: CGRect) -> Path {
        let k = rect.width / 28
        func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: rect.minX + x * k, y: rect.minY + y * k) }
        var path = Path()
        path.move(to: p(3, 3))
        path.addLine(to: p(18.43, 7.34))
        let c = p(16, 16)
        let a0 = atan2(7.34 - 16, 18.43 - 16)
        let a1 = atan2(18.43 - 16, 7.34 - 16)
        path.addArc(center: c, radius: 9 * k, startAngle: .radians(a0), endAngle: .radians(a1), clockwise: false)
        path.closeSubpath()
        return path
    }
}

/// Inner glyph: pause bars, check or "!".
struct BuddyGlyph: View {
    let state: BuddyState
    var body: some View {
        Group {
            switch state {
            case .paused, .waiting:
                HStack(spacing: 2.2) {
                    RoundedRectangle(cornerRadius: 0.8).frame(width: 2.2, height: 7)
                    RoundedRectangle(cornerRadius: 0.8).frame(width: 2.2, height: 7)
                }
            case .error:
                Text("!").font(.system(size: 10, weight: .heavy))
            case .done:
                Image(systemName: "checkmark").font(.system(size: 7.5, weight: .heavy))
            default:
                EmptyView()
            }
        }
        .foregroundStyle(.white)
        .position(x: 16, y: 16)
        .transition(.scale.combined(with: .opacity))
    }
}

/// The companion body with its state effects. 28 x 28, tip at (3, 3).
public struct BuddyView: View {
    public let state: BuddyState
    public var micLevel: Double = 0
    public var time: Double = 0
    public var breath: Double = 0
    public var burst: Double? = nil  // seconds since a done burst started

    public init(state: BuddyState, micLevel: Double = 0, time: Double = 0, breath: Double = 0, burst: Double? = nil) {
        self.state = state
        self.micLevel = micLevel
        self.time = time
        self.breath = breath
        self.burst = burst
    }

    var glow: (Color, CGFloat, CGFloat) {
        switch state {
        case .waiting, .paused: return (Theme.Palette.hold.opacity(0.45), 7, 4)
        case .error: return (Theme.Palette.cutaway.opacity(0.4), 6, 4)
        case .working: return (Theme.Palette.canopy.opacity(0.55), 10, 6)
        default: return (Theme.Palette.canopy.opacity(0.40), 6, 4)
        }
    }

    public var body: some View {
        let reduce = Theme.Motion.reduce
        ZStack {
            if state == .listening {
                let lv = micLevel
                Circle().stroke(Theme.Palette.canopy, lineWidth: 1.6)
                    .frame(width: 22, height: 22)
                    .scaleEffect(reduce ? 1.3 : 1 + lv * 0.9)
                    .opacity(reduce ? 0.2 + lv * 0.5 : 0.55)
                    .position(x: 16, y: 16)
                if !reduce {
                    Circle().stroke(Theme.Palette.canopy, lineWidth: 1.2)
                        .frame(width: 22, height: 22)
                        .scaleEffect(1.3 + lv * 1.3)
                        .opacity(0.22)
                        .position(x: 16, y: 16)
                }
            }
            if let b = burst, b < 0.6 {
                Circle().stroke(Theme.Palette.landed, lineWidth: 2)
                    .frame(width: 22, height: 22)
                    .scaleEffect(0.6 + 1.6 * (b / 0.6))
                    .opacity(0.5 * (1 - b / 0.6))
                    .position(x: 16, y: 16)
            }
            // Two stacked fills so state colour crossfades instead of interpolating gradients.
            DropShape().fill(Theme.Gradient.body(for: .idle)).opacity(state.usesCanopy ? 1 : 0)
            DropShape().fill(Theme.Gradient.body(for: state)).opacity(state.usesCanopy ? 0 : 1)
            if state == .thinking {
                ShimmerBand(time: time).frame(width: 28, height: 28).clipped().mask(DropShape())
            }
            Ellipse().fill(.white.opacity(0.35)).frame(width: 9, height: 6)
                .rotationEffect(.degrees(-45)).position(x: 12.5, y: 12.5)
            if Theme.Accessibility.increaseContrast {
                DropShape().stroke(Theme.Palette.ink.opacity(0.6), lineWidth: 2.6)
            }
            DropShape().stroke(.white.opacity(0.95), lineWidth: 1.6)
            BuddyGlyph(state: state)
        }
        .frame(width: 28, height: 28)
        .compositingGroup()
        .shadow(color: glow.0, radius: glow.1, y: glow.2)
        .scaleEffect(1 + 0.035 * breath, anchor: UnitPoint(x: 16 / 28, y: 16 / 28))
        .offset(y: -1.5 * breath)
        .animation(.easeInOut(duration: Theme.Duration.fast), value: state)
        .accessibilityHidden(true)
    }
}

extension BuddyState {
    var usesCanopy: Bool { !(self == .waiting || self == .paused || self == .error) }
}

/// A light band sweeping across at 115 degrees every 1.1 s.
struct ShimmerBand: View {
    let time: Double
    var body: some View {
        let phase: Double = time.truncatingRemainder(dividingBy: 1.1) / 1.1
        let colors: [Color] = [Color.clear, Color.white.opacity(0.8), Theme.Palette.sky.opacity(0.5), Color.clear]
        let x: CGFloat = -24 + 48 * CGFloat(phase)
        return LinearGradient(colors: colors, startPoint: .leading, endPoint: .trailing)
            .frame(width: 14, height: 48)
            .rotationEffect(.degrees(25))
            .offset(x: x)
            .frame(width: 28, height: 28)
    }
}

/// Capsule under the buddy: state dot, word, optional whole-screen badge, stop button.
public struct LabelPill: View {
    public let state: BuddyState
    public let text: String
    public var time: Double = 0
    public var sharingWholeScreen: Bool = false
    public var onStop: () -> Void
    /// At least this wide, Stop kept at the trailing edge (BuddyModel.holdWidth).
    public var minWidth: CGFloat?
    var micLevel: Double = 0
    var statusOpacity: Double = 1
    var maxLabelWidth: CGFloat? = nil
    var showSurface = true

    public init(state: BuddyState, text: String, time: Double = 0, minWidth: CGFloat? = nil,
                sharingWholeScreen: Bool = false, onStop: @escaping () -> Void) {
        self.state = state
        self.text = text
        self.time = time
        self.minWidth = minWidth
        self.sharingWholeScreen = sharingWholeScreen
        self.onStop = onStop
    }

    public var showsWholeScreenBadge: Bool {
        ActivityIndicator.showsWholeScreenBadge(sharingWholeScreen: sharingWholeScreen, state: state)
    }

    public var body: some View {
        if showSurface {
            row.floatingSurface(Capsule(), material: .ultraThinMaterial)
        } else { row }
    }

    var row: some View {
        HStack(spacing: 7) {
            if state == .listening {
                // Real smoothed microphone level, not a decorative timer.
                Circle().fill(state.dot)
                    .frame(width: 8, height: 8)
                    .scaleEffect(Theme.Motion.reduce ? 1 : 0.8 + 0.6 * micLevel)
                    .opacity(statusOpacity * (0.65 + 0.35 * micLevel))
            } else {
                Circle().fill(state.dot).frame(width: 6, height: 6).opacity(statusOpacity)
            }
            labelText.lineLimit(1).frame(maxWidth: maxLabelWidth, alignment: .leading).opacity(statusOpacity)
                .accessibilityLabel(showsWholeScreenBadge
                                    ? "Freefall, \(text). \(ActivityIndicator.wholeScreenAccessibilityLabel)"
                                    : "Freefall, \(text)")
            if showsWholeScreenBadge {
                HStack(spacing: 3) {
                    Image(systemName: "rectangle.dashed.badge.record")
                        .font(.system(size: 9, weight: .semibold))
                    Text(ActivityIndicator.wholeScreenBadge)
                        .font(Theme.Typography.callout.weight(.semibold))
                }
                .foregroundStyle(Theme.Palette.canopy)
                .padding(.horizontal, 6)
                .padding(.vertical, 2)
                .background(Capsule().fill(Theme.Palette.canopy.opacity(0.14)))
                .help(ActivityIndicator.wholeScreenAccessibilityLabel)
                .accessibilityLabel(ActivityIndicator.wholeScreenAccessibilityLabel)
                .opacity(statusOpacity)
            }
            if minWidth != nil { Spacer(minLength: 0) }
            // The word, not only an icon: the way out is obvious (Esc twice
            // does the same through onStop).
            Button(action: onStop) {
                HStack(spacing: 4) {
                    RoundedRectangle(cornerRadius: 1.5).fill(Theme.Palette.ink).frame(width: 7, height: 7)
                    Text("Stop").font(Theme.Typography.label).foregroundStyle(Theme.Palette.ink)
                }
                .padding(.horizontal, 8)
                .frame(minWidth: Self.stopHit, minHeight: Self.stopHit)
                .background(Capsule().fill(statusOpacity < 0.8 ? Theme.Palette.surface : Theme.Palette.ink.opacity(0.10)))
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Stop Freefall")
            .background(GeometryReader { g in
                Color.clear.preference(key: StopFrameKey.self, value: g.frame(in: .named("overlay")))
            })
        }
        // Expanded text and a paused status keep Stop at the same trailing edge.
        .padding(.leading, 10)
        .padding(.trailing, 2)
        .frame(width: minWidth)
        .frame(height: Self.stopHit + 4)
        .fixedSize()
        .accessibilityElement(children: .contain)
    }

    /// The Stop button's hit area, points.
    public static let stopHit: CGFloat = 24

    @ViewBuilder var labelText: some View {
        let t = Text(text).font(Theme.Typography.label).foregroundStyle(Theme.Palette.ink)
        if state == .thinking && !Theme.Motion.reduce {
            let phase = time.truncatingRemainder(dividingBy: 1.1) / 1.1
            t.overlay(
                LinearGradient(stops: [.init(color: .clear, location: max(0, phase - 0.25)),
                                       .init(color: Theme.Palette.sky, location: phase),
                                       .init(color: .clear, location: min(1, phase + 0.25))],
                               startPoint: .leading, endPoint: .trailing)
                    .mask(t)
            )
        } else {
            t.contentTransition(.interpolate)
        }
    }
}

/// Countdown ring + summary + Cancel / Allow. Replaces the label pill.
public struct ConfirmPill: View {
    public let summary: String
    public let remaining: Double
    public let total: Double
    public var hovering = false
    /// Whether a click on Allow counts yet (`BuddyModel.Confirm.armed`); Allow
    /// is dimmed until then. It still takes the click, so an ignored one is
    /// logged.
    public var armed = true
    var summaryWidth: CGFloat? = nil
    public var onApprove: (BuddyModel.ConfirmSource) -> Void
    public var onCancel: () -> Void

    public init(summary: String, remaining: Double, total: Double, hovering: Bool = false, armed: Bool = true,
                onApprove: @escaping (BuddyModel.ConfirmSource) -> Void, onCancel: @escaping () -> Void)
    {
        self.summary = summary
        self.remaining = remaining
        self.total = total
        self.hovering = hovering
        self.armed = armed
        self.onApprove = onApprove
        self.onCancel = onCancel
    }

    public var body: some View {
        let secs = Int(remaining.rounded(.up))
        HStack(spacing: 8) {
            ZStack {
                Circle().stroke(hovering ? Theme.Palette.hold.opacity(0.2) : Theme.Palette.ink.opacity(0.12), lineWidth: 2.2)
                Circle().trim(from: 0, to: total > 0 ? remaining / total : 0)
                    .stroke(Theme.Palette.hold, style: StrokeStyle(lineWidth: 2.2, lineCap: .round))
                    .rotationEffect(.degrees(-90))
                Text("\(secs)").font(Theme.Typography.monoStrong).foregroundStyle(Theme.Palette.ink)
            }
            .frame(width: 22, height: 22)
            Text(summary).font(Theme.Typography.label).foregroundStyle(Theme.Palette.ink)
                .lineLimit(summaryWidth == nil ? 1 : nil)
                .frame(maxWidth: summaryWidth, alignment: .leading)
                .fixedSize(horizontal: summaryWidth == nil, vertical: true)
            Text("Cancels in \(secs) s").font(Theme.Typography.callout.monospacedDigit()).foregroundStyle(Theme.Palette.ink2)
            Rectangle().fill(Theme.Palette.hairlineStrong).frame(width: 0.5, height: 18)
            Button("Cancel", action: onCancel)
                .buttonStyle(PillTextButton(color: Theme.Palette.ink, filled: true))
                .keyboardShortcut(.cancelAction)
            // No Return shortcut: a Return still on its way from the agent's
            // own typed line must never approve. Esc still cancels.
            Button("Allow") { onApprove(Self.buttonSource()) }
                .buttonStyle(PillTextButton(color: Theme.Palette.canopy, filled: false))
                .opacity(armed ? 1 : 0.4)
        }
        .padding(.leading, 6)
        .padding(.trailing, 6)
        .padding(.vertical, 6)
        .frame(minHeight: 34)
        .floatingSurface(Capsule(), material: .ultraThinMaterial)
        .fixedSize()
        .accessibilityElement(children: .contain)
        .accessibilityLabel("Freefall wants to \(summary.lowercased()). Cancels in \(secs) seconds")
        .accessibilityAction(named: "Cancel", onCancel)
        .accessibilityAction(named: "Allow") { onApprove(.accessibility) }
    }

    /// A click, or a key on the focused button (full keyboard access).
    static func buttonSource() -> BuddyModel.ConfirmSource {
        switch (NSApp as NSApplication?)?.currentEvent?.type {
        case .keyDown?, .keyUp?: return .key
        default: return .click
        }
    }
}

struct PillTextButton: ButtonStyle {
    let color: Color
    let filled: Bool
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(Theme.Typography.label)
            .foregroundStyle(color)
            .padding(.horizontal, 9)
            .frame(height: 22)
            .background(Capsule().fill(filled ? Theme.Palette.ink.opacity(configuration.isPressed ? 0.14 : 0.07) : .clear))
            .contentShape(Capsule())
    }
}

/// A bounded text snapshot. Use native text layout to keep the last complete
/// visual lines, not the last N characters (Dutch words can be very long).
/// Equatable avoids relayout of unchanged transcript text on pose-only ticks.
struct CapsuleText: View, Equatable {
    let text: String
    let provisional: Bool
    let width: CGFloat
    let lines: Int

    static func tail(_ text: String, width: CGFloat, lines: Int) -> String {
        snapshot(text, width: width, lines: lines).text
    }

    static func snapshot(_ text: String, width: CGFloat, lines: Int) -> (text: String, lines: Int) {
        guard !text.isEmpty, lines > 0 else { return ("", 1) }
        let storage = NSTextStorage(string: text, attributes: [
            .font: NSFont.systemFont(ofSize: 13.5, weight: .medium)
        ])
        let layout = NSLayoutManager()
        let container = NSTextContainer(containerSize: CGSize(width: max(1, width - 4), height: CGFloat.greatestFiniteMagnitude))
        container.lineFragmentPadding = 0
        layout.addTextContainer(container)
        storage.addLayoutManager(layout)
        layout.ensureLayout(for: container)
        var starts: [Int] = []
        layout.enumerateLineFragments(forGlyphRange: layout.glyphRange(for: container)) { _, _, _, range, _ in
            starts.append(layout.characterRange(forGlyphRange: range, actualGlyphRange: nil).location)
        }
        guard starts.count > lines else { return (text, max(1, starts.count)) }
        return ((text as NSString).substring(from: starts[starts.count - lines]), lines)
    }

    var body: some View {
        let visible = Self.snapshot(text, width: width, lines: lines)
        return Text(visible.text)
            .font(Theme.Typography.bubble)
            .foregroundStyle(provisional ? Theme.Palette.ink2 : Theme.Palette.ink)
            .lineLimit(lines)
            .frame(width: width, alignment: .leading)
            .fixedSize(horizontal: false, vertical: true)
            .frame(height: CGFloat(visible.lines) * 18, alignment: .topLeading)
            .clipped()
            // Animate only when an actual wrapped line changes, never on every word.
            .animation(Theme.Motion.snappy, value: visible.lines)
            .accessibilityLabel(text)
    }
}
