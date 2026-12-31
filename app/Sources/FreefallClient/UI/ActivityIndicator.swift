import CoreGraphics
import Foundation

/// One fixed communication capsule, independent of companion visibility.
public enum ActivityIndicator {
    /// What is on screen for the indicator.
    public enum Kind: Equatable, Sendable {
        case none
        case capsule
    }

    /// A task is in progress: from the request until done, stopped or failed.
    public static func acting(_ s: BuddyState) -> Bool {
        switch s {
        case .thinking, .working, .waiting, .paused: return true
        case .idle, .listening, .error, .done: return false
        }
    }

    /// Concise badge text shown on the live overlay pill whenever whole-screen
    /// capture is active.
    public static let wholeScreenBadge = "Whole screen"
    /// Tooltip and VoiceOver accessibility label for the whole-screen badge.
    public static let wholeScreenAccessibilityLabel = "Freefall is sharing your whole screen"

    /// Whether the live overlay pill should display the whole-screen sharing
    /// badge: true while whole-screen capture is active and a session or task
    /// is running (acting or listening).
    public static func showsWholeScreenBadge(sharingWholeScreen: Bool, state: BuddyState) -> Bool {
        guard sharingWholeScreen else { return false }
        return acting(state) || state == .listening
    }

    /// A voice turn, task, confirmation or response needs one capsule.
    public static func kind(state: BuddyState, companionOn: Bool, confirmPending: Bool = false,
                            sharingWholeScreen: Bool = false, communicating: Bool = false) -> Kind {
        confirmPending || state != .idle || communicating ? .capsule : .none
    }

    /// Below this opacity a fading pill no longer counts as seen.
    public static let minAlpha: Double = 0.5

    /// What the user can see of one indicator window right now.
    public struct Seen: Equatable, Sendable {
        public var orderedIn: Bool
        public var alpha: Double
        /// `NSWindow.occlusionState.contains(.visible)`.
        public var occlusionVisible: Bool
        /// The indicator view is drawn in it (a pill or the capsule).
        public var drawn: Bool

        public init(orderedIn: Bool, alpha: Double, occlusionVisible: Bool, drawn: Bool) {
            self.orderedIn = orderedIn
            self.alpha = alpha
            self.occlusionVisible = occlusionVisible
            self.drawn = drawn
        }
    }

    /// On screen the way a user sees it, not only "the window exists".
    public static func seen(_ s: Seen) -> Bool {
        s.orderedIn && s.alpha >= minAlpha && s.occlusionVisible && s.drawn
    }

    static let gap: CGFloat = 8
    static let radius: CGFloat = 18
    static let transcriptWidth: CGFloat = 550

    /// Top-centred in visible Quartz points. The top never moves as text grows.
    static func capsuleAnchor(visible: CGRect) -> CGPoint {
        CGPoint(x: visible.midX, y: visible.minY + gap)
    }

    static func capsuleWidth(visible: CGRect) -> CGFloat {
        max(1, min(transcriptWidth, visible.width - 2 * gap))
    }

    /// Signed distance to the rounded contour, including the rounded corners.
    static func distance(to rect: CGRect, from point: CGPoint) -> CGFloat {
        let r = min(radius, rect.width / 2, rect.height / 2)
        let x = abs(point.x - rect.midX) - (rect.width / 2 - r)
        let y = abs(point.y - rect.midY) - (rect.height / 2 - r)
        return hypot(max(x, 0), max(y, 0)) + min(max(x, y), 0) - r
    }

    /// The nearest of both pointers controls the fade. Keep a smooth 30-point
    /// shoulder at the edge, so crossing it does not jump from 50% to 20%.
    static func proximityAlpha(rect: CGRect, pointer: CGPoint, companion: CGPoint?) -> Double {
        let d = min(distance(to: rect, from: pointer),
                    companion.map { distance(to: rect, from: $0) } ?? .infinity)
        if d <= 0 { return 0.2 }
        if d < 30 { return 0.2 + 0.3 * Double(d / 30) }
        return min(1, 0.5 + 0.5 * Double((d - 30) / 50))
    }

    /// Status and screen-sharing disclosure never fade beneath the actual
    /// visibility threshold; confirmation controls retain full opacity.
    static func statusAlpha(proximity: Double, state: BuddyState, sharingWholeScreen: Bool,
                            confirmPending: Bool) -> Double {
        if confirmPending { return 1 }
        if acting(state) || showsWholeScreenBadge(sharingWholeScreen: sharingWholeScreen, state: state) {
            return max(minAlpha, proximity)
        }
        return proximity
    }
}

/// Counts what the brain got while nothing on screen showed that Freefall
/// was acting: frames sent and commands run during a task with no indicator
/// seen. The overlay publishes from the main thread at 60 Hz; the session
/// checks from wherever it sends. Read by the diagnostic report and the
/// review-1 end-to-end case, which wants zero misses.
public enum IndicatorWatch {
    /// A new task gets this long (seconds) for its pill to appear.
    public static let grace: Double = 0.3

    private static let lock = NSLock()
    private static var acting = false
    private static var shown = false
    private static var actingSince: Double?
    private static var frameMisses = 0
    private static var commandMisses = 0
    private static var checkedFrames = 0
    private static var checkedCommands = 0

    public static var now: Double { ProcessInfo.processInfo.systemUptime }

    /// The overlay's view of this moment.
    public static func publish(acting a: Bool, shown s: Bool, at t: Double = now) {
        lock.lock()
        defer { lock.unlock() }
        if a && !acting { actingSince = t }
        if !a { actingSince = nil }
        acting = a
        shown = s
    }

    public enum Event: Sendable { case frame, command }

    /// A frame went to the brain, or a command is about to run. True when
    /// that was a miss: a task under way and nothing on screen showing it.
    @discardableResult
    public static func check(_ e: Event, at t: Double = now) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard acting else { return false }
        switch e {
        case .frame: checkedFrames += 1
        case .command: checkedCommands += 1
        }
        guard !shown, let since = actingSince, t - since > grace else { return false }
        switch e {
        case .frame: frameMisses += 1
        case .command: commandMisses += 1
        }
        return true
    }

    public struct Counts: Equatable, Sendable, Codable {
        public var frames: Int
        public var frameMisses: Int
        public var commands: Int
        public var commandMisses: Int
        public var misses: Int { frameMisses + commandMisses }
    }

    public static var counts: Counts {
        lock.lock()
        defer { lock.unlock() }
        return Counts(frames: checkedFrames, frameMisses: frameMisses, commands: checkedCommands, commandMisses: commandMisses)
    }

    /// Tests and a new self-test run start from zero.
    public static func reset() {
        lock.lock()
        defer { lock.unlock() }
        acting = false
        shown = false
        actingSince = nil
        frameMisses = 0
        commandMisses = 0
        checkedFrames = 0
        checkedCommands = 0
    }
}
