import AppKit
import CoreGraphics
import Testing

@testable import FreefallClient

/// The fixed capsule is independent of the buddy and is still a real safety indicator.
@Suite(.serialized) struct ActivityIndicatorTests {
    static let visible = CGRect(x: 0, y: 25, width: 1440, height: 805)
    static let capsule = CGRect(x: 445, y: 33, width: 550, height: 90)
    static let stop = CGRect(x: 930, y: 36, width: 56, height: 24)

    @Test func everyNonIdleStateShowsOneCapsuleWithOrWithoutCompanion() {
        for on in [true, false] {
            for s in BuddyState.allCases {
                #expect(ActivityIndicator.kind(state: s, companionOn: on) == (s == .idle ? .none : .capsule))
            }
            #expect(ActivityIndicator.kind(state: .idle, companionOn: on, confirmPending: true) == .capsule)
            #expect(ActivityIndicator.kind(state: .idle, companionOn: on, communicating: true) == .capsule)
        }
    }

    @Test func seenMeansOrderedInOpaqueUncoveredAndDrawn() {
        let on = ActivityIndicator.Seen(orderedIn: true, alpha: 1, occlusionVisible: true, drawn: true)
        #expect(ActivityIndicator.seen(on))
        var s = on; s.orderedIn = false; #expect(!ActivityIndicator.seen(s))
        s = on; s.alpha = 0.2; #expect(!ActivityIndicator.seen(s))
        s = on; s.occlusionVisible = false; #expect(!ActivityIndicator.seen(s))
        s = on; s.drawn = false; #expect(!ActivityIndicator.seen(s))
        for state in [BuddyState.thinking, .working, .waiting, .paused] {
            s = on
            s.alpha = ActivityIndicator.statusAlpha(proximity: 0.2, state: state, sharingWholeScreen: false, confirmPending: false)
            #expect(s.alpha >= ActivityIndicator.minAlpha && ActivityIndicator.seen(s))
        }
        #expect(ActivityIndicator.statusAlpha(proximity: 0.2, state: .listening, sharingWholeScreen: true, confirmPending: false) >= ActivityIndicator.minAlpha)
        #expect(ActivityIndicator.statusAlpha(proximity: 0.2, state: .waiting, sharingWholeScreen: false, confirmPending: true) == 1)
    }

    @Test func capsuleIsTopCenteredBelowMenuOrNotchAndAdaptsToNarrowScreen() {
        for visible in [Self.visible, CGRect(x: -800, y: 50, width: 420, height: 700),
                        CGRect(x: 1440, y: -125, width: 1920, height: 950)] {
            let a = ActivityIndicator.capsuleAnchor(visible: visible)
            let w = ActivityIndicator.capsuleWidth(visible: visible)
            #expect(a.x == visible.midX && a.y == visible.minY + 8)
            #expect(w <= visible.width - 16 && w <= 550)
            #expect(visible.contains(CGRect(x: a.x - w / 2, y: a.y, width: w, height: 90)))
        }
    }

    @Test func startDisplayStaysLockedWhenEitherPointerMovesAndSurvivesReorder() {
        let a = PillPlacement.Screen(bounds: CGRect(x: 0, y: 0, width: 1440, height: 900), visible: Self.visible)
        let b = PillPlacement.Screen(bounds: CGRect(x: -1920, y: 0, width: 1920, height: 1080),
                                     visible: CGRect(x: -1920, y: 25, width: 1920, height: 1055))
        let p = CGPoint(x: -100, y: 200)
        #expect(OverlayController.capsuleOwner(anchor: p, locked: nil, screens: [a, b], ids: [10, 20]) == 1)
        #expect(OverlayController.capsuleOwner(anchor: CGPoint(x: 500, y: 400), locked: 20, screens: [a, b], ids: [10, 20]) == 1)
        #expect(OverlayController.capsuleOwner(anchor: p, locked: 20, screens: [b, a], ids: [20, 10]) == 0)
        #expect(OverlayController.capsuleOwner(anchor: p, locked: 20, screens: [a], ids: [10]) == 0)
    }

    @Test func proximityUsesRoundedContourAndNearestPointer() {
        let r = Self.capsule
        let far = CGPoint(x: r.midX, y: r.minY - 100)
        let near = CGPoint(x: r.midX, y: r.minY - 30)
        let inside = CGPoint(x: r.midX, y: r.midY)
        #expect(ActivityIndicator.proximityAlpha(rect: r, pointer: far, companion: nil) == 1)
        #expect(ActivityIndicator.proximityAlpha(rect: r, pointer: near, companion: nil) == 0.5)
        #expect(ActivityIndicator.proximityAlpha(rect: r, pointer: far, companion: inside) == 0.2)
        #expect(ActivityIndicator.proximityAlpha(rect: r, pointer: inside, companion: far) == 0.2)
        #expect(ActivityIndicator.distance(to: r, from: r.origin) > 0)  // outside rounded corner
    }

    @Test func visibleCapsuleRestsAndWakesWithoutTheBuddy() {
        let c = OverlayController()
        c.model.visible = false
        for state in [BuddyState.listening, .paused] {
            c.model.state = state
            c.model.capsuleRect = Self.capsule
            c.fastUntil = 0
            #expect(!c.model.wantsFastSteps)
            #expect(c.nextInterval() == 1.0 / 12)
            c.fastUntil = BuddyModel.now + 1
            #expect(c.nextInterval() == 1.0 / 60)
            c.fastUntil = 0
            #expect(c.nextInterval() == 1.0 / 12)
            c.model.capsuleRect = nil
            #expect(c.nextInterval() == 0.25)
        }
    }

    @Test func onlyStopTakesClicksAndConfirmNeverYields() {
        let r = Self.capsule, stop = Self.stop
        #expect(OverlayController.clickRects(confirmPending: false, yields: false, capsule: r, stop: stop)
                == [stop.insetBy(dx: -2, dy: -2)])
        #expect(OverlayController.clickRects(confirmPending: false, yields: true, capsule: r, stop: stop).isEmpty)
        #expect(OverlayController.clickRects(confirmPending: true, yields: true, capsule: r, stop: stop)
                == [r.insetBy(dx: -2, dy: -2)])
        for bad in [CGRect.null, .zero, CGRect(x: 10, y: 10, width: 0, height: 34)] {
            #expect(OverlayController.clickRects(confirmPending: true, yields: false, capsule: bad, stop: bad).isEmpty)
            #expect(OverlayController.clickRects(confirmPending: false, yields: false, capsule: r, stop: bad).isEmpty)
        }
    }

    @MainActor @Test func confirmationRestAndClickRoutingWorkWithBothCompanionSettings() {
        for visible in [true, false] {
            let overlay = OverlayController()
            let m = overlay.model
            var t = BuddyModel.now
            var at = CGPoint(x: Self.capsule.midX, y: Self.capsule.midY)
            var answers: [Bool] = []
            m.clock = { t }
            m.injectedReason = { nil }
            m.onConfirm = { _, ok in answers.append(ok) }
            m.visible = visible
            m.requestConfirm(id: "c1", summary: "Press Send", countdown: 60)
            m.capsuleRect = Self.capsule
            overlay.readPointer = { at }
            defer { OwnWindows.setTakingClicks([]); IndicatorWatch.reset() }

            t += 1
            m.hoverConfirm(true, on: .capsule)
            overlay.step()
            #expect(OwnWindows.snapshot().takingClicks == [Self.capsule.insetBy(dx: -2, dy: -2)])
            t += 0.5
            m.answerConfirm(true, source: .click, from: .capsule)
            #expect(m.confirm != nil && answers.isEmpty)
            // Skip the hover exit: the existing poll must clear the rest.
            at = CGPoint(x: -500, y: 500)
            overlay.step()
            #expect(m.confirm?.restStart == nil)
            m.answerConfirm(true, source: .click, from: .capsule)
            #expect(m.confirm != nil && answers.isEmpty)
            at = CGPoint(x: Self.capsule.midX, y: Self.capsule.midY)
            m.hoverConfirm(true, on: .capsule)
            t += 0.9
            overlay.step()
            m.answerConfirm(true, source: .click, from: .capsule)
            #expect(m.confirm == nil && answers == [true])
        }
    }

    @Test func watchCountsWhatTheBrainGotWithNothingOnScreen() {
        IndicatorWatch.reset()
        defer { IndicatorWatch.reset() }
        IndicatorWatch.check(.frame, at: 1)  // no task: not counted
        IndicatorWatch.publish(acting: true, shown: false, at: 10)
        IndicatorWatch.check(.frame, at: 10.1)  // inside the grace for a new task
        IndicatorWatch.publish(acting: true, shown: true, at: 10.2)
        IndicatorWatch.check(.command, at: 10.3)
        IndicatorWatch.publish(acting: true, shown: false, at: 11)  // hidden mid-task
        IndicatorWatch.check(.frame, at: 11)
        IndicatorWatch.check(.command, at: 11)
        #expect(IndicatorWatch.counts == .init(frames: 2, frameMisses: 1, commands: 2, commandMisses: 1))
        IndicatorWatch.publish(acting: false, shown: false, at: 12)
        IndicatorWatch.check(.frame, at: 12)
        #expect(IndicatorWatch.counts.misses == 2)
    }

    @Test func stopHasAWordAndA24PointTarget() {
        #expect(LabelPill.stopHit == 24)
    }


    @Test func wholeScreenBadgeIsPreserved() {
        for s in BuddyState.allCases {
            #expect(ActivityIndicator.showsWholeScreenBadge(sharingWholeScreen: true, state: s)
                    == (ActivityIndicator.acting(s) || s == .listening))
            #expect(!ActivityIndicator.showsWholeScreenBadge(sharingWholeScreen: false, state: s))
        }
        #expect(LabelPill.stopHit == 24)
    }
}
