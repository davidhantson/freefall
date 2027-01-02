import AppKit
import Foundation
import SwiftUI
import Testing
@testable import FreefallClient
@testable import FreefallCore

@MainActor @Suite struct PillSlotTests {
    @Test func capsuleFollowsTheTurnAndNotTheBuddy() {
        for visible in [true, false] {
            let m = BuddyModel()
            m.visible = visible
            let start = CGPoint(x: 200, y: 100)
            m.beginCommunication(at: start)
            #expect(ActivityCapsule.slot(for: m) == .empty)
            m.set(state: .listening)
            m.transcript("Open de map", final: false)
            m.transcript("Open de documentenmap", final: true)
            #expect(m.bubble?.text == "Open de documentenmap" && m.bubble?.transcriptFinal == true)
            #expect(ActivityCapsule.slot(for: m) == .label)
            m.set(state: .thinking)
            #expect(m.bubble?.retireAt != nil)
            m.advance(pointer: CGPoint(x: 1700, y: 900))
            #expect(m.communicationAnchor == start)
            m.set(state: .working)
            m.showStep("Open Finder")
            #expect(m.bubble?.style == .step)
            m.sayPartial("Gevonden")
            m.say("Gevonden. De map is open.")
            m.set(state: .done)
            m.set(state: .idle)
            #expect(ActivityCapsule.slot(for: m) == .label) // answer survives task completion
            let next = CGPoint(x: 1800, y: 500)
            m.beginCommunication(at: next)
            m.set(state: .listening)
            #expect(m.bubble == nil && m.communicationAnchor == next)
            m.set(state: .idle)
            #expect(ActivityCapsule.slot(for: m) == .empty)
        }
    }

    @Test func aConfirmationAlwaysTakesTheSingleSlot() {
        var config = SessionConfig()
        config.mode = .dryRun
        config.captureEnabled = false
        let overlay = OverlayController()
        let session = ClientSession(config: config, overlay: overlay)
        let m = overlay.model
        for on in [false, true] {
            m.visible = on
            session.handle(Envelope(type: EventType.confirmRequest, ts: 0,
                                    data: ["confirm_id": "k1", "cmd_id": "c1", "summary": "Send the message", "countdown_s": 10]))
            #expect(ActivityCapsule.slot(for: m) == .confirm)
            m.answerConfirm(false)
            #expect(ActivityCapsule.slot(for: m) != .confirm)
        }
    }

    @Test func longDutchTranscriptShowsItsLatestWords() {
        let text = String(repeating: "Open het document en controleer de laatste wijzigingen. ", count: 15) + "De laatste woorden blijven zichtbaar."
        let displayed = CapsuleText.tail(text, width: 310, lines: 3)
        #expect(displayed.count < text.count)
        #expect(displayed.hasSuffix("De laatste woorden blijven zichtbaar."))
        let host = NSHostingView(rootView: CapsuleText(text: text, provisional: false, width: 310, lines: 3))
        host.layoutSubtreeIfNeeded()
        #expect(host.fittingSize.height > 0 && host.fittingSize.height < 80)
    }
}
