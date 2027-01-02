// ParakeetANEStreamJoinerTests.swift
// ParakeetANEStreamTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

@testable import STTModule
import XCTest

final class ParakeetANEStreamJoinerTests: XCTestCase {

    func testGroupTokensCombinesSubwordsAndShiftsTimestamps() {
        let tokens = [
            AlignedToken(id: 1, text: " hello", start: 0.2, duration: 0.2),
            AlignedToken(id: 2, text: ",", start: 0.4, duration: 0.05),
            AlignedToken(id: 3, text: " wor", start: 0.5, duration: 0.15),
            AlignedToken(id: 4, text: "ld", start: 0.65, duration: 0.15),
            AlignedToken(id: 5, text: ".", start: 0.8, duration: 0.05),
        ]

        let words = ParakeetANEStreamJoiner.groupTokens(tokens, windowStartTime: 2.0)
        XCTAssertEqual(words.map(\.text), ["hello,", "world."])
        XCTAssertEqual(words.map(\.normalized), ["hello", "world"])
        XCTAssertEqual(words[0].startTime, 2.2, accuracy: 0.001)
        XCTAssertEqual(words[0].endTime, 2.45, accuracy: 0.001)
        XCTAssertEqual(words[1].startTime, 2.5, accuracy: 0.001)
        XCTAssertEqual(words[1].endTime, 2.85, accuracy: 0.001)
    }

    func testTwoWindowAgreementAndCommitMargin() {
        var joiner = ParakeetANEStreamJoiner(commitMarginSeconds: 1.0)

        // Window 1: [0.0, 2.0], words at 0.2-0.5 ("the"), 0.6-0.9 ("cat"), 1.1-1.5 ("sat").
        // First window has no previous window to agree with, so nothing finalizes yet.
        let w1 = [
            ParakeetTimedWord(text: "the", startTime: 0.2, endTime: 0.5),
            ParakeetTimedWord(text: "cat", startTime: 0.6, endTime: 0.9),
            ParakeetTimedWord(text: "sat", startTime: 1.1, endTime: 1.5),
        ]
        let u1 = joiner.applyWindow(w1, windowStartTime: 0.0, windowEndTime: 2.0, isLeftEdgeTruncated: false)
        XCTAssertTrue(u1.newlyFinalized.isEmpty)
        XCTAssertEqual(joiner.finalText, "")
        XCTAssertEqual(joiner.draftText, "the cat sat")

        // Window 2: [0.0, 2.5], cutoff = 1.5. "the" (end 0.5) and "cat" (end 0.9) agree and are < 1.5.
        // "sat" ends at 1.5 (not strictly < 1.5), so it stays draft.
        let w2 = [
            ParakeetTimedWord(text: "the", startTime: 0.2, endTime: 0.5),
            ParakeetTimedWord(text: "cat", startTime: 0.6, endTime: 0.9),
            ParakeetTimedWord(text: "sat", startTime: 1.1, endTime: 1.5),
            ParakeetTimedWord(text: "down", startTime: 1.6, endTime: 2.1),
        ]
        let u2 = joiner.applyWindow(w2, windowStartTime: 0.0, windowEndTime: 2.5, isLeftEdgeTruncated: false)
        XCTAssertEqual(u2.newlyFinalized.map(\.text), ["the", "cat"])
        XCTAssertEqual(joiner.finalText, "the cat")
        XCTAssertEqual(joiner.draftText, "sat down")

        // Window 3: [0.0, 3.0], cutoff = 2.0. "sat" (end 1.5) agrees and becomes final; "the cat" never repeats.
        let w3 = [
            ParakeetTimedWord(text: "the", startTime: 0.2, endTime: 0.5),
            ParakeetTimedWord(text: "cat", startTime: 0.6, endTime: 0.9),
            ParakeetTimedWord(text: "sat", startTime: 1.1, endTime: 1.5),
            ParakeetTimedWord(text: "down", startTime: 1.6, endTime: 2.1),
        ]
        let u3 = joiner.applyWindow(w3, windowStartTime: 0.0, windowEndTime: 3.0, isLeftEdgeTruncated: false)
        XCTAssertEqual(u3.newlyFinalized.map(\.text), ["sat"])
        XCTAssertEqual(joiner.finalText, "the cat sat")
        XCTAssertEqual(joiner.draftText, "down")
    }

    func testOverlapDisagreementOverThreeSecondsCountsAndLaterWinsDraft() {
        var joiner = ParakeetANEStreamJoiner(
            commitMarginSeconds: 1.0,
            overlapDisagreementSeconds: 3.0
        )

        let w1 = [
            ParakeetTimedWord(text: "alpha", startTime: 0.1, endTime: 0.6),
            ParakeetTimedWord(text: "bravo", startTime: 1.2, endTime: 1.8),
            ParakeetTimedWord(text: "charlie", startTime: 2.4, endTime: 3.0),
            ParakeetTimedWord(text: "delta", startTime: 3.3, endTime: 3.8),
        ]
        _ = joiner.applyWindow(w1, windowStartTime: 0.0, windowEndTime: 4.5, isLeftEdgeTruncated: false)

        // Window 2 disagrees across [0.1, 3.8] (> 3.0 s) inside overlap [0.0, 4.5].
        let w2 = [
            ParakeetTimedWord(text: "one", startTime: 0.1, endTime: 0.6),
            ParakeetTimedWord(text: "two", startTime: 1.2, endTime: 1.8),
            ParakeetTimedWord(text: "three", startTime: 2.4, endTime: 3.0),
            ParakeetTimedWord(text: "four", startTime: 3.3, endTime: 3.8),
            ParakeetTimedWord(text: "five", startTime: 4.0, endTime: 4.4),
        ]
        let u2 = joiner.applyWindow(w2, windowStartTime: 0.0, windowEndTime: 5.0, isLeftEdgeTruncated: false)
        XCTAssertTrue(u2.overlapDisagreed)
        XCTAssertEqual(joiner.overlapDisagreementCount, 1)
        XCTAssertEqual(joiner.draftText, "one two three four five")
    }

    func testCloseSegmentWithWholeDecodePreservesFinalizedPrefix() {
        var joiner = ParakeetANEStreamJoiner(commitMarginSeconds: 1.0)

        let w1 = [
            ParakeetTimedWord(text: "good", startTime: 0.1, endTime: 0.4),
            ParakeetTimedWord(text: "morning", startTime: 0.5, endTime: 0.9),
            ParakeetTimedWord(text: "ever", startTime: 1.2, endTime: 1.6),
        ]
        _ = joiner.applyWindow(w1, windowStartTime: 0.0, windowEndTime: 2.0, isLeftEdgeTruncated: false)
        _ = joiner.applyWindow(w1, windowStartTime: 0.0, windowEndTime: 2.5, isLeftEdgeTruncated: false)
        XCTAssertEqual(joiner.finalText, "good morning")
        XCTAssertEqual(joiner.draftText, "ever")

        // Whole-segment decode fixes the draft tail ("everyone.") without touching "good morning".
        let whole = [
            ParakeetTimedWord(text: "good", startTime: 0.1, endTime: 0.4),
            ParakeetTimedWord(text: "morning", startTime: 0.5, endTime: 0.9),
            ParakeetTimedWord(text: "everyone.", startTime: 1.2, endTime: 1.8),
        ]
        let promoted = joiner.closeSegmentWithWholeDecode(whole, segmentEndTime: 2.5)
        XCTAssertEqual(promoted.map(\.text), ["everyone."])
        XCTAssertEqual(joiner.finalText, "good morning everyone.")
        XCTAssertEqual(joiner.draftText, "")
    }

    func testSlidingWindowsOverLongUnbrokenSequenceNeverLoseOrDoubleWords() {
        var joiner = ParakeetANEStreamJoiner(commitMarginSeconds: 1.0)

        // 40 words spaced 0.45 s apart (~18 s unbroken speech).
        let truth: [ParakeetTimedWord] = (0..<40).map { i in
            let start = 0.2 + Double(i) * 0.45
            return ParakeetTimedWord(text: "word\(i)", startTime: start, endTime: start + 0.35)
        }

        var previousFinal = ""
        var end = 0.5
        while end <= 19.0 {
            let start = max(0.0, end - 5.03)
            let windowWords = truth.filter { $0.startTime >= start && $0.endTime <= end }
            _ = joiner.applyWindow(
                windowWords,
                windowStartTime: start,
                windowEndTime: end,
                isLeftEdgeTruncated: start > 0
            )
            XCTAssertTrue(
                joiner.finalText.hasPrefix(previousFinal),
                "finalText regressed from '\(previousFinal)' to '\(joiner.finalText)'"
            )
            previousFinal = joiner.finalText
            end += 0.5
        }
        _ = joiner.closeSegmentKeepingJoined(segmentEndTime: 19.0)
        XCTAssertTrue(joiner.finalText.hasPrefix(previousFinal))
        XCTAssertEqual(joiner.allFinalizedWords.map(\.text), truth.map(\.text))
    }
}
