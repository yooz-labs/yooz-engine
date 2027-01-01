// ParakeetANEStreamJoiner.swift
// STTModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// A single word with absolute stream timestamps and lifecycle metadata.
public struct ParakeetTimedWord: Sendable, Equatable {
    /// Display text of the word (including any attached trailing punctuation).
    public let text: String
    /// Lowercased, punctuation-trimmed form used for overlap agreement matching.
    public let normalized: String
    /// Word start time in seconds from the start of the stream.
    public let startTime: Double
    /// Word end time in seconds from the start of the stream.
    public let endTime: Double
    /// Stream audio time (seconds) when this word was first emitted as a draft.
    public let firstDraftAtAudioTime: Double?
    /// Stream audio time (seconds) when this word became final.
    public let finalizedAtAudioTime: Double?

    public var midpoint: Double {
        0.5 * (startTime + endTime)
    }

    public init(
        text: String,
        normalized: String? = nil,
        startTime: Double,
        endTime: Double,
        firstDraftAtAudioTime: Double? = nil,
        finalizedAtAudioTime: Double? = nil
    ) {
        self.text = text
        self.normalized = normalized ?? Self.normalize(text)
        self.startTime = startTime
        self.endTime = max(startTime, endTime)
        self.firstDraftAtAudioTime = firstDraftAtAudioTime
        self.finalizedAtAudioTime = finalizedAtAudioTime
    }

    public func withTiming(
        firstDraftAtAudioTime: Double?,
        finalizedAtAudioTime: Double?
    ) -> ParakeetTimedWord {
        ParakeetTimedWord(
            text: text,
            normalized: normalized,
            startTime: startTime,
            endTime: endTime,
            firstDraftAtAudioTime: firstDraftAtAudioTime ?? self.firstDraftAtAudioTime,
            finalizedAtAudioTime: finalizedAtAudioTime ?? self.finalizedAtAudioTime
        )
    }

    public static func normalize(_ word: String) -> String {
        let trimmed = word.trimmingCharacters(in: .whitespacesAndNewlines)
        let scalars = trimmed.unicodeScalars.filter { scalar in
            CharacterSet.alphanumerics.contains(scalar) || scalar == "'"
        }
        return String(String.UnicodeScalarView(scalars)).lowercased()
    }
}

/// Joins overlapping sliding-window decodes into a strictly growing finalized
/// transcript plus a mutable draft tail.
///
/// Rules:
/// - Words are matched by time and normalized text in window overlap.
/// - A word becomes final when it ends more than `commitMarginSeconds` before
///   the end of the window and two consecutive windows agree on it.
/// - Words about to leave the left edge of a truncated sliding window are
///   committed before the window moves past them so no word is lost at a joint.
/// - If two consecutive windows disagree over an overlap span longer than
///   `overlapDisagreementSeconds`, the later window wins for draft and the
///   event is counted.
/// - Already-finalized words never change and never repeat.
struct ParakeetANEStreamJoiner: Sendable {
    struct Update: Sendable {
        let newlyFinalized: [ParakeetTimedWord]
        let draft: [ParakeetTimedWord]
        let overlapDisagreed: Bool
    }

    let commitMarginSeconds: Double
    let overlapDisagreementSeconds: Double
    let leftEdgeFlushSeconds: Double
    let timeMatchToleranceSeconds: Double

    /// All finalized words across the entire stream (append-only).
    private(set) var allFinalizedWords: [ParakeetTimedWord] = []
    /// Finalized words belonging to the current speech segment (append-only within segment).
    private(set) var segmentFinalizedWords: [ParakeetTimedWord] = []
    /// Current draft words (unfinalized tail of the current segment).
    private(set) var draftWords: [ParakeetTimedWord] = []
    /// Unfinalized candidate words from the previous window, for 2-window agreement.
    private var previousCandidates: [ParakeetTimedWord] = []
    private var previousWindowStartTime: Double?
    private var previousWindowEndTime: Double?
    /// Earliest stream audio time each `(normalized, quantizedStart)` was seen in draft.
    private var firstDraftSeenByWord: [String: Double] = [:]
    /// Number of times consecutive windows disagreed over `> overlapDisagreementSeconds`.
    private(set) var overlapDisagreementCount: Int = 0

    init(
        commitMarginSeconds: Double = 1.0,
        overlapDisagreementSeconds: Double = 3.0,
        leftEdgeFlushSeconds: Double = 0.75,
        timeMatchToleranceSeconds: Double = 0.6
    ) {
        self.commitMarginSeconds = commitMarginSeconds
        self.overlapDisagreementSeconds = overlapDisagreementSeconds
        self.leftEdgeFlushSeconds = leftEdgeFlushSeconds
        self.timeMatchToleranceSeconds = timeMatchToleranceSeconds
    }

    var finalText: String {
        Self.joinWords(allFinalizedWords)
    }

    var draftText: String {
        Self.joinWords(draftWords)
    }

    var fullText: String {
        let finalPart = finalText
        let draftPart = draftText
        if finalPart.isEmpty { return draftPart }
        if draftPart.isEmpty { return finalPart }
        return finalPart + " " + draftPart
    }

    mutating func reset() {
        allFinalizedWords.removeAll(keepingCapacity: true)
        segmentFinalizedWords.removeAll(keepingCapacity: true)
        draftWords.removeAll(keepingCapacity: true)
        previousCandidates.removeAll(keepingCapacity: true)
        previousWindowStartTime = nil
        previousWindowEndTime = nil
        firstDraftSeenByWord.removeAll(keepingCapacity: true)
        overlapDisagreementCount = 0
    }

    /// Group SentencePiece `AlignedToken`s from a decoded window into timed words
    /// with absolute stream timestamps.
    static func groupTokens(
        _ tokens: [AlignedToken],
        windowStartTime: Double
    ) -> [ParakeetTimedWord] {
        var words: [ParakeetTimedWord] = []
        words.reserveCapacity(tokens.count / 2 + 1)

        var currentText = ""
        var currentStart: Double = 0
        var currentEnd: Double = 0
        var hasCurrent = false

        func flushCurrent() {
            guard hasCurrent else { return }
            let trimmed = currentText.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty {
                words.append(
                    ParakeetTimedWord(
                        text: trimmed,
                        startTime: currentStart,
                        endTime: max(currentEnd, currentStart + 0.04)
                    )
                )
            }
            currentText = ""
            hasCurrent = false
        }

        for token in tokens {
            let raw = token.text
            if raw.isEmpty { continue }
            let tokenStart = windowStartTime + Double(token.start)
            let tokenEnd = tokenStart + Double(max(0, token.duration))

            let startsWithSpace = raw.first?.isWhitespace == true
            let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty {
                flushCurrent()
                continue
            }

            if startsWithSpace || !hasCurrent {
                flushCurrent()
                currentText = trimmed
                currentStart = tokenStart
                currentEnd = tokenEnd
                hasCurrent = true
            } else {
                currentText += trimmed
                currentEnd = max(currentEnd, tokenEnd)
            }
        }
        flushCurrent()
        return words
    }

    /// Apply a newly decoded window covering `[windowStartTime, windowEndTime]`.
    mutating func applyWindow(
        _ windowWords: [ParakeetTimedWord],
        windowStartTime: Double,
        windowEndTime: Double,
        isLeftEdgeTruncated: Bool
    ) -> Update {
        let candidates = alignAfterFinalized(windowWords)
        let taggedCandidates = tagFirstDraftTimes(candidates, observedAt: windowEndTime)

        var disagreed = false
        if let prevStart = previousWindowStartTime,
           let prevEnd = previousWindowEndTime,
           !previousCandidates.isEmpty {
            let committedFloor = segmentFinalizedWords.last?.endTime ?? prevStart
            let overlapStart = max(max(prevStart, windowStartTime), committedFloor)
            let overlapEnd = min(prevEnd, windowEndTime)
            if overlapEnd - overlapStart > overlapDisagreementSeconds {
                if Self.overlapDisagreementSpan(
                    previous: previousCandidates,
                    current: taggedCandidates,
                    overlapStart: overlapStart,
                    overlapEnd: overlapEnd,
                    tolerance: timeMatchToleranceSeconds
                ) > overlapDisagreementSeconds {
                    overlapDisagreementCount += 1
                    disagreed = true
                }
            }
        }

        let commitCutoff = windowEndTime - commitMarginSeconds
        var newlyFinalized: [ParakeetTimedWord] = []
        var promoteCount = 0
        var prevCursor = 0

        for idx in 0..<taggedCandidates.count {
            let word = taggedCandidates[idx]
            guard word.endTime < commitCutoff else { break }

            let agreed = matchInPrevious(
                word: word,
                previous: previousCandidates,
                cursor: &prevCursor
            )
            let nearLeftEdge = isLeftEdgeTruncated && word.startTime < windowStartTime + leftEdgeFlushSeconds

            if agreed || nearLeftEdge {
                let finalizedWord = word.withTiming(
                    firstDraftAtAudioTime: word.firstDraftAtAudioTime ?? windowEndTime,
                    finalizedAtAudioTime: windowEndTime
                )
                newlyFinalized.append(finalizedWord)
                segmentFinalizedWords.append(finalizedWord)
                allFinalizedWords.append(finalizedWord)
                promoteCount = idx + 1
            } else {
                break
            }
        }

        let remainingDraft = Array(taggedCandidates[promoteCount...])
        draftWords = remainingDraft
        previousCandidates = remainingDraft
        previousWindowStartTime = windowStartTime
        previousWindowEndTime = windowEndTime

        return Update(
            newlyFinalized: newlyFinalized,
            draft: remainingDraft,
            overlapDisagreed: disagreed
        )
    }

    /// Close the current segment (`<= 15 s`) using a whole-segment decode.
    /// Already-finalized words remain untouched; draft words take the whole-segment result.
    mutating func closeSegmentWithWholeDecode(
        _ wholeSegmentWords: [ParakeetTimedWord],
        segmentEndTime: Double
    ) -> [ParakeetTimedWord] {
        let suffix = alignAfterFinalized(wholeSegmentWords)
        let newlyFinalized = suffix.map { word in
            let key = draftKey(for: word)
            let firstDraft = firstDraftSeenByWord[key] ?? segmentEndTime
            return word.withTiming(
                firstDraftAtAudioTime: firstDraft,
                finalizedAtAudioTime: segmentEndTime
            )
        }
        segmentFinalizedWords.append(contentsOf: newlyFinalized)
        allFinalizedWords.append(contentsOf: newlyFinalized)
        clearSegmentState()
        return newlyFinalized
    }

    /// Close the current segment (`> 15 s`) keeping the joined sliding-window text.
    mutating func closeSegmentKeepingJoined(segmentEndTime: Double) -> [ParakeetTimedWord] {
        let newlyFinalized = draftWords.map { word in
            word.withTiming(
                firstDraftAtAudioTime: word.firstDraftAtAudioTime ?? segmentEndTime,
                finalizedAtAudioTime: segmentEndTime
            )
        }
        segmentFinalizedWords.append(contentsOf: newlyFinalized)
        allFinalizedWords.append(contentsOf: newlyFinalized)
        clearSegmentState()
        return newlyFinalized
    }

    // MARK: - Private Helpers

    private mutating func clearSegmentState() {
        segmentFinalizedWords.removeAll(keepingCapacity: true)
        draftWords.removeAll(keepingCapacity: true)
        previousCandidates.removeAll(keepingCapacity: true)
        previousWindowStartTime = nil
        previousWindowEndTime = nil
        firstDraftSeenByWord.removeAll(keepingCapacity: true)
    }

    private mutating func tagFirstDraftTimes(
        _ words: [ParakeetTimedWord],
        observedAt audioTime: Double
    ) -> [ParakeetTimedWord] {
        words.map { word in
            let key = draftKey(for: word)
            let seen: Double
            if let existing = firstDraftSeenByWord[key] {
                seen = existing
            } else {
                seen = audioTime
                firstDraftSeenByWord[key] = audioTime
            }
            return word.withTiming(firstDraftAtAudioTime: seen, finalizedAtAudioTime: nil)
        }
    }

    private func draftKey(for word: ParakeetTimedWord) -> String {
        let bucket = Int((word.startTime * 2.0).rounded())
        return "\(word.normalized)@\(bucket)"
    }

    /// Return the slice of `windowWords` that comes strictly after `segmentFinalizedWords`,
    /// preventing both lost and doubled words across window joints.
    private func alignAfterFinalized(_ windowWords: [ParakeetTimedWord]) -> [ParakeetTimedWord] {
        guard !windowWords.isEmpty else { return [] }
        guard let lastFinal = segmentFinalizedWords.last else { return windowWords }

        let anchorWindow = 0.85

        // 1. Exact suffix anchor match against the tail of `segmentFinalizedWords`.
        let maxAnchorLen = min(8, segmentFinalizedWords.count)
        for anchorLen in stride(from: maxAnchorLen, through: 1, by: -1) {
            let anchorStart = segmentFinalizedWords.count - anchorLen
            let anchor = segmentFinalizedWords[anchorStart...]
            let anchorNorms = anchor.map(\.normalized)
            if anchorNorms.allSatisfy(\.isEmpty) { continue }

            var bestEndIndex: Int?
            var bestTimeError = Double.infinity

            if windowWords.count >= anchorLen {
                for startIdx in 0...(windowWords.count - anchorLen) {
                    var allMatch = true
                    for offset in 0..<anchorLen {
                        if windowWords[startIdx + offset].normalized != anchorNorms[offset] {
                            allMatch = false
                            break
                        }
                    }
                    guard allMatch else { continue }
                    let matchedLast = windowWords[startIdx + anchorLen - 1]
                    let timeError = abs(matchedLast.startTime - lastFinal.startTime)
                    if timeError <= anchorWindow, timeError < bestTimeError {
                        bestTimeError = timeError
                        bestEndIndex = startIdx + anchorLen
                    }
                }
            }

            if let endIndex = bestEndIndex {
                return Array(windowWords[endIndex...])
            }
        }

        // 2. Penultimate anchor match (tolerates a 1-word transcription wobble right at the seam).
        if segmentFinalizedWords.count >= 2 {
            let penult = segmentFinalizedWords[segmentFinalizedWords.count - 2]
            let maxPenultLen = min(4, segmentFinalizedWords.count - 1)
            for anchorLen in stride(from: maxPenultLen, through: 1, by: -1) {
                let anchorStart = segmentFinalizedWords.count - 1 - anchorLen
                let anchorNorms = segmentFinalizedWords[anchorStart..<(segmentFinalizedWords.count - 1)]
                    .map(\.normalized)
                if anchorNorms.allSatisfy(\.isEmpty) { continue }

                var bestEndIndex: Int?
                var bestTimeError = Double.infinity
                if windowWords.count >= anchorLen {
                    for startIdx in 0...(windowWords.count - anchorLen) {
                        var allMatch = true
                        for offset in 0..<anchorLen {
                            if windowWords[startIdx + offset].normalized != anchorNorms[offset] {
                                allMatch = false
                                break
                            }
                        }
                        guard allMatch else { continue }
                        let matchedPenult = windowWords[startIdx + anchorLen - 1]
                        let timeError = abs(matchedPenult.startTime - penult.startTime)
                        if timeError <= anchorWindow, timeError < bestTimeError {
                            bestTimeError = timeError
                            bestEndIndex = startIdx + anchorLen
                        }
                    }
                }
                if var nextIdx = bestEndIndex {
                    // Skip the single word corresponding to `lastFinal` if its timestamp sits
                    // at or before `lastFinal.endTime + 0.15`.
                    if nextIdx < windowWords.count,
                       windowWords[nextIdx].midpoint <= lastFinal.endTime + 0.15 {
                        nextIdx += 1
                    }
                    return Array(windowWords[nextIdx...])
                }
            }
        }

        // 3. Time-cursor fallback when no lexical anchor matched.
        let committedEnd = lastFinal.endTime
        var firstIdx = windowWords.firstIndex(where: { $0.midpoint > committedEnd + 0.05 }) ?? windowWords.count
        if firstIdx < windowWords.count,
           !lastFinal.normalized.isEmpty,
           windowWords[firstIdx].normalized == lastFinal.normalized,
           windowWords[firstIdx].startTime < committedEnd + 0.35 {
            firstIdx += 1
        }
        return Array(windowWords[firstIdx...])
    }

    private func matchInPrevious(
        word: ParakeetTimedWord,
        previous: [ParakeetTimedWord],
        cursor: inout Int
    ) -> Bool {
        while cursor < previous.count && previous[cursor].endTime < word.startTime - timeMatchToleranceSeconds {
            cursor += 1
        }
        guard cursor < previous.count else { return false }
        let candidate = previous[cursor]
        if candidate.normalized == word.normalized,
           abs(candidate.startTime - word.startTime) <= timeMatchToleranceSeconds {
            cursor += 1
            return true
        }
        return false
    }

    /// Compute the time span over which two candidate sequences disagree inside
    /// `[overlapStart, overlapEnd]`.
    static func overlapDisagreementSpan(
        previous: [ParakeetTimedWord],
        current: [ParakeetTimedWord],
        overlapStart: Double,
        overlapEnd: Double,
        tolerance: Double
    ) -> Double {
        let prev = previous.filter { $0.endTime > overlapStart && $0.startTime < overlapEnd }
        let cur = current.filter { $0.endTime > overlapStart && $0.startTime < overlapEnd }
        if prev.isEmpty && cur.isEmpty { return 0 }
        if prev.isEmpty {
            return max(0, (cur.last?.endTime ?? 0) - (cur.first?.startTime ?? 0))
        }
        if cur.isEmpty {
            return max(0, (prev.last?.endTime ?? 0) - (prev.first?.startTime ?? 0))
        }

        // LCS on normalized words within time tolerance.
        let m = prev.count
        let n = cur.count
        var dp = Array(repeating: Array(repeating: 0, count: n + 1), count: m + 1)
        for i in stride(from: m - 1, through: 0, by: -1) {
            for j in stride(from: n - 1, through: 0, by: -1) {
                if prev[i].normalized == cur[j].normalized,
                   abs(prev[i].startTime - cur[j].startTime) <= tolerance {
                    dp[i][j] = 1 + dp[i + 1][j + 1]
                } else {
                    dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
                }
            }
        }

        var matchedPrev = Array(repeating: false, count: m)
        var matchedCur = Array(repeating: false, count: n)
        var i = 0
        var j = 0
        while i < m && j < n {
            if prev[i].normalized == cur[j].normalized,
               abs(prev[i].startTime - cur[j].startTime) <= tolerance,
               dp[i][j] == 1 + dp[i + 1][j + 1] {
                matchedPrev[i] = true
                matchedCur[j] = true
                i += 1
                j += 1
            } else if dp[i + 1][j] >= dp[i][j + 1] {
                i += 1
            } else {
                j += 1
            }
        }

        var minStart = Double.infinity
        var maxEnd = -Double.infinity
        for idx in 0..<m where !matchedPrev[idx] {
            minStart = min(minStart, max(overlapStart, prev[idx].startTime))
            maxEnd = max(maxEnd, min(overlapEnd, prev[idx].endTime))
        }
        for idx in 0..<n where !matchedCur[idx] {
            minStart = min(minStart, max(overlapStart, cur[idx].startTime))
            maxEnd = max(maxEnd, min(overlapEnd, cur[idx].endTime))
        }
        guard minStart.isFinite, maxEnd.isFinite else { return 0 }
        return max(0, maxEnd - minStart)
    }

    private static func joinWords(_ words: [ParakeetTimedWord]) -> String {
        guard !words.isEmpty else { return "" }
        return words.map(\.text).joined(separator: " ")
    }
}
