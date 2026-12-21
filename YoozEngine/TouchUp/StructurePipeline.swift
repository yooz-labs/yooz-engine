// StructurePipeline.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Detected utterance structure kind for Stage-0/1/3 formatting.
public enum StructureKind: String, Sendable, Codable, Equatable {
    case prose
    case bullet
    case numbered
    case paragraphs
}

/// Wire-level structure-formatting mode requested by the caller.
public enum StructureMode: String, Sendable, Codable, Equatable {
    case off
    case explicit
    case smart

    public init?(rawWireValue: String?) {
        guard let rawWireValue else { return nil }
        let normalized = rawWireValue
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        self.init(rawValue: normalized)
    }
}

/// Bullet prefix style for Stage-3 structured list rendering.
public enum BulletStyle: String, Sendable, Codable, Equatable {
    case markdown
    case auto
    case bullet

    public init(rawWireValue: String?) {
        guard let rawWireValue else {
            self = .markdown
            return
        }
        let normalized = rawWireValue
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        self = BulletStyle(rawValue: normalized) ?? .markdown
    }
}

/// Verbatim utterance segmentation plan emitted by Stage-0 deterministic split
/// or Stage-1 (`nava-structure`) model classification.
public struct StructuredUtterancePlan: Equatable, Sendable, Codable {
    public let kind: StructureKind
    public let lead: String?
    public let items: [String]
    public let tail: String?

    public init(
        kind: StructureKind,
        lead: String? = nil,
        items: [String] = [],
        tail: String? = nil
    ) {
        self.kind = kind
        self.lead = lead
        self.items = items
        self.tail = tail
    }

    private enum CodingKeys: String, CodingKey {
        case kind
        case lead
        case items
        case tail
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.kind = try container.decode(StructureKind.self, forKey: .kind)
        self.lead = try container.decodeIfPresent(String.self, forKey: .lead)
        self.items = try container.decodeIfPresent([String].self, forKey: .items) ?? []
        self.tail = try container.decodeIfPresent(String.self, forKey: .tail)
    }

    public static func parseStructuredPlan(_ raw: String) -> StructuredUtterancePlan? {
        StructurePipeline.parseStructuredPlan(raw)
    }
}

/// Outcome of the pure-Swift Stage-0 heuristic gate.
public enum Stage0Decision: Equatable, Sendable {
    case skip
    case explicitSplit(StructuredUtterancePlan)
    case runStage1Model
}

/// Namespace for strict Stage-1 JSON plan decoding.
public enum StructurePipeline {
    /// Strict JSON object decoder for Stage-1 `nava-structure` output.
    ///
    /// Strips optional markdown code fences, normalizes empty `lead`/`tail`
    /// strings to `nil`, and rejects non-prose plans with fewer than two
    /// non-empty items.
    public static func parseStructuredPlan(_ raw: String) -> StructuredUtterancePlan? {
        let stripped = stripOptionalCodeFence(raw)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard stripped.hasPrefix("{"), stripped.hasSuffix("}"),
              let data = stripped.data(using: .utf8),
              let decoded = try? JSONDecoder().decode(StructuredUtterancePlan.self, from: data)
        else {
            return nil
        }

        if decoded.kind == .prose {
            return StructuredUtterancePlan(kind: .prose, lead: nil, items: [], tail: nil)
        }

        let cleanedItems = decoded.items
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard cleanedItems.count >= 2 else {
            return nil
        }

        let cleanedLead = normalizedOptionalText(decoded.lead)
        let cleanedTail = normalizedOptionalText(decoded.tail)
        return StructuredUtterancePlan(
            kind: decoded.kind,
            lead: cleanedLead,
            items: cleanedItems,
            tail: cleanedTail
        )
    }

    private static func normalizedOptionalText(_ value: String?) -> String? {
        guard let value else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func stripOptionalCodeFence(_ text: String) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.hasPrefix("```"),
              trimmed.hasSuffix("```"),
              let firstNewline = trimmed.firstIndex(of: "\n")
        else {
            return text
        }
        let afterOpen = trimmed.index(after: firstNewline)
        let beforeClose = trimmed.index(trimmed.endIndex, offsetBy: -3)
        guard beforeClose > afterOpen else {
            return text
        }
        return String(trimmed[afterOpen..<beforeClose])
    }
}

/// Deterministic Stage-0 structure gate (0 ms CPU-only).
///
/// Routes unambiguous spoken boundary cues (`"new paragraph"`, clause-boundary
/// `"new line"`, etc.) straight to `.explicitSplit`, skips plain prose and
/// `"terminal"` utterances with zero overhead, and gates Stage-1 4B execution
/// behind `mode == .smart && isPushToTalk` + conservative structural triggers.
public enum Stage0StructureGate {
    public static func decide(
        text: String,
        scenario: String,
        mode: StructureMode,
        isPushToTalk: Bool,
        hasNavaStructure: Bool = false
    ) -> Stage0Decision {
        let normalizedScenario = scenario
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let trimmedText = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard mode != .off, normalizedScenario != "terminal", !trimmedText.isEmpty else {
            return .skip
        }

        let delegateBulletsToStage1 = (mode == .smart && isPushToTalk && hasNavaStructure)
        let words = trimmedText.split { $0.isWhitespace || $0.isNewline }

        if delegateBulletsToStage1 {
            if containsBulletOrListCue(trimmedText) && words.count >= 6 {
                return .runStage1Model
            }
            if let paragraphPlan = explicitParagraphOrLineSplitPlan(for: trimmedText) {
                return .explicitSplit(paragraphPlan)
            }
        } else if let explicitPlan = explicitBoundarySplitPlan(for: trimmedText) {
            return .explicitSplit(explicitPlan)
        }

        guard mode == .smart, isPushToTalk else {
            return .skip
        }

        guard words.count >= 6 else {
            return .skip
        }

        if matchesConservativeSmartTrigger(trimmedText) {
            return .runStage1Model
        }

        return .skip
    }

    // MARK: - Explicit deterministic splitting

    private static let englishParagraphRegex = try? NSRegularExpression(
        pattern: #"\b(?:new|next)\s+paragraph\b"#,
        options: [.caseInsensitive]
    )
    private static let englishSentenceBoundedParagraphRegex = try? NSRegularExpression(
        pattern: #"(?<=[.!?])\s+((?:real\s+)?paragraph[.!?,:;-])(?=\s+\S)"#,
        options: [.caseInsensitive]
    )
    private static let englishLineRegex = try? NSRegularExpression(
        pattern: #"\b(?:new|next)\s+line\b"#,
        options: [.caseInsensitive]
    )
    private static let englishBulletCueRegex = try? NSRegularExpression(
        pattern: #"\b(?:(?:next\s+)?bullet\s+point|next\s+bullet|next\s+item)\b"#,
        options: [.caseInsensitive]
    )
    static let openingBulletDirectiveRegex: NSRegularExpression? = {
        let filler = #"(?:(?:uh|um|okay|ok|so|well|please)[,\s]+)*"#
        let leadIn = #"(?:(?:let(?:'|’)?s|please)\s+)?"#
        let bulletNoun = #"(?:bullet(?:ed)?\s+(?:points?|list)|bullets)"#
        let verbForm = #"(?:make|insert|add|create|start|use)\s+(?:(?:this|these)\s+(?:into\s+)?)?(?:a\s+|some\s+)?"# + bulletNoun
        let transformForm = #"(?:format|turn)\s+(?:(?:this|these)\s+)?(?:as|into)\s+(?:a\s+)?"# + bulletNoun
        let bareForm = #"bullet(?:ed)?\s+(?:points|list)"#
        let pattern = #"^"# + filler + leadIn
            + #"(?:"# + verbForm + #"|"# + transformForm + #"|"# + bareForm + #")\s*(?:[.!?:;,\-]+(?=\s|$)|$)"#
        return try? NSRegularExpression(pattern: pattern, options: [.caseInsensitive])
    }()
    private static let englishListDirectiveRegex = try? NSRegularExpression(
        pattern: #"\b(?:bullet(?:ed)?\s+(?:points?|list)|numbered\s+list)\b"#,
        options: [.caseInsensitive]
    )
    private static let persianParagraphRegex = try? NSRegularExpression(
        pattern: #"(?:^|[^\p{L}\p{M}\p{N}])(پاراگراف[\s\u200C]+جدید)(?:$|[^\p{L}\p{M}\p{N}])"#,
        options: []
    )
    private static let arabicParagraphRegex = try? NSRegularExpression(
        pattern: #"(?:^|[^\p{L}\p{M}\p{N}])(فقرة[\s]+جديدة)(?:$|[^\p{L}\p{M}\p{N}])"#,
        options: []
    )
    private static let persianLineRegex = try? NSRegularExpression(
        pattern: #"(?:^|[^\p{L}\p{M}\p{N}])(خط[\s\u200C]+جدید)(?:$|[^\p{L}\p{M}\p{N}])"#,
        options: []
    )
    private static let arabicLineRegex = try? NSRegularExpression(
        pattern: #"(?:^|[^\p{L}\p{M}\p{N}])(سطر[\s]+جديد)(?:$|[^\p{L}\p{M}\p{N}])"#,
        options: []
    )

    private static let englishParagraphBlockedPrevWords: Set<String> = [
        "a", "an", "the", "this", "that", "my", "your", "his", "her", "its",
        "our", "their", "each", "every", "one", "first", "second", "third",
        "last", "in", "from", "for", "of", "to", "read", "write", "add", "edit",
        "delete", "see",
    ]

    private static let englishParagraphBlockedNextWords: Set<String> = [
        "of", "about", "in", "on", "is", "was", "has", "had",
        "explains", "describes", "shows", "starts", "ends", "contains",
    ]

    private static let englishNewLineBlockedPrevWords: Set<String> = [
        "a", "an", "the", "this", "that", "each", "every", "one", "another",
        "some", "any", "no", "my", "your", "his", "her", "its", "our", "their",
        "with", "on", "at", "from", "for", "to", "as", "into", "onto", "like", "such",
        "next", "first", "second", "third", "last", "same", "whole", "entire",
        "single", "brand",
    ]

    private static let englishNewLineBlockedNextWords: Set<String> = [
        "of", "item", "items", "number", "numbers", "character", "characters",
        "char", "chars", "break", "breaks", "feed", "feeds", "ending", "endings",
        "separator", "separators", "is", "was", "are", "were", "has", "had",
    ]

    private static let englishBulletCueBlockedPrevWords: Set<String> = [
        "a", "an", "the", "this", "that", "my", "your", "his", "her", "its",
        "our", "their", "each", "every", "one", "another", "some", "any", "no",
        "good", "great", "valid", "strong", "main", "key", "important",
        "first", "second", "third", "last", "single", "extra",
        "in", "on", "at", "from", "for", "of", "to", "with", "as", "into", "about",
        "read", "see", "check", "review", "verify", "bring", "leave",
        "write", "add", "edit", "delete",
    ]

    private static let englishBulletCueBlockedNextWords: Set<String> = [
        "is", "was", "are", "were", "has", "had", "will", "would", "can",
        "could", "should", "about", "of", "in", "on", "for", "at", "from", "to",
        "that", "which",
    ]

    private static let persianLineBlockedPrevWords: Set<String> = [
        "یک", "این", "آن", "هر", "در", "به", "از", "با", "روی",
    ]

    private static let persianLineBlockedNextWords: Set<String> = [
        "از", "کد", "متن", "فایل", "است", "بود",
    ]

    private static let arabicLineBlockedPrevWords: Set<String> = [
        "في", "على", "من", "هذا", "هذه", "كل", "إلى", "الى", "مع",
    ]

    private static let arabicLineBlockedNextWords: Set<String> = [
        "من", "في", "الكود", "النص", "هو", "كان",
    ]

    private static func explicitBoundarySplitPlan(for text: String) -> StructuredUtterancePlan? {
        if let paragraphPlan = explicitParagraphOrLineSplitPlan(for: text) {
            return paragraphPlan
        }
        return explicitBulletSplitPlan(for: text)
    }

    private static func explicitParagraphOrLineSplitPlan(for text: String) -> StructuredUtterancePlan? {
        var cueRanges: [Range<String.Index>] = []
        let fullNSRange = NSRange(text.startIndex..., in: text)

        if let regex = englishParagraphRegex {
            for match in regex.matches(in: text, range: fullNSRange) {
                guard let range = Range(match.range, in: text) else { continue }
                if !isLiteralLineNPFrame(
                    in: text,
                    matchRange: range,
                    blockedPrev: englishParagraphBlockedPrevWords,
                    blockedNext: englishParagraphBlockedNextWords
                ) {
                    cueRanges.append(extendingOverTrailingSentencePunctuation(range, in: text))
                }
            }
        }

        if let regex = englishSentenceBoundedParagraphRegex {
            for match in regex.matches(in: text, range: fullNSRange) {
                if let range = Range(match.range(at: 1), in: text) {
                    cueRanges.append(range)
                }
            }
        }

        for regex in [persianParagraphRegex, arabicParagraphRegex] {
            guard let regex else { continue }
            for match in regex.matches(in: text, range: fullNSRange) {
                if let range = Range(match.range(at: 1), in: text) {
                    cueRanges.append(range)
                }
            }
        }

        if let regex = englishLineRegex {
            for match in regex.matches(in: text, range: fullNSRange) {
                guard let range = Range(match.range, in: text) else { continue }
                if !isLiteralLineNPFrame(
                    in: text,
                    matchRange: range,
                    blockedPrev: englishNewLineBlockedPrevWords,
                    blockedNext: englishNewLineBlockedNextWords
                ) {
                    cueRanges.append(extendingOverTrailingSentencePunctuation(range, in: text))
                }
            }
        }

        for (regex, prevSet, nextSet) in [
            (persianLineRegex, persianLineBlockedPrevWords, persianLineBlockedNextWords),
            (arabicLineRegex, arabicLineBlockedPrevWords, arabicLineBlockedNextWords),
        ] {
            guard let regex else { continue }
            for match in regex.matches(in: text, range: fullNSRange) {
                guard let range = Range(match.range(at: 1), in: text) else { continue }
                if !isLiteralLineNPFrame(
                    in: text,
                    matchRange: range,
                    blockedPrev: prevSet,
                    blockedNext: nextSet
                ) {
                    cueRanges.append(range)
                }
            }
        }

        guard !cueRanges.isEmpty else { return nil }

        cueRanges.sort { $0.lowerBound < $1.lowerBound }
        var mergedRanges: [Range<String.Index>] = []
        for range in cueRanges {
            if let last = mergedRanges.last, range.lowerBound < last.upperBound {
                mergedRanges[mergedRanges.count - 1] = last.lowerBound..<max(last.upperBound, range.upperBound)
            } else {
                mergedRanges.append(range)
            }
        }

        var rawSegments: [String] = []
        var cursor = text.startIndex
        for range in mergedRanges {
            let segment = String(text[cursor..<range.lowerBound])
            rawSegments.append(segment)
            cursor = range.upperBound
        }
        rawSegments.append(String(text[cursor..<text.endIndex]))

        let cleanedSegments = rawSegments.enumerated().compactMap { index, segment -> String? in
            var s = segment.trimmingCharacters(in: .whitespacesAndNewlines)
            if index > 0 {
                s = stripLeadingBoundaryPunctuation(s)
            }
            if index < rawSegments.count - 1 {
                s = stripTrailingBoundaryPunctuation(s)
            }
            let finalTrimmed = s.trimmingCharacters(in: .whitespacesAndNewlines)
            return finalTrimmed.isEmpty ? nil : finalTrimmed
        }

        guard cleanedSegments.count >= 2 else { return nil }
        return StructuredUtterancePlan(kind: .paragraphs, lead: nil, items: cleanedSegments, tail: nil)
    }

    private static func containsBulletOrListCue(_ text: String) -> Bool {
        let fullNSRange = NSRange(text.startIndex..., in: text)

        if let regex = englishBulletCueRegex {
            for match in regex.matches(in: text, range: fullNSRange) {
                guard let range = Range(match.range, in: text) else { continue }
                if !isLiteralLineNPFrame(
                    in: text,
                    matchRange: range,
                    blockedPrev: englishBulletCueBlockedPrevWords,
                    blockedNext: englishBulletCueBlockedNextWords
                ) {
                    return true
                }
            }
        }

        if let regex = openingBulletDirectiveRegex,
           regex.firstMatch(in: text, range: fullNSRange) != nil {
            return true
        }

        if let regex = englishListDirectiveRegex {
            for match in regex.matches(in: text, range: fullNSRange) {
                guard let range = Range(match.range, in: text) else { continue }
                if !isLiteralLineNPFrame(
                    in: text,
                    matchRange: range,
                    blockedPrev: englishBulletCueBlockedPrevWords,
                    blockedNext: englishBulletCueBlockedNextWords
                ) {
                    return true
                }
            }
        }

        return false
    }

    private static func explicitBulletSplitPlan(for text: String) -> StructuredUtterancePlan? {
        guard let regex = englishBulletCueRegex else { return nil }
        let fullNSRange = NSRange(text.startIndex..., in: text)
        var cueRanges: [Range<String.Index>] = []

        for match in regex.matches(in: text, range: fullNSRange) {
            guard let range = Range(match.range, in: text) else { continue }
            if !isLiteralLineNPFrame(
                in: text,
                matchRange: range,
                blockedPrev: englishBulletCueBlockedPrevWords,
                blockedNext: englishBulletCueBlockedNextWords
            ) {
                cueRanges.append(extendingOverTrailingSentencePunctuation(range, in: text))
            }
        }

        guard !cueRanges.isEmpty else { return nil }

        let rawPrefix = String(text[text.startIndex..<cueRanges[0].lowerBound])
        var lead: String?
        var items: [String] = []

        if let directiveRemainder = stripOpeningBulletDirective(from: rawPrefix) {
            lead = nil
            if !directiveRemainder.isEmpty {
                items.append(directiveRemainder)
            }
        } else {
            guard cueRanges.count >= 2 else { return nil }
            lead = cleanBulletLead(rawPrefix)
        }

        for idx in cueRanges.indices {
            let itemStart = cueRanges[idx].upperBound
            let itemEnd = idx + 1 < cueRanges.count ? cueRanges[idx + 1].lowerBound : text.endIndex
            var segment = String(text[itemStart..<itemEnd])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            segment = stripLeadingBoundaryPunctuation(segment)
            if idx + 1 < cueRanges.count {
                segment = stripTrailingBoundaryPunctuation(segment)
            }
            let finalTrimmed = segment.trimmingCharacters(in: .whitespacesAndNewlines)
            if !finalTrimmed.isEmpty {
                items.append(finalTrimmed)
            }
        }

        guard items.count >= 2 else { return nil }
        return StructuredUtterancePlan(kind: .bullet, lead: lead, items: items, tail: nil)
    }

    /// If `prefix` begins with an opening bullet directive (e.g. `"Uh make bullet points."`),
    /// returns the cleaned remainder (which may be empty if the prefix was directive-only,
    /// or a real first item). Returns `nil` when `prefix` does not start with a directive.
    private static func stripOpeningBulletDirective(from prefix: String) -> String? {
        let trimmed = prefix.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, let regex = openingBulletDirectiveRegex else {
            return nil
        }
        let nsRange = NSRange(trimmed.startIndex..., in: trimmed)
        guard let match = regex.firstMatch(in: trimmed, range: nsRange),
              let matchRange = Range(match.range, in: trimmed)
        else {
            return nil
        }
        var remainder = String(trimmed[matchRange.upperBound...])
            .trimmingCharacters(in: .whitespacesAndNewlines)
        remainder = stripLeadingBoundaryPunctuation(remainder)
        remainder = stripTrailingBoundaryPunctuation(remainder)
        return remainder.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func extendingOverTrailingSentencePunctuation(
        _ range: Range<String.Index>,
        in text: String
    ) -> Range<String.Index> {
        let sentenceEndPunctuation: Set<Character> = [".", "!", "?"]
        guard range.upperBound < text.endIndex,
              sentenceEndPunctuation.contains(text[range.upperBound])
        else {
            return range
        }
        let afterPunct = text.index(after: range.upperBound)
        if afterPunct == text.endIndex || text[afterPunct].isWhitespace || text[afterPunct].isNewline {
            return range.lowerBound..<afterPunct
        }
        return range
    }

    private static func cleanBulletLead(_ s: String) -> String? {
        var idx = s.endIndex
        let stripChars: Set<Character> = [",", ";", "-", "،", "؛"]
        while idx > s.startIndex {
            let prev = s.index(before: idx)
            if stripChars.contains(s[prev]) || s[prev].isWhitespace || s[prev].isNewline {
                idx = prev
            } else {
                break
            }
        }
        let trimmed = String(s[..<idx]).trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }

    private static func isLiteralLineNPFrame(
        in text: String,
        matchRange: Range<String.Index>,
        blockedPrev: Set<String>,
        blockedNext: Set<String>
    ) -> Bool {
        if let prev = adjacentWordBefore(matchRange.lowerBound, in: text),
           blockedPrev.contains(prev.lowercased()) {
            return true
        }
        if let next = adjacentWordAfter(matchRange.upperBound, in: text),
           blockedNext.contains(next.lowercased()) {
            return true
        }
        return false
    }

    private static func adjacentWordBefore(_ index: String.Index, in text: String) -> String? {
        var cursor = index
        while cursor > text.startIndex {
            let prev = text.index(before: cursor)
            if text[prev].isWhitespace {
                cursor = prev
            } else {
                break
            }
        }
        guard cursor > text.startIndex else { return nil }
        let endOfWord = cursor
        let stopPunctuation: Set<Character> = [".", "!", "?", ",", ";", ":", "،", "؛", "(", ")", "\"", "'", "-"]
        var startOfWord = cursor
        while startOfWord > text.startIndex {
            let prev = text.index(before: startOfWord)
            let ch = text[prev]
            if ch.isWhitespace || ch.isNewline || stopPunctuation.contains(ch) {
                break
            }
            startOfWord = prev
        }
        guard startOfWord < endOfWord else { return nil }
        return String(text[startOfWord..<endOfWord])
    }

    private static func adjacentWordAfter(_ index: String.Index, in text: String) -> String? {
        var cursor = index
        while cursor < text.endIndex && text[cursor].isWhitespace {
            cursor = text.index(after: cursor)
        }
        guard cursor < text.endIndex else { return nil }
        let stopPunctuation: Set<Character> = [".", "!", "?", ",", ";", ":", "،", "؛", "(", ")", "\"", "'", "-"]
        var endOfWord = cursor
        while endOfWord < text.endIndex {
            let ch = text[endOfWord]
            if ch.isWhitespace || ch.isNewline || stopPunctuation.contains(ch) {
                break
            }
            endOfWord = text.index(after: endOfWord)
        }
        guard cursor < endOfWord else { return nil }
        return String(text[cursor..<endOfWord])
    }

    private static func stripLeadingBoundaryPunctuation(_ s: String) -> String {
        var idx = s.startIndex
        let boundaryChars: Set<Character> = [",", ":", ";", "-", "،", "؛"]
        while idx < s.endIndex && (boundaryChars.contains(s[idx]) || s[idx].isWhitespace) {
            idx = s.index(after: idx)
        }
        return String(s[idx...])
    }

    private static func stripTrailingBoundaryPunctuation(_ s: String) -> String {
        var idx = s.endIndex
        let boundaryChars: Set<Character> = [",", ":", ";", "-", "،", "؛"]
        while idx > s.startIndex {
            let prev = s.index(before: idx)
            if boundaryChars.contains(s[prev]) || s[prev].isWhitespace {
                idx = prev
            } else {
                break
            }
        }
        return String(s[..<idx])
    }

    // MARK: - Conservative Smart Triggers

    private static let englishSmartWordTriggers: Set<String> = [
        "first", "second", "third", "fourth", "fifth",
        "firstly", "secondly", "thirdly",
        "things", "steps", "points", "items", "priorities", "agenda", "options",
        "bullet", "bullets", "bulleted", "numbered", "list",
        "paragraph", "paragraphs",
        "period", "colon",
    ]

    private static let nonTriggerPrevForFirst: Set<String> = [
        "at", "the", "my", "our", "his", "her", "its", "their", "your", "a", "very",
    ]

    private static let nonTriggerPrevForSecond: Set<String> = [
        "a", "one", "per", "every", "split", "the",
    ]

    private static let nonTriggerNextForSecond: Set<String> = [
        "half", "time", "quarter", "round", "floor", "hand",
    ]

    private static let nonTriggerPrevForThirdFourthFifth: Set<String> = [
        "a", "the", "one", "my", "our", "his", "her", "its", "their", "your", "every",
    ]

    private static let nonTriggerNextForHigherOrdinals: Set<String> = [
        "party", "time", "quarter", "floor", "hand", "half", "base", "world", "gear", "avenue", "round",
    ]

    private static let nonTriggerPrevForPeriod: Set<String> = [
        "grace", "time", "pay", "trial", "waiting", "test", "cooldown", "cooling",
    ]

    private static let nonTriggerNextForBullet: Set<String> = [
        "train", "trains", "proof", "hole", "holes",
    ]

    private static let nonTriggerPrevForBulletPoint: Set<String> = [
        "a", "an", "the", "this", "that", "one", "another", "some", "any", "no",
        "good", "great", "valid", "strong", "main", "key", "important",
        "single", "extra", "every", "each",
        "my", "your", "his", "her", "its", "our", "their",
    ]

    private static let nonTriggerPrevForParagraph: Set<String> = [
        "a", "an", "the", "this", "that", "my", "your", "his", "her", "its",
        "our", "their", "each", "every", "one", "first", "second", "third",
        "last", "real", "short", "long", "whole", "entire", "single",
        "following", "previous", "above", "below", "opening", "closing",
        "final", "next", "new",
    ]

    private static let nonTriggerNextForParagraph: Set<String> = [
        "of", "about", "in", "on", "is", "was", "are", "were", "has", "had",
        "explains", "describes", "shows", "starts", "ends", "contains",
    ]

    private static let persianParagraphTrigger = StructureTextTokenizer.normalizeToken("پاراگراف")
    private static let arabicParagraphTrigger = StructureTextTokenizer.normalizeToken("فقرة")

    private static let nonTriggerPrevForPersianParagraph: Set<String> = Set([
        "یک", "این", "آن", "هر",
    ].map(StructureTextTokenizer.normalizeToken))

    private static let nonTriggerNextForPersianParagraph: Set<String> = Set([
        "درباره", "از", "را",
    ].map(StructureTextTokenizer.normalizeToken))

    private static let nonTriggerPrevForArabicParagraph: Set<String> = Set([
        "هذه", "تلك", "كل", "اكتب", "أكتب",
    ].map(StructureTextTokenizer.normalizeToken))

    private static let nonTriggerNextForArabicParagraph: Set<String> = Set([
        "عن", "من", "في",
    ].map(StructureTextTokenizer.normalizeToken))

    private static let arabicPersianSmartWordTriggers: Set<String> = Set([
        "اول", "دوم", "سوم", "چهارم",
        "نکته", "نکات", "بولت", "موارد", "لیست", "پاراگراف",
        "أولاً", "اولا", "ثانياً", "ثانيا", "ثالثاً", "ثالثا",
        "ثلاث", "ثلاثة", "نقاط", "نقطة", "بنود", "قائمة", "فقرة",
    ].map(StructureTextTokenizer.normalizeToken))

    private static let sequentialEnumerationWords: Set<String> = Set([
        "next", "also", "another", "finally", "lastly", "additionally",
        "بعدی", "همچنین",
        "التالي", "أيضاً", "ايضا", "أخيراً", "اخيرا",
    ].map(StructureTextTokenizer.normalizeToken))

    private static let smartPhrasePatterns: [NSRegularExpression] = [
        #"\bnumber\s+(?:one|two|three|four|five|1|2|3|4|5)\b"#,
        #"\bstep\s+(?:one|two|three|four|five|1|2|3|4|5)\b"#,
        #"\bitem\s+(?:one|two|three|four|five|1|2|3|4|5)\b"#,
        #"\bmake\s+this\b"#,
        #"\bformat\s+as\b"#,
        #"\bturn\s+these\b"#,
        #"\b1[.)]\s+\S+.*\b2[.)]\s+\S+"#,
        #"\bone\b.{3,}\btwo\b.{3,}\bthree\b"#,
    ].compactMap { try? NSRegularExpression(pattern: $0, options: [.caseInsensitive, .dotMatchesLineSeparators]) }

    private static let persianArabicPhraseTriggers: [String] = [
        "سه تا",
        "چند تا",
    ]

    private static func matchesConservativeSmartTrigger(_ text: String) -> Bool {
        let lower = text.lowercased()
        let fullNSRange = NSRange(text.startIndex..., in: text)

        for regex in smartPhrasePatterns where regex.firstMatch(in: text, range: fullNSRange) != nil {
            return true
        }
        for phrase in persianArabicPhraseTriggers where lower.contains(phrase) {
            return true
        }

        // Multi-line or multi-semicolon structure
        let nonEmptyLines = text.split(separator: "\n")
            .map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        if nonEmptyLines.count >= 2 {
            return true
        }
        if text.filter({ $0 == ";" }).count >= 2 {
            return true
        }

        let tokens = StructureTextTokenizer.tokenizeWithContext(text)
        var sequentialCount = 0

        for (idx, token) in tokens.enumerated() {
            let word = token.normalized
            let prev = idx > 0 ? tokens[idx - 1].normalized : nil
            let next = idx + 1 < tokens.count ? tokens[idx + 1].normalized : nil

            if englishSmartWordTriggers.contains(word) {
                if word == "first", let prev, nonTriggerPrevForFirst.contains(prev) {
                    continue
                }
                if word == "second" {
                    if let prev, nonTriggerPrevForSecond.contains(prev) { continue }
                    if let next, nonTriggerNextForSecond.contains(next) { continue }
                }
                if word == "third" || word == "fourth" || word == "fifth" {
                    if let prev, nonTriggerPrevForThirdFourthFifth.contains(prev) { continue }
                    if let next, nonTriggerNextForHigherOrdinals.contains(next) { continue }
                }
                if word == "period", let prev, nonTriggerPrevForPeriod.contains(prev) {
                    continue
                }
                if word == "bullet" {
                    if let next, nonTriggerNextForBullet.contains(next) { continue }
                    if next == "point", let prev, nonTriggerPrevForBulletPoint.contains(prev) { continue }
                }
                if word == "paragraph" || word == "paragraphs" {
                    if let prev, nonTriggerPrevForParagraph.contains(prev) { continue }
                    if let next, nonTriggerNextForParagraph.contains(next) { continue }
                }
                return true
            }

            let matchedArabicPersianWord: String?
            if arabicPersianSmartWordTriggers.contains(word) {
                matchedArabicPersianWord = word
            } else if arabicPersianSmartWordTriggers.contains(token.lowercasedRaw) {
                matchedArabicPersianWord = token.lowercasedRaw
            } else if word.hasPrefix("و"),
                      arabicPersianSmartWordTriggers.contains(String(word.dropFirst())) {
                matchedArabicPersianWord = String(word.dropFirst())
            } else {
                matchedArabicPersianWord = nil
            }

            if let matchedWord = matchedArabicPersianWord {
                if matchedWord == persianParagraphTrigger {
                    if let prev, nonTriggerPrevForPersianParagraph.contains(prev) { continue }
                    if let next, nonTriggerNextForPersianParagraph.contains(next) { continue }
                }
                if matchedWord == arabicParagraphTrigger {
                    if let prev, nonTriggerPrevForArabicParagraph.contains(prev) { continue }
                    if let next, nonTriggerNextForArabicParagraph.contains(next) { continue }
                }
                return true
            }

            if sequentialEnumerationWords.contains(word) {
                sequentialCount += 1
                if sequentialCount >= 2 {
                    return true
                }
            }
        }

        return false
    }
}

/// Lossless verbatim coverage verifier for Stage-1 / Stage-0 non-prose plans.
public enum StructureLosslessGuard {
    private static let recognizedCueWords: Set<String> = {
        let rawWords = [
            // English cues (note: `"no"` is intentionally omitted from global cues and
            // handled only in anchored `"no wait"` or `"no <1..20>"` list-prefix frames)
            "first", "second", "third", "fourth", "fifth",
            "bullet", "point", "points", "next", "item", "items",
            "new", "line", "paragraph", "period", "comma", "colon",
            "number", "make", "this", "these", "that", "a", "an", "the",
            "into", "as", "format", "turn", "list", "numbered", "bulleted",
            "bullets", "actually", "wait", "and", "then", "uh", "um",
            "so", "okay",
            // Persian cues
            "اول", "دوم", "سوم", "چهارم", "خط", "پاراگراف", "جدید",
            "نکته", "بولت", "بعدی",
            // Arabic cues (both vocalized and diacritic-folded forms)
            "أولاً", "ثانياً", "ثالثاً", "أولا", "ثانيا", "ثالثا",
            "سطر", "فقرة", "جديد", "جديدة", "نقطة",
        ]
        return Set(rawWords.map(StructureTextTokenizer.normalizeToken))
    }()

    private static let cueDigitPreceders: Set<String> = Set([
        "number", "bullet", "item", "step", "point", "no",
        "شماره", "بولت", "نکته", "رقم", "نقطة",
    ].map(StructureTextTokenizer.normalizeToken))

    private static let blockedPrecederAncestors: Set<String> = Set([
        "order", "pr", "issue", "ticket", "room", "version", "page",
        "port", "tracking", "serial", "account", "invoice", "case",
        "phone", "model", "reference", "ref", "id",
    ])

    private static let blockedListDelimiterPredecessors: Set<String> = Set([
        "or", "of", "at", "to", "in", "on", "for", "by", "from", "with",
        "as", "is", "was", "are", "were", "equals", "take", "part",
        "chapter", "phase", "version", "page", "figure", "table",
        "section", "level", "tier",
    ])

    private static let spokenCueNumbers: Set<String> = [
        "one", "two", "three", "four", "five",
    ]

    public static func verify(raw: String, plan: StructuredUtterancePlan) -> Bool {
        if plan.kind == .prose {
            return true
        }

        let nonEmptyItems = plan.items
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        guard nonEmptyItems.count >= 2 else {
            return false
        }

        let rawTokens = StructureTextTokenizer.tokenizeWithContext(raw)
        guard !rawTokens.isEmpty else {
            return false
        }

        var planSegments: [String] = []
        if let lead = plan.lead?.trimmingCharacters(in: .whitespacesAndNewlines), !lead.isEmpty {
            planSegments.append(lead)
        }
        planSegments.append(contentsOf: nonEmptyItems)
        if let tail = plan.tail?.trimmingCharacters(in: .whitespacesAndNewlines), !tail.isEmpty {
            planSegments.append(tail)
        }

        let planTokens = planSegments.flatMap { StructureTextTokenizer.tokenizeWithContext($0) }
        guard !planTokens.isEmpty else {
            return false
        }

        // 1. Ordered verbatim token preservation (zero hallucinated novel tokens).
        var rawIdx = 0
        var matchedRawIndices = Set<Int>()
        for planToken in planTokens {
            var found = false
            while rawIdx < rawTokens.count {
                if rawTokens[rawIdx].normalized == planToken.normalized {
                    matchedRawIndices.insert(rawIdx)
                    rawIdx += 1
                    found = true
                    break
                }
                rawIdx += 1
            }
            if !found {
                return false
            }
        }

        // Precompute cue-digit indices once so multi-item list continuations
        // (e.g. "1. ... 2. ...") are tracked cleanly across tokens.
        var cueDigitIndices = Set<Int>()
        for idx in rawTokens.indices where isExplicitListCueDigit(
            at: idx,
            in: rawTokens,
            priorCueDigits: cueDigitIndices
        ) {
            cueDigitIndices.insert(idx)
        }

        // 2. 100% digit-sequence preservation (excluding stripped explicit list cue digits).
        var requiredDigitSequences: [String] = []
        for (idx, token) in rawTokens.enumerated() where !cueDigitIndices.contains(idx) {
            requiredDigitSequences.append(contentsOf: token.digitSequences)
        }

        let planDigitSequences = planTokens.flatMap(\.digitSequences)
        if !requiredDigitSequences.isEmpty {
            var planDigitIdx = 0
            for reqDigits in requiredDigitSequences {
                var matchedDigits = false
                while planDigitIdx < planDigitSequences.count {
                    if planDigitSequences[planDigitIdx] == reqDigits {
                        planDigitIdx += 1
                        matchedDigits = true
                        break
                    }
                    planDigitIdx += 1
                }
                if !matchedDigits {
                    return false
                }
            }
        }

        // 3. Dropped token check: every dropped token is either a recognized structural cue
        //    OR total non-cue content coverage >= 95%.
        let openingDirectiveTokenCount = openingBulletDirectiveTokenCount(in: raw)
        var nonCueTotal = 0
        var nonCueDropped = 0
        for (idx, token) in rawTokens.enumerated() {
            let isCue = idx < openingDirectiveTokenCount
                || recognizedCueWords.contains(token.normalized)
                || cueDigitIndices.contains(idx)
                || isExplicitCueSpokenNumber(at: idx, in: rawTokens)
                || isAnchoredNoCue(at: idx, in: rawTokens, cueDigitIndices: cueDigitIndices)
                || isAnchoredRealParagraphCue(at: idx, in: rawTokens)
            guard !isCue else { continue }
            nonCueTotal += 1
            if !matchedRawIndices.contains(idx) {
                nonCueDropped += 1
            }
        }

        if nonCueDropped == 0 {
            return true
        }
        guard nonCueTotal > 0 else {
            return false
        }
        let kept = nonCueTotal - nonCueDropped
        let coverage = Double(kept) / Double(nonCueTotal)
        return coverage >= 0.95
    }

    private static func isExplicitListCueDigit(
        at index: Int,
        in tokens: [StructureTextTokenizer.Token],
        priorCueDigits: Set<Int>
    ) -> Bool {
        let token = tokens[index]
        guard token.isPureDigits,
              token.normalized.count <= 2,
              let value = Int(token.normalized),
              (1...20).contains(value)
        else {
            return false
        }

        // Preceded by an explicit cue prefix ("number 1", "bullet 2", "item 3", ...)
        if index > 0 && cueDigitPreceders.contains(tokens[index - 1].normalized) {
            let preceder = tokens[index - 1]
            if index >= 2 && blockedPrecederAncestors.contains(tokens[index - 2].normalized) {
                return false
            }
            let hasPrecedingCueContext = preceder.startsAtClauseBoundary
                || (index >= 2 && (recognizedCueWords.contains(tokens[index - 2].normalized)
                    || priorCueDigits.contains(index - 2)
                    || !priorCueDigits.isEmpty))
            if hasPrecedingCueContext && !preceder.hasPrecedingOpeningParen {
                return true
            }
        }

        // Trailing list delimiter ("1.", "2)", "1:") at utterance/clause boundary
        // (never at end of input, never inside parens like "(or 2).", never after payload prepositions)
        if token.hasTrailingListDelimiter,
           index < tokens.count - 1,
           !token.hasPrecedingOpeningParen {
            if token.startsAtClauseBoundary {
                return true
            }
            if index > 0 {
                let prevNormalized = tokens[index - 1].normalized
                let isSequentialContinuation = priorCueDigits.max()
                    .flatMap { Int(tokens[$0].normalized) }
                    .map { value == $0 + 1 } ?? false
                let hasListContext = isSequentialContinuation || recognizedCueWords.contains(prevNormalized)
                if !blockedListDelimiterPredecessors.contains(prevNormalized) && hasListContext {
                    return true
                }
            }
        }

        return false
    }

    private static func isExplicitCueSpokenNumber(
        at index: Int,
        in tokens: [StructureTextTokenizer.Token]
    ) -> Bool {
        let token = tokens[index]
        guard spokenCueNumbers.contains(token.normalized), index > 0 else {
            return false
        }
        return cueDigitPreceders.contains(tokens[index - 1].normalized)
    }

    private static func isAnchoredNoCue(
        at index: Int,
        in tokens: [StructureTextTokenizer.Token],
        cueDigitIndices: Set<Int>
    ) -> Bool {
        guard tokens[index].normalized == "no", index + 1 < tokens.count else {
            return false
        }
        if tokens[index + 1].normalized == "wait" {
            return true
        }
        return cueDigitIndices.contains(index + 1)
    }

    private static func isAnchoredRealParagraphCue(
        at index: Int,
        in tokens: [StructureTextTokenizer.Token]
    ) -> Bool {
        let token = tokens[index]
        guard token.normalized == "real",
              token.startsAtSentenceBoundary,
              index + 1 < tokens.count
        else {
            return false
        }
        let nextToken = tokens[index + 1]
        return nextToken.normalized == "paragraph" && nextToken.hasTrailingCuePunctuation
    }

    private static func openingBulletDirectiveTokenCount(in raw: String) -> Int {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              let regex = Stage0StructureGate.openingBulletDirectiveRegex
        else {
            return 0
        }
        let nsRange = NSRange(trimmed.startIndex..., in: trimmed)
        guard let match = regex.firstMatch(in: trimmed, range: nsRange),
              let matchRange = Range(match.range, in: trimmed)
        else {
            return 0
        }
        return StructureTextTokenizer.tokenizeWithContext(String(trimmed[matchRange])).count
    }
}

/// Frozen L0 deterministic whole-sentence spoken punctuation rule (0 ms CPU-only).
///
/// Matches ONLY an entire standalone Parakeet sentence preceded by sentence-ending
/// punctuation (`[.!?]` + horizontal whitespace or single newline) and terminated by `.`
/// (followed by whitespace or end-of-string):
/// - `Exclamation point.` / `Exclamation mark.` -> replaces preceding `.` with `!`
/// - `Question mark.` -> replaces preceding `.` with `?`
/// - `Period.` -> keeps preceding punctuation and removes the standalone cue sentence
///
/// Skips `"terminal"` scenario, ellipses (`...`), blank-line paragraph breaks (`\n\n`),
/// and never fires on literal mid-sentence phrases.
public enum StandaloneSpokenPunctuation {
    private static let standaloneCueRegex = try? NSRegularExpression(
        pattern: #"((?<!\.)\.|[!?])(?:[ \t]+|[ \t]*\r?\n[ \t]*)(exclamation\s+(?:point|mark)|question\s+mark|period)\.(?=\s|$)"#,
        options: [.caseInsensitive]
    )

    public static func apply(to text: String, scenario: String) -> String {
        let normalizedScenario = scenario
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        guard normalizedScenario != "terminal", !text.isEmpty, let regex = standaloneCueRegex else {
            return text
        }

        var current = text
        while true {
            let fullRange = NSRange(current.startIndex..., in: current)
            let matches = regex.matches(in: current, range: fullRange)
            guard !matches.isEmpty else { break }

            var updated = current
            for match in matches.reversed() {
                guard let wholeRange = Range(match.range, in: updated),
                      let punctRange = Range(match.range(at: 1), in: updated),
                      let cueRange = Range(match.range(at: 2), in: updated)
                else {
                    continue
                }
                let precedingPunct = String(updated[punctRange])
                let cueLower = updated[cueRange].lowercased()
                let replacementPunct: String
                if cueLower.hasPrefix("exclamation") {
                    replacementPunct = (precedingPunct == ".") ? "!" : precedingPunct
                } else if cueLower.hasPrefix("question") {
                    replacementPunct = (precedingPunct == ".") ? "?" : precedingPunct
                } else {
                    replacementPunct = precedingPunct
                }
                updated.replaceSubrange(wholeRange, with: replacementPunct)
            }

            if updated == current {
                break
            }
            current = updated
        }

        return current
    }
}

/// Pure-Swift Stage-3 structured formatter.
public enum StructuredFormatRenderer {
    private static let leadingMarkerRegex = try? NSRegularExpression(
        pattern: #"^(?:(?:[-*•]\s+)|(?:\d+[.)]\s+))+"#,
        options: []
    )

    // swiftlint:disable:next function_parameter_count
    public static func render(
        plan: StructuredUtterancePlan,
        polishedLead: String?,
        polishedItems: [String],
        polishedTail: String?,
        scenario: String,
        bulletStyle: BulletStyle
    ) -> String {
        let normalizedScenario = scenario
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased()
        let lead = normalizedSegment(polishedLead)
        let tail = normalizedSegment(polishedTail)
        let items = polishedItems.compactMap(normalizedSegment)

        if normalizedScenario == "terminal" {
            return flattenToSingleLine(lead: lead, items: items, tail: tail)
        }

        if plan.kind == .prose {
            return flattenToSingleLine(lead: lead, items: items, tail: tail)
        }

        let body: String
        switch plan.kind {
        case .prose:
            return flattenToSingleLine(lead: lead, items: items, tail: tail)
        case .bullet:
            let prefix = bulletPrefix(scenario: normalizedScenario, bulletStyle: bulletStyle)
            body = items
                .map { prefix + stripLeadingListPrefix($0) }
                .joined(separator: "\n")
        case .numbered:
            body = items.enumerated()
                .map { idx, item in "\(idx + 1). " + stripLeadingListPrefix(item) }
                .joined(separator: "\n")
        case .paragraphs:
            body = items.joined(separator: "\n\n")
        }

        var output = ""
        if let lead {
            if body.isEmpty {
                output = lead
            } else {
                output = "\(lead)\n\(body)"
            }
        } else {
            output = body
        }

        if let tail {
            if output.isEmpty {
                output = tail
            } else {
                output += "\n\n\(tail)"
            }
        }
        return output
    }

    private static func bulletPrefix(scenario: String, bulletStyle: BulletStyle) -> String {
        switch bulletStyle {
        case .markdown:
            return "- "
        case .bullet:
            return "\u{2022} "
        case .auto:
            if scenario == "email" || scenario == "prose" {
                return "\u{2022} "
            }
            return "- "
        }
    }

    private static func stripLeadingListPrefix(_ item: String) -> String {
        guard let regex = leadingMarkerRegex else { return item }
        let range = NSRange(item.startIndex..., in: item)
        let stripped = regex.stringByReplacingMatches(in: item, range: range, withTemplate: "")
        return stripped.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func flattenToSingleLine(
        lead: String?,
        items: [String],
        tail: String?
    ) -> String {
        var parts: [String] = []
        if let lead { parts.append(lead) }
        parts.append(contentsOf: items)
        if let tail { parts.append(tail) }
        return parts
            .map {
                $0.components(separatedBy: .whitespacesAndNewlines)
                    .filter { !$0.isEmpty }
                    .joined(separator: " ")
            }
            .filter { !$0.isEmpty }
            .joined(separator: " ")
    }

    private static func normalizedSegment(_ raw: String?) -> String? {
        guard let raw else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        return trimmed.isEmpty ? nil : trimmed
    }
}

/// Shared Unicode-aware tokenizer for Stage-0 and `StructureLosslessGuard`.
enum StructureTextTokenizer {
    struct Token {
        let lowercasedRaw: String
        let normalized: String
        let digitSequences: [String]
        let isPureDigits: Bool
        let hasTrailingListDelimiter: Bool
        let hasTrailingCuePunctuation: Bool
        let startsAtClauseBoundary: Bool
        let startsAtSentenceBoundary: Bool
        let hasPrecedingOpeningParen: Bool
    }

    private struct BoundaryBeforeContext {
        let startsClause: Bool
        let startsSentence: Bool
        let hasOpenParen: Bool
    }

    private static let tokenRegex = try? NSRegularExpression(
        pattern: #"[\p{L}\p{M}\p{N}\u200C\u200D]+(?:['’.\-][\p{L}\p{M}\p{N}\u200C\u200D]+)*"#,
        options: []
    )
    private static let clauseBoundaryChars: Set<Character> = [
        "\n", "\r", ".", "!", "?", ",", ";", ":", "،", "؛",
    ]
    private static let sentenceBoundaryChars: Set<Character> = [
        ".", "!", "?",
    ]
    private static let cuePunctuationChars: Set<Character> = [
        ".", "!", "?", ",", ":", ";", "-",
    ]

    static func tokenizeWithContext(_ text: String) -> [Token] {
        guard let tokenRegex else { return [] }
        let fullRange = NSRange(text.startIndex..., in: text)
        let matches = tokenRegex.matches(in: text, range: fullRange)

        return matches.compactMap { match -> Token? in
            guard let range = Range(match.range, in: text) else { return nil }
            let rawToken = String(text[range])
            let lower = rawToken.lowercased()
            let normalized = normalizeToken(rawToken)
            guard !normalized.isEmpty else { return nil }

            let digits = extractDigitSequences(from: normalized)
            let isPureDigits = !normalized.isEmpty && normalized.unicodeScalars.allSatisfy {
                CharacterSet.decimalDigits.contains($0)
            }

            var hasDelimiter = false
            var hasCuePunctuation = false
            if range.upperBound < text.endIndex {
                let nextChar = text[range.upperBound]
                if nextChar == "." || nextChar == ")" || nextChar == ":" {
                    hasDelimiter = true
                }
                if cuePunctuationChars.contains(nextChar) {
                    hasCuePunctuation = true
                }
            }

            let boundary = inspectBoundaryBefore(range.lowerBound, in: text)

            return Token(
                lowercasedRaw: lower,
                normalized: normalized,
                digitSequences: digits,
                isPureDigits: isPureDigits,
                hasTrailingListDelimiter: hasDelimiter,
                hasTrailingCuePunctuation: hasCuePunctuation,
                startsAtClauseBoundary: boundary.startsClause,
                startsAtSentenceBoundary: boundary.startsSentence,
                hasPrecedingOpeningParen: boundary.hasOpenParen
            )
        }
    }

    private static func inspectBoundaryBefore(
        _ index: String.Index,
        in text: String
    ) -> BoundaryBeforeContext {
        var cursor = index
        var sawOpenParen = false
        var sawNewline = false
        while cursor > text.startIndex {
            let prev = text.index(before: cursor)
            let ch = text[prev]
            if ch == "(" {
                sawOpenParen = true
                cursor = prev
                continue
            }
            if ch.isNewline {
                sawNewline = true
                cursor = prev
                continue
            }
            if ch == " " || ch == "\t" {
                cursor = prev
                continue
            }
            if clauseBoundaryChars.contains(ch) {
                return BoundaryBeforeContext(
                    startsClause: true,
                    startsSentence: sentenceBoundaryChars.contains(ch),
                    hasOpenParen: sawOpenParen
                )
            }
            return BoundaryBeforeContext(
                startsClause: sawNewline,
                startsSentence: false,
                hasOpenParen: sawOpenParen
            )
        }
        return BoundaryBeforeContext(
            startsClause: true,
            startsSentence: true,
            hasOpenParen: sawOpenParen
        )
    }

    static func normalizeToken(_ token: String) -> String {
        var result = String.UnicodeScalarView()
        for scalar in token.lowercased().unicodeScalars {
            // Strip combining marks (Arabic tashkeel / tanwin such as U+064B..U+065F)
            // and zero-width non-joiner / joiner (U+200C / U+200D) so Persian words
            // like "می‌خواهم" match consistently across ZWNJ normalization.
            if scalar.properties.generalCategory == .nonspacingMark
                || scalar.value == 0x200C
                || scalar.value == 0x200D {
                continue
            }
            switch scalar.value {
            case 0x064A: // ي -> ی
                result.append(UnicodeScalar(0x06CC)!)
            case 0x0643: // ك -> ک
                result.append(UnicodeScalar(0x06A9)!)
            case 0x0660...0x0669: // Arabic-Indic digits ٠-٩ -> ASCII 0-9
                result.append(UnicodeScalar(0x0030 + (scalar.value - 0x0660))!)
            case 0x06F0...0x06F9: // Extended Arabic-Indic / Persian digits ۰-۹ -> ASCII 0-9
                result.append(UnicodeScalar(0x0030 + (scalar.value - 0x06F0))!)
            default:
                result.append(scalar)
            }
        }
        return String(result)
    }

    private static func extractDigitSequences(from normalizedToken: String) -> [String] {
        var sequences: [String] = []
        var current = ""
        for scalar in normalizedToken.unicodeScalars {
            if CharacterSet.decimalDigits.contains(scalar) {
                current.unicodeScalars.append(scalar)
            } else if !current.isEmpty {
                sequences.append(current)
                current = ""
            }
        }
        if !current.isEmpty {
            sequences.append(current)
        }
        return sequences
    }
}
