// Stage0StructureGate.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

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
