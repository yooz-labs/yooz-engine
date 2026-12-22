// StructureLosslessGuard.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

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
