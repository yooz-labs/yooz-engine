// StructureTextTokenizer.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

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
