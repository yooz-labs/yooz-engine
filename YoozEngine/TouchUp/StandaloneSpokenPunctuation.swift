// StandaloneSpokenPunctuation.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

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
