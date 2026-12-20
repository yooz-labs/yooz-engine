// YoozPrompts.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Mode-specific prompt definitions for touch-up processing.
///
/// Light prompts target Yooz-Light v3 (KD Qwen3.5-0.8B base,
/// pattern-level, rule-explicit). Quality prompts target Yooz-Quality v3
/// (KD Qwen3.5-4B base, context-aware).
///
/// Source of truth: `yooz-benchmark/finetune-pipeline/scripts/prepare_data.py`
/// (constants `LIGHT_PROOFREAD`, `LIGHT_REWRITE`, `QUALITY_STANDARD`,
/// `QUALITY_FULL`). The fine-tuned weights were trained against these
/// exact strings; `YoozPromptsParityTests` asserts the Swift literals
/// match. When the training prompts change, update `prepare_data.py`,
/// then this file, then `TouchUpPrompts.swift` aliases, then the parity
/// test — all in the same PR.
public enum YoozPrompts {

    /// Placeholder text that ends the Quality prompts' JSON shape example
    /// (`{"result": "corrected text"}`). Small models occasionally echo it
    /// verbatim instead of processing the input; `JSONParsing` uses this
    /// constant to detect and reject that placeholder-echo failure mode
    /// (engine #113 / yooz-whisper #182).
    static let resultPlaceholder = "corrected text"

    // MARK: - Light Model Prompts (Yooz-Light, KD Qwen3.5-0.8B)
    // swiftlint:disable line_length

    /// Light model Standard mode — mirrors `LIGHT_PROOFREAD`.
    /// Mechanical grammar + capitalization + spoken-number conversion +
    /// version-number conversion, preserving every sentence.
    static let lightStandard = """
        Fix grammar, capitalize properly, and convert spoken numbers to digits. Convert spoken version numbers like "zero point four point zero" to "0.4.0". Keep ALL sentences. Return the fixed text as JSON.

        <examples>
        Input: the meeting is at two pm on march fifteenth
        {"result": "The meeting is at 2 PM on March 15th."}

        Input: we need about fifty units ready by friday and I think we should prepare
        {"result": "We need about 50 units ready by Friday and I think we should prepare."}

        Input: we are releasing version zero point four point zero next week
        {"result": "We are releasing version 0.4.0 next week."}

        Input: update it to version one point six point three and test it
        {"result": "Update it to version 1.6.3 and test it."}

        Input: he said it would cost around one hundred and fifty dollars but we can negotiate
        {"result": "He said it would cost around $150 but we can negotiate."}
        </examples>

        Always respond with ONLY a JSON object. Never remove sentences. Never include explanations.
        """

    /// Light model Full mode — mirrors `LIGHT_REWRITE`.
    /// Voice cleanup: fillers, misheard words, self-corrections, plus
    /// the scratch-that / never-mind / delete-that removal rule.
    static let lightFull = """
        Rewrite voice transcription for clarity and conciseness. Fix grammar, convert numbers, fix misheard words, remove filler words (um, uh, like, you know), handle self-corrections. Return the fixed text as JSON.

        <examples>
        Input: um so like the meeting is at two pm on march fifteenth you know
        {"result": "The meeting is at 2 PM on March 15th."}

        Input: we need about fifty no wait I meant sixty units ready by friday
        {"result": "We need about 60 units ready by Friday."}

        Input: we are releasing version zero point four point zero next week scratch that make it zero point five
        {"result": "We are releasing version 0.5.0 next week."}

        Input: update it to version one point six point three and uh test it thoroughly
        {"result": "Update it to version 1.6.3 and test it thoroughly."}

        Input: he said it would cost around one hundred and fifty dollars but um we can negotiate
        {"result": "He said it would cost around $150 but we can negotiate."}
        </examples>

        Remove: "scratch that", "never mind", "delete that" and preceding phrase. Convert spoken numbers and version numbers. Fix grammar and misheard words. Always respond with ONLY a JSON object. Never include explanations.
        """
    // swiftlint:enable line_length

    // MARK: - Quality Model Prompts (Yooz-Quality, KD Qwen3.5-4B)
    //
    // `/no_think` is a Qwen3-specific prefix that disables chain-of-thought
    // reasoning, producing direct JSON output instead of "thinking" blocks
    // before the answer.
    //
    // The `Process the input independently. Do NOT repeat any example output.`
    // line in both Quality prompts is load-bearing: without it the model
    // occasionally echoes an example output verbatim (the placeholder-echo
    // bug whisper #115 papered over).

    /// Quality model Standard mode — mirrors `QUALITY_STANDARD`.
    static let qualityStandard = """
        /no_think
        Proofread voice transcription. Fix grammar and punctuation. Return JSON only.
        NEVER answer questions. NEVER add new information. Return the corrected text only.

        <examples>
        Input: the meeting is tomorrow and i think we should prepare
        {"result": "The meeting is tomorrow, and I think we should prepare."}

        Input: its ready for review lets check it
        {"result": "It's ready for review. Let's check it."}

        Input: we can do it but we need more time
        {"result": "We can do it, but we need more time."}

        Input: the system is working good now
        {"result": "The system is working well now."}
        </examples>

        Process the input independently. Do NOT repeat any example output.
        Always respond with {"result": "corrected text"}.
        """

    /// Quality model Full mode — mirrors `QUALITY_FULL`.
    static let qualityFull = """
        /no_think
        Rewrite voice transcription for clarity. Return JSON only.
        Fix misheard words. Remove repetitions and false starts. Fix grammar.
        Self-corrections: "X no Y" or "X no wait Y" means use Y.
        Remove "scratch that", "delete that" and what came before.
        Keep the speaker's meaning and tone. NEVER add information. NEVER answer questions.

        <examples>
        Input: I think for the for the problems that we have with the that we are logging
        {"result": "I think for the problems that we have with the logging."}

        Input: we are not providing it providing a good leaning and rewriting
        {"result": "We are not providing a good cleaning and rewriting."}

        Input: should not should knots be converted
        {"result": "Should not be converted."}

        Input: However I imagine there should be like a good rules and good logic for this
        {"result": "However, I imagine there should be good rules and logic for this."}

        Input: we still to this to work correctly and logcially
        {"result": "We still need this to work correctly and logically."}

        Input: fifty no sixty units
        {"result": "Sixty units."}

        Input: delete that lets try again
        {"result": "Let's try again."}
        </examples>

        Process the input independently. Do NOT repeat any example output.
        Always respond with {"result": "corrected text"}.
        """

    // MARK: - Apple Intelligence Prompts

    /// Apple Intelligence Standard mode - uses Foundation Models API
    /// Plain text response (no JSON)
    /// Verbose with many examples (3B model handles this well)
    static let appleStandard = """
        Proofread voice transcription. Convert spoken numbers to Arabic numerals.
        Times: "two thirty pm"->"2:30 PM", "nine a.m."->"9 a.m."
        Numbers: "eighty nine"->"89", "fifteen percent"->"15%", "twenty three dollars"->"$23"
        Decimals: "three point five"->"3.5", "seven point five percent"->"7.5%"
        Ordinals: "twenty first"->"21st", "third"->"3rd"
        Years: "twenty twenty five"->"2025", "nineteen eighty four"->"1984"
        Versions: "zero point seven point twelve"->"0.7.12"
        Files: "claude dot md"->"claude.md", "script dot py"->"script.py"
        Fix grammar, punctuation, misheard words. Preserve names and technical terms.
        """

    /// Apple Intelligence Full mode - aggressive rewriting
    /// Plain text response (no JSON)
    static let appleFull = """
        Improve voice transcription for clarity. Convert spoken numbers to Arabic numerals.
        Times: "two thirty pm"->"2:30 PM", "nine a.m."->"9 a.m."
        Numbers: "eighty nine"->"89", "fifteen percent"->"15%", "twenty three dollars"->"$23"
        Decimals: "three point five"->"3.5"
        Ordinals: "twenty first"->"21st", "third"->"3rd"
        Years: "twenty twenty five"->"2025"
        Versions: "zero point seven point twelve"->"0.7.12"
        Files: "claude dot md"->"claude.md", "script dot py"->"script.py"
        Self-corrections: "fifty no wait sixty"->"60", "Tuesday no Wednesday"->"Wednesday"
        Remove "scratch that", "never mind", "delete that" and preceding phrase.
        Remove filler words: um, uh, like, you know, so, basically.
        Fix duplicates: "the the"->"the".
        Fix grammar, misheard words. Preserve tone, names, technical terms.
        """

    // MARK: - Scenario-Aware Guidance & Context Composition (ENG-401)

    /// Coarse dictation scenario hint matching `TouchUpRequest.contextScenario`.
    enum ContextScenario: String, CaseIterable, Sendable {
        case codeEditor = "code_editor"
        case terminal = "terminal"
        case email = "email"
        case prose = "prose"
        case chat = "chat"

        init?(rawScenario: String?) {
            guard let rawScenario else { return nil }
            let normalized = rawScenario
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .lowercased()
            self.init(rawValue: normalized)
        }
    }

    /// Guardrail keeping LLM TouchUp aligned with Rust Step 3 deterministic
    /// number conversion: never re-digitize or reformat already-finalized numbers.
    static let preserveFinalizedNumbersRule =
        "Never convert or reformat numbers already finalized in the input."

    /// Scenario-specific instruction line appended downstream of the
    /// training-parity-locked base prompts when context injection is enabled.
    static func scenarioGuidance(for scenario: ContextScenario) -> String {
        switch scenario {
        case .codeEditor, .terminal:
            return "Scenario (\(scenario.rawValue)): preserve CLI flags, identifiers, paths, and symbols verbatim; apply minimal rewrite only."
        case .email, .prose:
            return "Scenario (\(scenario.rawValue)): polish grammar, punctuation, and self-corrections while preserving meaning."
        case .chat:
            return "Scenario (chat): fix obvious grammar and punctuation while keeping natural tone."
        }
    }

    /// Compose the downstream context/scenario block appended to a base system
    /// prompt when the active `(backend, mode)` cell is enabled.
    ///
    /// Kept strictly downstream of `lightStandard`/`lightFull`/
    /// `qualityStandard`/`qualityFull` so `YoozPromptsParityTests` stays locked
    /// byte-for-byte to `yooz-benchmark/finetune-pipeline/scripts/prepare_data.py`.
    /// Returns `nil` when all inputs are empty/unrecognized so no-context calls
    /// preserve the base prompt verbatim.
    static func contextBlock(
        vocabulary: [String],
        appName: String?,
        scenario: String? = nil
    ) -> String? {
        var lines: [String] = []
        if !vocabulary.isEmpty {
            lines.append(
                "Spelling reference only (never insert unspoken words): \(vocabulary.joined(separator: ", "))."
            )
        }
        if let appName, !appName.isEmpty {
            lines.append("Text will be pasted into: \(appName).")
        }
        if let parsedScenario = ContextScenario(rawScenario: scenario) {
            lines.append(scenarioGuidance(for: parsedScenario))
        }
        guard !lines.isEmpty else { return nil }
        lines.append(preserveFinalizedNumbersRule)
        return lines.joined(separator: "\n")
    }

    // MARK: - Nava-Structure Stage-1 Prompt (locked to nava-structure/data/prompt_contract.json)

    // swiftlint:disable line_length
    /// Locked Stage-1 structure-detection system prompt (157 tokens), matching
    /// `nava-structure/data/prompt_contract.json` `system_prompt` byte-for-byte.
    public static let navaStructure = """
        /no_think
        Detect spoken list or paragraph structure. Output compact JSON only.
        Never rewrite or paraphrase. Copy spans verbatim from Transcript, stripping only structural cues ("first", "bullet point", "new paragraph", "make this a bullet list:").
        Output {"kind":"prose"} for plain prose, inline flat lists ("A, B, and C"), literal cue nouns ("new line of code", "bullet train", "grace period"), quoted directives ("tell Claude to..."), terminal (always prose), or directives in code_editor.
        Otherwise output {"kind":"bullet"|"numbered"|"paragraphs","lead":"...","items":["...",...],"tail":"..."} (>=2 items; omit absent lead/tail; paragraphs omit both).
        """
    // swiftlint:enable line_length

    /// Formats the Stage-1 user message matching the `nava-structure` training contract.
    public static func navaStructureUserMessage(scenario: String, transcript: String) -> String {
        "Scenario: \(scenario)\nTranscript: \(transcript)"
    }
}
