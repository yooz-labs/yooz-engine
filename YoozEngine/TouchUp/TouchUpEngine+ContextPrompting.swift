// TouchUpEngine+ContextPrompting.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import os.log

extension TouchUpEngine {
    // MARK: - Prompt Selection

    /// Resolve the context-matrix backend column from the model that actually
    /// executes `proofreadPrompt` and the prompt tier selected for `mode`
    /// (ENG-401 R1 S1, yooz-engine#335).
    ///
    /// Invariant: `process(...)` routes replacement-free requests to the Light
    /// model (`lightModel` slot) even when Quality weights are resident
    /// (`qualityAvailable == true`). Thus, a replacement-free `.standard` call
    /// selects `YoozPrompts.qualityStandard` via `selectPrompt(for:qualityAvailable:)`
    /// yet executes on `light`, so `contextBackend(for: .standard, usesQualityModel: false)`
    /// resolves `.light` (gated by `light/standard`). When replacements are
    /// present and Quality is loaded (`usesQualityModel == true`), Quality runs
    /// `TouchUpPrompts.validateAndProofread` and `.standard`/`.full` resolve `.quality`.
    /// Consequently `light/standard` and `quality/standard` must stay aligned in
    /// `EngineConfig.defaultTouchUpContextMatrix` unless that routing changes.
    static func contextBackend(
        for mode: TouchUpMode,
        usesQualityModel: Bool
    ) -> EngineConfig.TouchUpContextBackend {
        guard usesQualityModel, mode != .light else { return .light }
        return .quality
    }

    /// Compose the Apple Intelligence (Foundation Models) system prompt for
    /// `mode`, applying the `.apple` per-cell context gate and vocabulary cap.
    /// Returns `nil` for `.off` (regex-only path).
    static func foundationModelsSystemPrompt(
        for mode: TouchUpMode,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil
    ) -> String? {
        let basePrompt: String
        switch mode {
        case .off:
            return nil
        case .light, .standard:
            basePrompt = YoozPrompts.appleStandard
        case .full:
            basePrompt = YoozPrompts.appleFull
        }

        return Self.withContext(
            prompt: basePrompt,
            backend: .apple,
            mode: mode,
            vocabulary: Self.cappedContextVocabulary(contextVocabulary),
            appName: contextAppName,
            scenario: contextScenario
        )
    }

    /// Pure system-prompt composer shared by `process`, `processWithActiveModel`,
    /// and `prewarmPrefix` so prompt text and SHA-256 hash never diverge.
    static func composeMLXProofreadSystemPrompt(
        mode: TouchUpMode,
        qualityPromptSelected: Bool,
        contextBackend: EngineConfig.TouchUpContextBackend,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil
    ) -> String? {
        guard mode != .off else { return nil }
        let base = selectBasePrompt(for: mode, qualityAvailable: qualityPromptSelected)
        return Self.withContext(
            prompt: base,
            backend: contextBackend,
            mode: mode,
            vocabulary: Self.cappedContextVocabulary(contextVocabulary),
            appName: contextAppName,
            scenario: contextScenario
        )
    }

    /// Compose the exact proofreading system prompt that `processWithActiveModel`
    /// uses for the active TouchUp selection, mode, and sanitized context.
    public func composeProofreadSystemPrompt(
        mode: TouchUpMode,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil
    ) async -> String? {
        guard mode != .off else { return nil }
        await restorePersistedSelectionIfNeeded()
        switch await activeModel {
        case .foundationModels:
            return Self.foundationModelsSystemPrompt(
                for: mode,
                contextVocabulary: contextVocabulary,
                contextAppName: contextAppName,
                contextScenario: contextScenario
            )
        case .yoozLight:
            let qualityAvailable = await isQualityModelLoaded
            return Self.composeMLXProofreadSystemPrompt(
                mode: mode,
                qualityPromptSelected: qualityAvailable,
                contextBackend: Self.contextBackend(for: mode, usesQualityModel: false),
                contextVocabulary: contextVocabulary,
                contextAppName: contextAppName,
                contextScenario: contextScenario
            )
        case .yoozQuality:
            return Self.composeMLXProofreadSystemPrompt(
                mode: mode,
                qualityPromptSelected: true,
                contextBackend: Self.contextBackend(for: mode, usesQualityModel: true),
                contextVocabulary: contextVocabulary,
                contextAppName: contextAppName,
                contextScenario: contextScenario
            )
        }
    }

    /// Select the appropriate proofread prompt based on mode and model availability.
    ///
    /// Note on `process(...)` vs `processWithActiveModel(...)` (yooz-engine#335):
    /// `process(...)` uses `qualityAvailable` here so replacement-free `.standard`
    /// / `.full` calls still receive `YoozPrompts.qualityStandard` / `qualityFull`
    /// when Quality weights are loaded, even though `process(...)` executes the
    /// replacement-free proofreading pass on the Light model (`lightModel`) and
    /// therefore gates context injection via `contextBackend(..., usesQualityModel: false)`
    /// (`light/standard`). Calls with replacements route Quality through
    /// `TouchUpPrompts.validateAndProofread` (`usesQualityModel: true`, `quality/*`).
    private static func selectBasePrompt(
        for mode: TouchUpMode,
        qualityAvailable: Bool
    ) -> String {
        switch mode {
        case .off:
            // Should not reach here; off mode skips LLM entirely
            return TouchUpPrompts.proofread
        case .light:
            return YoozPrompts.lightStandard
        case .standard:
            return qualityAvailable ? YoozPrompts.qualityStandard : YoozPrompts.lightStandard
        case .full:
            return qualityAvailable ? YoozPrompts.qualityFull : YoozPrompts.lightFull
        }
    }

    // MARK: - Context injection (engine#280 Phase 4, eval-gated)

    /// Server-side defensive cap on the NUMBER of vocabulary terms attached
    /// to a TouchUp request (engine#280 / whisper#317): regardless of how
    /// many terms a caller sends, at most this many are honored downstream.
    /// Applied on receipt in `process(...)`/`processWithActiveModel(...)`
    /// so neither call path (loopback `APIServer` nor in-process
    /// `InProcessTransport`) can forget to enforce it. See also
    /// `touchUpContextTermCharacterCap`/`touchUpContextAppNameCharacterCap`
    /// for the SIZE bounds (review item 1) — this cap alone does not bound
    /// how long any individual term or the app name can be.
    public static let touchUpContextVocabularyCap = 30

    /// Per-term character cap (engine#280 review item 1). A term longer
    /// than this is DROPPED entirely rather than truncated: truncating
    /// mid-word could turn a real term into a different, misleading word
    /// (e.g. a 200-char product name truncated to "Ac" reads as noise, or
    /// worse, a real different term), whereas dropping it just means that
    /// one term never made it into the prompt.
    public static let touchUpContextTermCharacterCap = 100

    /// Character cap for the app name (engine#280 review item 1). Unlike
    /// vocabulary terms, there is only ever one app name, so an over-cap
    /// value is TRUNCATED rather than dropped — losing the feature
    /// entirely for an app with a long display name is a worse outcome
    /// than a truncated one.
    public static let touchUpContextAppNameCharacterCap = 60

    /// Shared control-character/whitespace sanitizer (engine#280 review
    /// item 2), used by both vocabulary terms and the app name: collapses
    /// embedded newlines, tabs, and any other control character — plus
    /// runs of plain whitespace — down to a single space, then trims the
    /// ends. Without this, a caller-supplied term or app name containing a
    /// raw newline could corrupt the composed prompt's line structure
    /// (e.g. injecting a fake extra "Text will be pasted into:" line).
    static func sanitizedContextText(_ text: String) -> String {
        let breakCharacters = CharacterSet.controlCharacters.union(.whitespacesAndNewlines)
        return text.components(separatedBy: breakCharacters)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
    }

    /// Sanitize one vocabulary term: the shared whitespace/control-character
    /// cleanup above, plus dropping commas (review item 2) — the composed
    /// prompt joins terms with `", "`, so an un-dropped comma inside a term
    /// like "Acme, Inc." would read ambiguously as two separate terms in
    /// that list. Commas become spaces (not deleted outright) so both
    /// "Acme,Inc" and "Acme, Inc." land as the same "Acme Inc." rather than
    /// gluing words together.
    static func sanitizedContextTerm(_ term: String) -> String {
        sanitizedContextText(term.replacingOccurrences(of: ",", with: " "))
    }

    /// Sanitize the app name: the shared whitespace/control-character
    /// cleanup only — commas are legitimate in an app name ("Acme, Inc." is
    /// unambiguous on its own, unlike inside a comma-joined list) — plus
    /// the character cap (review item 1). Returns `nil` for a `nil` or
    /// blank-after-sanitizing input.
    static func sanitizedContextAppName(_ appName: String?) -> String? {
        guard let appName else { return nil }
        let sanitized = sanitizedContextText(appName)
        guard !sanitized.isEmpty else { return nil }
        guard sanitized.count > touchUpContextAppNameCharacterCap else { return sanitized }
        return String(sanitized.prefix(touchUpContextAppNameCharacterCap))
    }

    /// Receipt-time pipeline for `contextVocabulary` (engine#280 review item
    /// 2): sanitize -> drop terms that are empty after sanitizing OR exceed
    /// `touchUpContextTermCharacterCap` (dropped whole, never truncated —
    /// see that constant's doc) -> dedupe case-insensitively (first
    /// occurrence wins) -> cap to `touchUpContextVocabularyCap`. The ORDER
    /// matters: capping before filtering would let blank, over-length, or
    /// duplicate terms consume cap slots that a real term further down the
    /// caller's list needed. A pure, synchronous transform — testable
    /// without a loaded model.
    static func cappedContextVocabulary(_ vocabulary: [String]?) -> [String]? {
        guard let vocabulary else { return nil }
        var seenLowercased = Set<String>()
        var result: [String] = []
        for term in vocabulary {
            let sanitized = sanitizedContextTerm(term)
            guard !sanitized.isEmpty, sanitized.count <= touchUpContextTermCharacterCap else { continue }
            guard seenLowercased.insert(sanitized.lowercased()).inserted else { continue }
            result.append(sanitized)
            if result.count == touchUpContextVocabularyCap { break }
        }
        return result
    }

    /// Append a compact context/scenario block to `prompt` when injection is
    /// enabled for `(backend, mode)` (`EngineConfig.isTouchUpContextEnabled`)
    /// and at least one of `vocabulary`/`appName`/`scenario` is non-empty
    /// after sanitizing. Applied to `selectPrompt`'s RETURN VALUE, never to
    /// the `YoozPrompts` constants themselves — `YoozPromptsParityTests` locks
    /// those verbatim against the fine-tuned weights' training data, so this
    /// composition step must stay strictly downstream of them. Disabling the
    /// cell, or omitting all fields, reproduces `prompt` byte-for-byte.
    /// Sanitizes each term and the app name itself (via the shared helpers
    /// above) so this function is safe even when called directly with
    /// un-sanitized input (as the pure-function tests do) — the count cap
    /// (30 terms) is `cappedContextVocabulary`'s job upstream, not re-applied
    /// here.
    static func withContext(
        prompt: String,
        backend: EngineConfig.TouchUpContextBackend,
        mode: TouchUpMode,
        vocabulary: [String]?,
        appName: String?,
        scenario: String? = nil
    ) -> String {
        guard EngineConfig.isTouchUpContextEnabled(backend: backend, touchUpMode: mode) else {
            // One-line breadcrumb (engine#280 review item 5), counts only —
            // no term/app-name CONTENT in the log — so a future "why isn't
            // context showing up in the prompt" investigation doesn't need
            // a source dive to learn the cell is simply off.
            if vocabulary != nil || appName != nil || scenario != nil {
                let vocabCount = vocabulary?.count ?? 0
                let hasApp = appName != nil
                let hasScenario = scenario != nil
                touchUpEngineLogger.debug(
                    "TouchUp context disabled for \(backend.rawValue)/\(mode.rawValue) (vocab=\(vocabCount), app=\(hasApp), scenario=\(hasScenario))"
                )
            }
            return prompt
        }
        let terms = (vocabulary ?? [])
            .map(Self.sanitizedContextTerm)
            .filter { !$0.isEmpty && $0.count <= touchUpContextTermCharacterCap }
        let sanitizedAppName = Self.sanitizedContextAppName(appName)
        guard let block = YoozPrompts.contextBlock(
            vocabulary: terms,
            appName: sanitizedAppName,
            scenario: scenario
        ) else {
            return prompt
        }
        return prompt + "\n\n" + block
    }
}
