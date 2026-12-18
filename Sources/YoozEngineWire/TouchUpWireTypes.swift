// TouchUpWireTypes.swift
// YoozEngineWire
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Processing intensity for the `/v1/touchup` pipeline. Single definition
/// shared by the server (`APIServer` / `LLMModule`'s `TouchUpEngine`), the
/// SDK, and the in-process transport — previously three independent enums
/// (`ServerTouchUpMode`, `LLMModule.TouchUpMode`, SDK `TouchUpMode`) kept in
/// sync by hand plus a translation layer at the wire boundary (#225).
public enum TouchUpMode: String, Codable, Sendable {
    /// Skip LLM entirely; regex voice-commands + whitespace only.
    case off
    /// Yooz-Light (0.5B): contractions, capitalization, simple grammar.
    case light
    /// Yooz-Quality when available, else Yooz-Light: standard proofreading.
    case standard
    /// Yooz-Quality comprehensive cleanup: self-corrections, fragments.
    case full
}

public struct TouchUpRequest: Codable, Sendable, Equatable {
    public let text: String
    public let mode: TouchUpMode
    public let language: String?
    /// Optional GPU-admission override (engine#228). Nil (the default)
    /// lets the engine classify this call as `.background` — see
    /// `GPUWorkloadClass`. Deliberately strict on decode: an unknown value
    /// rejects the request rather than silently downgrading (see the
    /// `GPUWorkloadClass` doc).
    public let workloadClass: GPUWorkloadClass?
    /// Optional dictation vocabulary terms the caller wants the model to
    /// recognize (engine#280 / whisper#317, Phase 4 of the touch-up
    /// faithfulness epic). Nil unless the caller opts in. Capped server-side
    /// (`TouchUpEngine.touchUpContextVocabularyCap`) regardless of how many
    /// arrive. Only injected into the prompt when the active `(backend, mode)`
    /// cell is enabled in `EngineConfig.defaultTouchUpContextMatrix` /
    /// `EngineConfig.isTouchUpContextEnabled(backend:mode:)` — the field always
    /// wires through even while a cell stays gated off.
    public let contextVocabulary: [String]?
    /// Optional display name of the app the corrected text will be pasted
    /// into (e.g. "Slack"), for the same eval-gated injection above.
    /// Privacy: never persisted to any on-disk log on the ENGINE side —
    /// ephemeral, request-scoped only. This is a request-body field, not a
    /// storage guarantee: consuming apps (whisper) MUST NOT persist this
    /// value either (e.g. into a debug log, analytics event, or any
    /// on-disk record) — app identity is more sensitive than the vocabulary
    /// list and has no existing precedent for being written to a
    /// persisted, iCloud-synced log.
    public let contextAppName: String?
    /// Optional coarse scenario hint describing where the dictated text is
    /// being entered (`"code_editor"`, `"terminal"`, `"chat"`, `"email"`,
    /// or `"prose"`; engine#320). Nil unless the caller opts in; omitted on
    /// encode when `nil` for legacy JSON backward compatibility.
    public let contextScenario: String?

    public init(
        text: String,
        mode: TouchUpMode,
        language: String? = nil,
        workloadClass: GPUWorkloadClass? = nil,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String?
    ) {
        self.text = text
        self.mode = mode
        self.language = language
        self.workloadClass = workloadClass
        self.contextVocabulary = contextVocabulary
        self.contextAppName = contextAppName
        self.contextScenario = contextScenario
    }

    /// Source-compatible forwarding overload preserving the pre-ENG-201
    /// initializer signature for typed function references and callers that
    /// omit `contextScenario`.
    public init(
        text: String,
        mode: TouchUpMode,
        language: String? = nil,
        workloadClass: GPUWorkloadClass? = nil,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil
    ) {
        self.init(
            text: text,
            mode: mode,
            language: language,
            workloadClass: workloadClass,
            contextVocabulary: contextVocabulary,
            contextAppName: contextAppName,
            contextScenario: nil
        )
    }
}

public struct TouchUpResponse: Codable, Sendable, Equatable {
    public let result: String
    public let mode: TouchUpMode
    public let processingTimeMs: Int?
    public let modelUsed: String?
    public let warnings: [String]?

    public init(
        result: String,
        mode: TouchUpMode,
        processingTimeMs: Int? = nil,
        modelUsed: String? = nil,
        warnings: [String]? = nil
    ) {
        self.result = result
        self.mode = mode
        self.processingTimeMs = processingTimeMs
        self.modelUsed = modelUsed
        self.warnings = warnings
    }
}

// MARK: - Picker (canonical module-picker pattern; AGENTS.md "Module model
// picker pattern"). Single definition — previously separate copies in
// `YoozEngine/TouchUp/TouchUpPickerTypes.swift` (LLMModule) and
// `YoozEngineClient/Types/TouchUpTypes.swift` (SDK).

/// One model in the TouchUp picker. Snapshot at the time of the
/// `availableModels()` call; re-fetch after `setModel(_:preload:)`
/// to learn the new active id and any cache/load changes the
/// preload triggered.
public struct TouchUpModelInfo: Codable, Sendable, Equatable {
    /// Stable wire id (e.g. `"yooz-light-v3"`).
    public let id: String
    /// Picker-visible name (e.g. "Yooz-Light").
    public let displayName: String
    /// One-line subtitle for picker UX (latency hint etc.).
    public let description: String
    /// Coarse class for badge / sort UX.
    public let tier: ModelTier
    /// Approximate on-disk size after first-run download. `nil` for
    /// OS-provided backends (`.premium` tier).
    public let sizeBytes: Int64?
    /// Lifecycle state. Encodes the `loaded ⇒ cached ⇒ available`
    /// invariant in a single field.
    public let loadState: ModelLoadState
    /// Whether `/v1/touchup` currently routes through this model.
    /// The engine guarantees exactly one row per response has
    /// `isActive == true`.
    public let isActive: Bool

    public init(
        id: String,
        displayName: String,
        description: String,
        tier: ModelTier,
        sizeBytes: Int64?,
        loadState: ModelLoadState,
        isActive: Bool
    ) {
        self.id = id
        self.displayName = displayName
        self.description = description
        self.tier = tier
        self.sizeBytes = sizeBytes
        self.loadState = loadState
        self.isActive = isActive
    }
}

/// Response for `GET /v1/touchup/models`. `activeId` is the id of
/// the entry where `isActive == true` — surfaced separately so a
/// client that only cares about the current selection does not
/// have to scan the array.
public struct TouchUpModelsResponse: Codable, Sendable, Equatable {
    public let models: [TouchUpModelInfo]
    public let activeId: String

    public init(models: [TouchUpModelInfo], activeId: String) {
        self.models = models
        self.activeId = activeId
    }
}

/// Request body for `POST /v1/touchup/model`. `preload` defaults
/// to `true` server-side so a one-shot picker change is enough to
/// avoid a cold-start on the next `/v1/touchup` call.
public struct TouchUpSetModelRequest: Codable, Sendable, Equatable {
    public let id: String
    public let preload: Bool?

    public init(id: String, preload: Bool? = nil) {
        self.id = id
        self.preload = preload
    }
}

/// Request body for `POST /v1/touchup/download` and
/// `POST /v1/touchup/download/cancel` (engine#288 slice 2): fetch a
/// model's weights (or abort the fetch) WITHOUT changing the active
/// selection. Progress and the terminal outcome arrive via `/v1/events`
/// (`downloadProgress` / `loadStateChanged`), same as a preloading
/// picker switch.
public struct TouchUpDownloadRequest: Codable, Sendable, Equatable {
    public let id: String

    public init(id: String) {
        self.id = id
    }
}
