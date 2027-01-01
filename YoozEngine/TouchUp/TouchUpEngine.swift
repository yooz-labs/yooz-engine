// TouchUpEngine.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import os.log
import YoozGuard

let touchUpEngineLogger = Logger(subsystem: "live.yooz.engine", category: "TouchUpEngine")

/// Main entry point for AI touch-up processing.
///
/// The TouchUpEngine manages LLM models and provides smart routing
/// for transcription cleanup. It uses up to three backends:
/// - **Yooz-Light** (KD Qwen3.5-0.8B, `YoozLabs/Yooz-Light-v3-Qwen3.5-0.8B`,
///   ~605 MB 6-bit): Fast proofreading, ~300ms latency
/// - **Yooz-Quality** (Qwen3.5-4B shared 4-bit base + dual LoRA adapters
///   `nava-touchup` & `nava-structure`, ~2.4 GB): Higher quality rewriting, ~1s latency
/// - **Apple Intelligence** (Foundation Models 3B): macOS 26+, structured generation
public actor TouchUpEngine {

    // MARK: - Singleton

    /// Production singleton. Explicitly wired to `ModelSelectionStore.shared`
    /// (the real, disk-backed instance under `EngineConfig.stateDirectory`)
    /// so the persisted-selection contract (engine#226) is only real for
    /// this instance — see `init(selectionStore:)`.
    public static let shared: TouchUpEngine = {
        let engine = TouchUpEngine(
            selectionStore: .shared,
            residency: .shared,
            applyResidencyDirective: { directive in
                #if canImport(MLXLMCommon)
                MLXLLMBackend.applyGlobalResidency(directive)
                #endif
            }
        )
        Task { await engine.installMemoryPressureMonitorIfNeeded() }
        return engine
    }()

    // MARK: - Properties

    /// Module key `ModelSelectionStore` / `EngineEventBus` use for
    /// TouchUp's persisted selection + events. Stable — renaming changes
    /// the persisted file's existing key (stranding a user's prior
    /// selection) and breaks any subscriber filtering `EngineEvent.module`.
    static let selectionStoreModule = "touchup"

    /// Engine-owned persisted-selection store (engine#226). Defaults to a
    /// throwaway, per-instance temp-file-backed store — NOT
    /// `ModelSelectionStore.shared` — so a plain `TouchUpEngine()` (the
    /// documented test-fresh-instance pattern above) never touches a
    /// developer's real Application Support directory and never leaks
    /// state between test instances. `.shared` overrides this to the real
    /// production store.
    let selectionStore: ModelSelectionStore

    /// Memoized one-shot restore (see `restorePersistedSelectionIfNeeded()`).
    /// A `Task` handle, not a `Bool` flag: with a flag set before the store
    /// read's suspension point, a second concurrent first-touch would pass
    /// the guard mid-restore and observe the compiled-in default — exactly
    /// the window the restore exists to close (PR #239 review). Every
    /// caller instead awaits this single shared task, so no reader can
    /// return before the restore has fully settled.
    var restoreTask: Task<Void, Never>?

    /// In-flight background-preload dispatches from `setActiveModelAsync`
    /// AND `requestDownload` (engine#288, generalized in engine#306), keyed
    /// by model id rather than `TouchUpModelSelection`: `requestDownload`
    /// takes an `LLMModelType`, which has no selection counterpart for a
    /// catalogue-only model (e.g. `yooz-instruct-4b`), so the id string is
    /// the only key both dispatch paths share. `TouchUpModelSelection.rawValue`
    /// and `LLMModelType.rawValue` agree for every id both types can name,
    /// so a picker switch to a model and an explicit download of the same
    /// model still collapse onto one dispatch (the cross-path dedupe PR #290
    /// relied on). A switch never cancels another dispatch's download — it
    /// runs to completion in the background — and same-id re-requests
    /// dedupe onto the existing handle. Entries remove themselves on
    /// completion via `clearBackgroundPreload`.
    var backgroundPreloadTasks: [String: Task<Void, Never>] = [:]

    /// Per-tier LLM backend, created on demand (engine#303 — catalogue-backed
    /// `LLMModelType` replaces the fixed `lightModel`/`qualityModel` pair
    /// this dictionary generalizes). Never pruned on `unload(_:)`: an entry
    /// staying present with `isLoaded == false` is the existing "wrapper
    /// stays, weights free" contract (see `evictModelsExcept`'s doc).
    var backends: [LLMModelType: any LLMBackend] = [:]

    /// RAM-tiered residency governor policy (`<= 16 GB` Air vs `>= 24 GB`).
    let residencyPolicy: TouchUpResidencyPolicy
    let residency: MLXResidency
    let applyResidencyDirective: @Sendable (MLXResidencyDirective) -> Void
    let now: @Sendable () -> Date
    let backendFactory: @Sendable (LLMModelType, String) -> any LLMBackend

    var lastQualityActivityAt: Date?
    var qualityInUseCount: Int = 0
    var qualityIdleUnloadTask: Task<Void, Never>?
    var qualityUnloadedForGovernor: Bool = false
    var pendingPrewarm: [LLMModelType: (prompt: String, workloadClass: MLXWorkloadClass)] = [:]
    var memoryPressureSource: DispatchSourceMemoryPressure?

    /// The Apple Intelligence backend (Foundation Models, macOS 26+)
    var foundationModelsBackend: FoundationModelsBackend?

    /// Bundle identifier for model loading
    let bundleIdentifier: String

    /// Per-tier lifecycle state (engine#125). Drives the `state`
    /// field on `/v1/llm/status` for the picker's active model.
    /// Transitions per tier:
    ///   .idle → .loading (enqueueLoad starts)
    ///   .loading → .ready (preloadModel succeeded)
    ///   .loading → .failed (preloadModel threw)
    ///   .loading → .idle (cancellation)
    ///   .failed | .ready → .loading (next enqueueLoad)
    var loadStates: [LLMModelType: LoadState] = [:]

    /// Per-tier last-load error. Cleared on the next `enqueueLoad`
    /// (which transitions to .loading). Surfaced via
    /// `/v1/llm/status.lastError` when the active tier's state is
    /// `.failed`.
    var lastLoadErrors: [LLMModelType: String] = [:]

    /// In-flight load handles (engine#125). When non-nil for a tier,
    /// a subsequent `enqueueLoad(_:)` for that tier returns this
    /// same handle so concurrent callers share one underlying load
    /// (idempotent dedup).
    var inFlightLoadTasks: [LLMModelType: Task<Void, Error>] = [:]

    /// Backing storage for `activeModel`. Defaults to `.yoozLight` so
    /// callers that never `setActiveModel` see the pre-picker behaviour.
    var _activeModel: TouchUpModelSelection = .yoozLight

    /// Currently active TouchUp model. Drives `/v1/touchup` routing
    /// via `processWithActiveModel(...)` and is reflected back to
    /// clients through the picker API (`GET /v1/touchup/models`).
    ///
    /// A computed `async` property (engine#226), not a plain stored one, so
    /// EVERY read — including one that bypasses `availableModels()` /
    /// `setActiveModel(Async)` / `processWithActiveModel` — restores the
    /// persisted selection first. Several existing call sites read
    /// `.activeModel` directly without calling any of those first (e.g.
    /// `ModelManagementEndpoints`'s delete-guard, `/v1/llm/status`); those
    /// would otherwise silently observe the compiled-in `.yoozLight`
    /// default instead of a real persisted selection until some OTHER
    /// route happened to run first. External call-site syntax is
    /// unchanged (`await engine.activeModel` already required `await` —
    /// actor property access always does), so this closes the gap with no
    /// external API break.
    public var activeModel: TouchUpModelSelection {
        get async {
            await restorePersistedSelectionIfNeeded()
            return _activeModel
        }
    }

    /// Whether the engine has been preloaded
    public internal(set) var isPreloaded: Bool = false

    /// User-preferred LLM for touch-up. Routing inside `process()` remains
    /// mode-based (light-fast path, quality when replacements warrant it);
    /// this property exists so thin clients can round-trip a dropdown
    /// selection through the server. Held for the engine process lifetime
    /// only — clients that need cross-session persistence must cache
    /// their own selection and re-apply via `POST /v1/llm/model` on
    /// reconnect. Wire contract: `LLMModelType.rawValue` surfaced by
    /// `GET /v1/llm/models.current` and set by `POST /v1/llm/model`.
    public internal(set) var preferredModel: LLMModelType = .yoozLight

    /// Whether the light model is loaded. Reads the backend dictionary
    /// directly (not `backend(for:)`, which create-on-demand) — an
    /// uninstantiated tier reports `false` rather than being materialized
    /// just to answer this check.
    public var isLightModelLoaded: Bool {
        get async {
            guard let model = backends[.yoozLight] else { return false }
            return await model.isLoaded
        }
    }

    /// Whether the quality model is loaded. Same not-create-on-demand
    /// contract as `isLightModelLoaded`.
    public var isQualityModelLoaded: Bool {
        get async {
            guard let model = backends[.yoozQuality] else { return false }
            return await model.isLoaded
        }
    }

    /// Whether Apple Intelligence is available and loaded
    public var isFoundationModelsLoaded: Bool {
        get async {
            guard let backend = foundationModelsBackend else { return false }
            return await backend.isLoaded
        }
    }

    /// Active HuggingFace download fraction for the given LLM tier, in
    /// [0.0, 1.0]. Returns 0 before a load starts, ticks up while
    /// `MLXLLMBackend.load()` streams the snapshot, and stays at 1.0
    /// after a successful load until `unload` resets it. Returns nil
    /// when the backend instance for that tier hasn't been instantiated
    /// yet (e.g. quality has never been requested). Used by
    /// `/v1/llm/status` and the consumer-side progress banner.
    public func downloadProgress(for modelType: LLMModelType) async -> Double? {
        guard let model = backends[modelType] else { return nil }
        return await model.downloadProgress
    }

    // MARK: - Initialization

    /// Internal init for `.shared` plus `@testable` access from
    /// `LLMModule` consumers. Production code must go through `.shared` so
    /// the singleton contract holds; tests that need a fresh instance
    /// construct one directly under `@testable import LLMModule`.
    ///
    /// `selectionStore`'s default constructs a fresh, isolated instance
    /// PER CALL (a new temp-file path each time) — every plain
    /// `TouchUpEngine()` test instance gets its own throwaway persistence,
    /// never the shared production file. See the `selectionStore` property
    /// doc for why this matters.
    init(
        bundleIdentifier: String = "live.yooz.engine",
        selectionStore: ModelSelectionStore = ModelSelectionStore(
            fileURL: FileManager.default.temporaryDirectory
                .appendingPathComponent("touchup-selection-\(UUID().uuidString).json")
        ),
        residencyPolicy: TouchUpResidencyPolicy = TouchUpResidencyPolicy(),
        residency: MLXResidency = MLXResidency(),
        applyResidencyDirective: @escaping @Sendable (MLXResidencyDirective) -> Void = { _ in },
        now: @escaping @Sendable () -> Date = { Date() },
        backendFactory: (@Sendable (LLMModelType, String) -> any LLMBackend)? = nil
    ) {
        self.bundleIdentifier = bundleIdentifier
        self.selectionStore = selectionStore
        self.residencyPolicy = residencyPolicy
        self.residency = residency
        self.applyResidencyDirective = applyResidencyDirective
        self.now = now
        self.backendFactory = backendFactory ?? { modelType, bundleId in
            MLXLLMBackend.create(for: modelType, bundleIdentifier: bundleId)
        }
    }

    // MARK: - Raw LLM Generation

    /// Generate text using a specified model.
    /// Used by the `/v1/llm/generate` endpoint.
    ///
    /// - Parameters:
    ///   - prompt: The user prompt
    ///   - systemPrompt: System prompt for the model
    ///   - modelType: Which model to use (defaults to light)
    ///   - workloadClass: GPU admission class (engine#228). Defaults to
    ///     `.background` — matches the issue's classification of raw
    ///     `/v1/llm/generate` calls as throughput work. Callers with a
    ///     genuinely latency-sensitive one-off generation can override.
    /// - Returns: Generated text
    public func generate(
        prompt: String,
        systemPrompt: String,
        modelType: LLMModelType = .yoozLight,
        workloadClass: MLXWorkloadClass = .background
    ) async throws -> String {
        // Zero-trust defense-in-depth: scrub unconditionally before loading or
        // invoking any local MLX model. Zero bypass flags exist in any build.
        let scrubbed = try YoozGuardMiddleware.scrubLocalLLM(
            prompt: prompt,
            systemPrompt: systemPrompt
        )
        try await loadCoalesced(modelType)
        let model = backend(for: modelType)
        // No proofreading salvage on the raw path: this serves
        // `/v1/llm/generate`, whose callers want the model's actual output
        // (engine#312). `process()` below keeps it, where it belongs.
        return try await model.generate(
            prompt: scrubbed.prompt,
            systemPrompt: scrubbed.systemPrompt,
            workloadClass: workloadClass,
            postProcess: false
        )
    }

    // MARK: - TouchUp Processing

    /// Process text with mode-aware prompt selection and smart two-model routing.
    ///
    /// - Parameters:
    ///   - text: Transcribed text (with replacements already applied)
    ///   - mode: Processing mode controlling prompt and model selection
    ///   - replacements: List of (original, replacement) tuples to validate
    ///   - workloadClass: GPU admission class (engine#228). Defaults to
    ///     `.background` — TouchUp generation is throughput work per the
    ///     issue's classification.
    ///   - contextVocabulary: Optional dictation vocabulary hint
    ///     (engine#280 Phase 4 / ENG-401). Sanitized, deduped, and capped
    ///     (`cappedContextVocabulary`) and, when the per-`(backend, mode)`
    ///     matrix (`EngineConfig.isTouchUpContextEnabled(backend:mode:)`)
    ///     enables this cell, appended to the selected prompt via `withContext`.
    ///     Nil is a no-op.
    ///   - contextAppName: Optional frontmost-app display name for the
    ///     same eval-gated injection, sanitized and length-capped
    ///     (`sanitizedContextAppName`). Nil is a no-op.
    ///   - contextScenario: Optional coarse scenario hint (`code_editor`,
    ///     `terminal`, `chat`, `email`, `prose`) for scenario-aware guidance.
    ///     Nil is a no-op.
    /// - Returns: ProcessResult with cleaned text and metadata
    public func process(
        text: String,
        mode: TouchUpMode,
        replacements: [(original: String, replacement: String)] = [],
        workloadClass: MLXWorkloadClass = .background,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil,
        structureMode: String? = nil,
        bulletStyle: String? = nil,
        isPushToTalk: Bool? = nil,
        enableLegacySpokenPunctuation: Bool? = nil
    ) async -> TouchUpProcessor.ProcessResult {
        do {
            return try await processGuarded(
                text: text,
                mode: mode,
                replacements: replacements,
                workloadClass: workloadClass,
                contextVocabulary: contextVocabulary,
                contextAppName: contextAppName,
                contextScenario: contextScenario,
                structureMode: structureMode,
                bulletStyle: bulletStyle,
                isPushToTalk: isPushToTalk,
                enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
            )
        } catch let error as GuardError {
            return TouchUpProcessor.ProcessResult(
                text: "",
                keepDecisions: [],
                modelUsed: .fallbackRegex,
                latencyMs: 0,
                fallbackReason: error.wireCode
            )
        } catch {
            return TouchUpProcessor.ProcessResult(
                text: "",
                keepDecisions: [],
                modelUsed: .fallbackRegex,
                latencyMs: 0,
                fallbackReason: error.localizedDescription
            )
        }
    }

    public func processGuarded(
        text: String,
        mode: TouchUpMode,
        replacements: [(original: String, replacement: String)] = [],
        workloadClass: MLXWorkloadClass = .background,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil,
        structureMode: String? = nil,
        bulletStyle: String? = nil,
        isPushToTalk: Bool? = nil,
        enableLegacySpokenPunctuation: Bool? = nil
    ) async throws -> TouchUpProcessor.ProcessResult {
        let replacementStructs = replacements.map {
            TouchUpProcessor.Replacement(original: $0.original, replacement: $0.replacement)
        }

        // Mode off: no LLM cleanup is requested — return regex-only (voice
        // commands) without loading any model. Must precede the lazy-load below
        // so "off" never triggers a multi-hundred-MB download.
        if mode == .off {
            return TouchUpProcessor.processRegexOnly(text: text, replacements: replacementStructs)
        }

        let scrubbedInput = try YoozGuardMiddleware.scrubLocalLLM(
            prompt: text,
            systemPrompt: ""
        ).prompt

        // Lazy-load the light model on first use, mirroring `generate()`. The
        // in-process path (epic #192) has no eager-loader — `bootstrap()` only
        // registers actors — so without this the model would never load and
        // every cleanup would silently downgrade to regex-only passthrough.
        // Only fall back to regex-only if creation/load genuinely fails.
        let light = backend(for: .yoozLight)
        if await !light.isLoaded {
            do {
                try await loadCoalesced(.yoozLight)
            } catch {
                touchUpEngineLogger.error("Light model load failed: \(error.localizedDescription)")
            }
        }
        guard await light.isLoaded else {
            touchUpEngineLogger.warning("Light model unavailable, using regex-only processing")
            return TouchUpProcessor.processRegexOnly(
                text: scrubbedInput,
                replacements: replacementStructs,
                applyLegacyCommands: Self.resolvedApplyLegacyCommands(
                    structureMode: structureMode,
                    enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
                )
            )
        }

        // If we have replacements, ensure quality model is loaded (unless governor
        // idle-unloaded it or a background reload is already in flight).
        var qualityLoadError: String?
        if !replacements.isEmpty,
           loadStates[.yoozQuality] != .loading,
           !qualityUnloadedForGovernor {
            do {
                try await loadCoalesced(.yoozQuality)
            } catch {
                qualityLoadError = error.localizedDescription
                touchUpEngineLogger.error("Failed to load quality model: \(error.localizedDescription)")
            }
        }

        // Check if quality model is available and loaded
        let qualityAvailable: Bool
        if let quality = backends[.yoozQuality] {
            qualityAvailable = await quality.isLoaded
        } else {
            qualityAvailable = false
        }

        // Select the proofread prompt via the shared composer and derive the
        // context-matrix column from the model that actually runs it
        // (replacement-free requests and `.light` mode always execute on Light
        // even when Quality weights are resident).
        let usesQualityModel = !replacements.isEmpty && qualityAvailable && backends[.yoozQuality] != nil
        let contextBackend = Self.contextBackend(for: mode, usesQualityModel: usesQualityModel)
        let proofreadPrompt = Self.composeMLXProofreadSystemPrompt(
            mode: mode,
            qualityPromptSelected: qualityAvailable,
            contextBackend: contextBackend,
            contextVocabulary: contextVocabulary,
            contextAppName: contextAppName,
            contextScenario: contextScenario
        ) ?? TouchUpPrompts.proofread

        // Route to appropriate processing
        if !replacements.isEmpty, qualityAvailable, let quality = backends[.yoozQuality] {
            qualityInUseCount += 1
            defer {
                qualityInUseCount -= 1
                touchQualityActivity()
            }
            return try await executeMLXTouchUp(MLXTouchUpExecutionRequest(
                text: scrubbedInput,
                replacements: replacementStructs,
                lightModel: light,
                targetModel: quality,
                reportedModelUsed: .quality,
                proofreadPrompt: proofreadPrompt,
                workloadClass: workloadClass,
                contextScenario: contextScenario,
                structureMode: structureMode,
                bulletStyle: bulletStyle,
                isPushToTalk: isPushToTalk,
                enableLegacySpokenPunctuation: enableLegacySpokenPunctuation,
                fallbackReasonOverride: nil
            ))
        } else {
            let degradedReason = (!replacements.isEmpty ? qualityLoadError.map { "Quality model unavailable: \($0)" } : nil)
            return try await executeMLXTouchUp(MLXTouchUpExecutionRequest(
                text: scrubbedInput,
                replacements: [],
                lightModel: light,
                targetModel: light,
                reportedModelUsed: .light,
                proofreadPrompt: proofreadPrompt,
                workloadClass: workloadClass,
                contextScenario: contextScenario,
                structureMode: structureMode,
                bulletStyle: bulletStyle,
                isPushToTalk: isPushToTalk,
                enableLegacySpokenPunctuation: enableLegacySpokenPunctuation,
                fallbackReasonOverride: degradedReason
            ))
        }
    }

    /// Process text using Apple Intelligence backend directly.
    /// Falls back to MLX models if Foundation Models unavailable.
    ///
    /// - Parameters:
    ///   - contextVocabulary: Optional dictation vocabulary hint
    ///     (engine#280 Phase 4 / ENG-401). Appended via `withContext` when the
    ///     `(.apple, mode)` cell is enabled in `EngineConfig.defaultTouchUpContextMatrix`
    ///     (or forwarded to `process(...)` on MLX fallback).
    ///   - contextAppName: Same per-cell gating as `contextVocabulary`.
    ///   - contextScenario: Optional coarse scenario hint (`code_editor`,
    ///     `terminal`, `chat`, `email`, `prose`).
    public func processWithFoundationModels(
        text: String,
        mode: TouchUpMode,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil,
        structureMode: String? = nil,
        bulletStyle: String? = nil,
        isPushToTalk: Bool? = nil,
        enableLegacySpokenPunctuation: Bool? = nil
    ) async -> TouchUpProcessor.ProcessResult {
        let startTime = CFAbsoluteTimeGetCurrent()

        // Lazy-load Apple Intelligence on first use (the in-process path has no
        // eager-loader). `load()` just opens a LanguageModelSession — the system
        // model is resident, no download — so this is cheap and idempotent.
        if foundationModelsBackend == nil {
            await loadFoundationModelsIfAvailable()
        }
        guard let backend = foundationModelsBackend, await backend.isLoaded else {
            touchUpEngineLogger.warning("Foundation Models not available, falling back to MLX")
            var result = await process(
                text: text, mode: mode,
                contextVocabulary: contextVocabulary, contextAppName: contextAppName,
                contextScenario: contextScenario,
                structureMode: structureMode,
                bulletStyle: bulletStyle,
                isPushToTalk: isPushToTalk,
                enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
            )
            result = TouchUpProcessor.ProcessResult(
                text: result.text,
                keepDecisions: result.keepDecisions,
                modelUsed: result.modelUsed,
                latencyMs: result.latencyMs,
                fallbackReason: "Foundation Models not available, used MLX",
                structureKind: result.structureKind,
                structureItemCount: result.structureItemCount,
                stage1Used: result.stage1Used
            )
            return result
        }

        guard let systemPrompt = Self.foundationModelsSystemPrompt(
            for: mode,
            contextVocabulary: contextVocabulary,
            contextAppName: contextAppName,
            contextScenario: contextScenario
        ) else {
            return processRegexOnly(text: text)
        }

        do {
            let scrubbed = try YoozGuardMiddleware.scrubLocalLLM(
                prompt: text,
                systemPrompt: systemPrompt
            )
            let result = try await backend.generate(
                prompt: scrubbed.prompt,
                systemPrompt: scrubbed.systemPrompt
            )
            let latencyMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000
            return TouchUpProcessor.ProcessResult(
                text: result,
                keepDecisions: [],
                modelUsed: .foundationModels,
                latencyMs: latencyMs,
                fallbackReason: nil
            )
        } catch let error as GuardError {
            let latencyMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000
            return TouchUpProcessor.ProcessResult(
                text: "",
                keepDecisions: [],
                modelUsed: .fallbackRegex,
                latencyMs: latencyMs,
                fallbackReason: error.wireCode
            )
        } catch {
            touchUpEngineLogger.error("Foundation Models generation failed: \(error.localizedDescription)")
            // Apply voice commands as minimal processing before returning
            let safeFallback = (try? YoozGuardMiddleware.scrubLocalLLM(
                prompt: text,
                systemPrompt: ""
            ).prompt) ?? ""
            let processed = TouchUpProcessor.applyCommands(safeFallback)
            let latencyMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000
            return TouchUpProcessor.ProcessResult(
                text: processed,
                keepDecisions: [],
                modelUsed: .fallbackRegex,
                latencyMs: latencyMs,
                fallbackReason: "Foundation Models failed: \(error.localizedDescription)"
            )
        }
    }

    /// Process text with regex only (no LLM).
    public nonisolated func processRegexOnly(
        text: String,
        replacements: [(original: String, replacement: String)] = []
    ) -> TouchUpProcessor.ProcessResult {
        let replacementStructs = replacements.map {
            TouchUpProcessor.Replacement(original: $0.original, replacement: $0.replacement)
        }
        return TouchUpProcessor.processRegexOnly(text: text, replacements: replacementStructs)
    }

    /// Process text through the currently active model. Used by the
    /// `/v1/touchup` route; preserves the existing `mode` semantics
    /// (regex-only vs LLM, prompt strength) while letting the picker
    /// override which backend handles the LLM call.
    ///
    /// For `.yoozQuality`, the dispatch must NOT delegate to
    /// `process(...)` because that method auto-routes to the light
    /// model when `replacements.isEmpty`. The picker-aware path
    /// runs inference directly through the loaded quality backend
    /// so a user-picked Quality is honored regardless of whether
    /// replacements are present (except during the constrained-tier
    /// fallback window when Quality 4B is currently unloaded/reloading).
    public func processWithActiveModel(
        text: String,
        mode: TouchUpMode,
        replacements: [(original: String, replacement: String)] = [],
        workloadClass: MLXWorkloadClass = .background,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil,
        structureMode: String? = nil,
        bulletStyle: String? = nil,
        isPushToTalk: Bool? = nil,
        enableLegacySpokenPunctuation: Bool? = nil
    ) async -> TouchUpProcessor.ProcessResult {
        do {
            return try await processWithActiveModelGuarded(
                text: text,
                mode: mode,
                replacements: replacements,
                workloadClass: workloadClass,
                contextVocabulary: contextVocabulary,
                contextAppName: contextAppName,
                contextScenario: contextScenario,
                structureMode: structureMode,
                bulletStyle: bulletStyle,
                isPushToTalk: isPushToTalk,
                enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
            )
        } catch let error as GuardError {
            return TouchUpProcessor.ProcessResult(
                text: "",
                keepDecisions: [],
                modelUsed: .fallbackRegex,
                latencyMs: 0,
                fallbackReason: error.wireCode
            )
        } catch {
            return TouchUpProcessor.ProcessResult(
                text: "",
                keepDecisions: [],
                modelUsed: .fallbackRegex,
                latencyMs: 0,
                fallbackReason: error.localizedDescription
            )
        }
    }

    /// Throwing counterpart to `processWithActiveModel(...)` that propagates
    /// `GuardError` fail-closed instead of returning a fallback result.
    public func processWithActiveModelGuarded(
        text: String,
        mode: TouchUpMode,
        replacements: [(original: String, replacement: String)] = [],
        workloadClass: MLXWorkloadClass = .background,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil,
        structureMode: String? = nil,
        bulletStyle: String? = nil,
        isPushToTalk: Bool? = nil,
        enableLegacySpokenPunctuation: Bool? = nil
    ) async throws -> TouchUpProcessor.ProcessResult {
        await restorePersistedSelectionIfNeeded()
        if mode == .off {
            return processRegexOnly(text: text, replacements: replacements)
        }
        let scrubbedInput = try YoozGuardMiddleware.scrubLocalLLM(
            prompt: text,
            systemPrompt: ""
        ).prompt
        switch await activeModel {
        case .foundationModels:
            return await processWithFoundationModels(
                text: scrubbedInput, mode: mode,
                contextVocabulary: contextVocabulary, contextAppName: contextAppName,
                contextScenario: contextScenario,
                structureMode: structureMode,
                bulletStyle: bulletStyle,
                isPushToTalk: isPushToTalk,
                enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
            )
        case .yoozLight:
            return try await processGuarded(
                text: scrubbedInput, mode: mode, replacements: replacements, workloadClass: workloadClass,
                contextVocabulary: contextVocabulary, contextAppName: contextAppName,
                contextScenario: contextScenario,
                structureMode: structureMode,
                bulletStyle: bulletStyle,
                isPushToTalk: isPushToTalk,
                enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
            )
        case .yoozQuality:
            // On <= 16 GB Air after idle/pressure unload (or while Quality 4B is reloading
            // in the background from `prewarm`), never stall this dictation on a 3 GB reload:
            // serve immediately on already-hot `yooz-light-v3` while 4B finishes warming.
            if await !isQualityModelLoaded,
               residencyPolicy.keepLightHotWithQuality
                || qualityUnloadedForGovernor
                || loadStates[.yoozQuality] == .loading {
                if await isCached(.yoozQuality) {
                    if let fallbackPrompt = Self.composeMLXProofreadSystemPrompt(
                        mode: mode,
                        qualityPromptSelected: true,
                        contextBackend: Self.contextBackend(for: mode, usesQualityModel: true),
                        contextVocabulary: contextVocabulary,
                        contextAppName: contextAppName,
                        contextScenario: contextScenario
                    ) {
                        pendingPrewarm[.yoozQuality] = (fallbackPrompt, workloadClass)
                    }
                    triggerBackgroundReloadAndPrewarm(for: .yoozQuality)
                }
                return try await processGuarded(
                    text: scrubbedInput, mode: mode, replacements: replacements, workloadClass: workloadClass,
                    contextVocabulary: contextVocabulary, contextAppName: contextAppName,
                    contextScenario: contextScenario,
                    structureMode: structureMode,
                    bulletStyle: bulletStyle,
                    isPushToTalk: isPushToTalk,
                    enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
                )
            }

            // Force the quality backend on both routing slots so the
            // user's pick is honored even when no replacements are
            // present (the legacy `process(...)` auto-routing only
            // uses quality when replacements force it).
            do {
                try await loadCoalesced(.yoozQuality)
            } catch {
                // Quality load failed — fall back to the legacy MLX
                // path. The fallback uses the light model and
                // surfaces the load failure as a warning string.
                return try await processGuarded(
                    text: scrubbedInput, mode: mode, replacements: replacements, workloadClass: workloadClass,
                    contextVocabulary: contextVocabulary, contextAppName: contextAppName,
                    contextScenario: contextScenario,
                    structureMode: structureMode,
                    bulletStyle: bulletStyle,
                    isPushToTalk: isPushToTalk,
                    enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
                )
            }
            guard let quality = backends[.yoozQuality], await quality.isLoaded else {
                return try await processGuarded(
                    text: scrubbedInput, mode: mode, replacements: replacements, workloadClass: workloadClass,
                    contextVocabulary: contextVocabulary, contextAppName: contextAppName,
                    contextScenario: contextScenario,
                    structureMode: structureMode,
                    bulletStyle: bulletStyle,
                    isPushToTalk: isPushToTalk,
                    enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
                )
            }
            qualityInUseCount += 1
            defer {
                qualityInUseCount -= 1
                touchQualityActivity()
            }
            let proofreadPrompt = Self.composeMLXProofreadSystemPrompt(
                mode: mode,
                qualityPromptSelected: true,
                contextBackend: Self.contextBackend(for: mode, usesQualityModel: true),
                contextVocabulary: contextVocabulary,
                contextAppName: contextAppName,
                contextScenario: contextScenario
            ) ?? TouchUpPrompts.proofread
            let replacementStructs = replacements.map {
                TouchUpProcessor.Replacement(
                    original: $0.original, replacement: $0.replacement
                )
            }
            return try await executeMLXTouchUp(MLXTouchUpExecutionRequest(
                text: scrubbedInput,
                replacements: replacementStructs,
                lightModel: quality,
                targetModel: quality,
                reportedModelUsed: .quality,
                proofreadPrompt: proofreadPrompt,
                workloadClass: workloadClass,
                contextScenario: contextScenario,
                structureMode: structureMode,
                bulletStyle: bulletStyle,
                isPushToTalk: isPushToTalk,
                enableLegacySpokenPunctuation: enableLegacySpokenPunctuation,
                fallbackReasonOverride: nil
            ))
        }
    }
}

// MARK: - LLM Model Info

/// Information about a model's status (renamed from ModelInfo to avoid collision with APITypes.ModelInfo)
public struct LLMModelInfo: Sendable {
    public let type: LLMModelType
    public let isLoaded: Bool
    public let isCached: Bool

    public init(type: LLMModelType, isLoaded: Bool, isCached: Bool) {
        self.type = type
        self.isLoaded = isLoaded
        self.isCached = isCached
    }
}
