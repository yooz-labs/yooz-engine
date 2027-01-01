// MLXLLMBackend.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import os.log
import YoozGuard

#if canImport(MLXLMCommon)
import MLX
import MLXLMCommon
#endif

#if canImport(MLXHuggingFace)
import HuggingFace
import MLXHuggingFace
import Tokenizers
#endif

let mlxLLMBackendLogger = Logger(subsystem: "live.yooz.engine", category: "MLXLLMBackend")

#if canImport(MLXLMCommon)
/// Per-generate-call result captured inside the `container.perform`
/// closure and returned to the actor for post-processing. Lifted into a
/// struct so the closure return type stays under the swiftlint
/// `large_tuple` cap.
private struct GenerateResult {
    let text: String
    let kvSnapshot: CachedPromptKVSnapshot?
    let shouldInvalidateSnapshot: Bool
    let invalidatedKey: PromptKVSlotKey?
    /// Why generation stopped, from the stream's `.info` frame. nil only if
    /// the stream never emitted one (shouldn't happen in practice, but the
    /// property is optional rather than defaulted so a missing `.info`
    /// frame is visible instead of silently reading as `.stop`).
    let stopReason: GenerateStopReason?
    let metrics: MLXGenerateMetrics
}
#endif

/// MLX-Swift backend for Yooz LLM models.
/// Pulls model weights from Hugging Face on first load (cached under
/// `~/.cache/huggingface/hub/`). Implements system-prompt KV cache
/// optimisation to skip re-computing the system prompt tokens on
/// subsequent calls with the same system prompt.
actor MLXLLMBackend: LLMBackend {

    // MARK: - Properties

    let identifier: String
    let modelType: LLMModelType

    /// Whether a model is loaded and ready for generation.
    private(set) var isLoaded = false

    /// Download progress (0.0 to 1.0). First-run downloads stream from
    /// Hugging Face via `ByteProgressMLXDownloader`; cached snapshots
    /// jump straight to 1.0.
    private(set) var downloadProgress: Double = 0
    private var activeDownloadGeneration: UInt64 = 0
    private var isDownloadActive = false

    private let bundleIdentifier: String
    let localDirectoryOverride: URL?

    /// Coalesces concurrent `load()` calls across actor suspension points so
    /// two callers never race `loadModelContainer(...)` or double-register
    /// `.touchUp` in `MLXResidency.shared`. Waiter IDs ensure caller task
    /// cancellation forwards to `inFlightLoadTask` once no active waiters remain.
    private var inFlightLoadTask: Task<Void, Error>?
    private var inFlightLoadID: UInt64 = 0
    private var inFlightLoadWaiterIDs: Set<UUID> = []

    #if canImport(MLXLMCommon)
    var modelContainer: ModelContainer?

    /// Byte-budgeted multi-slot Hot-KV LRU (`<= 192 MiB`, default 3 slots),
    /// keyed by `(modelId, adapterId, systemPromptSHA256, tokenCount)`.
    var promptKVCache = HotKVSnapshotCache<CachedPromptKVSnapshot>()

    /// Reusable runtime multi-adapter registry (`"vanilla"` + named BF16 adapters).
    let loraRegistry = LoRAAdapterRegistry()

    /// Why the most recent `generate()` call's stream stopped (engine#279
    /// review — a `.length` stop is a silent truncation otherwise). Internal
    /// visibility only: not part of `LLMBackend`, a test-only seam reached
    /// via `@testable import LLMModule` rather than a public API change.
    private(set) var lastStopReason: GenerateStopReason?

    /// Internal metrics from the most recent `generate()` call (reached via `@testable import LLMModule`).
    private(set) var lastGenerateMetrics: MLXGenerateMetrics?
    #endif

    // MARK: - Initialization

    init(
        modelType: LLMModelType,
        bundleIdentifier: String = "live.yooz.engine",
        localDirectoryOverride: URL? = nil
    ) {
        self.identifier = modelType.rawValue
        self.modelType = modelType
        self.bundleIdentifier = bundleIdentifier
        self.localDirectoryOverride = localDirectoryOverride
    }

    // MARK: - LLMBackend Protocol

    /// Apply an `MLXResidency` directive to the process-global MLX cache knobs.
    /// The only place this backend mutates `MLX.Memory`.
    static func applyGlobalResidency(_ directive: MLXResidencyDirective) {
        Memory.cacheLimit = directive.cacheLimitBytes
        if directive.flush {
            Memory.clearCache()
        }
    }

    private func applyResidency(_ directive: MLXResidencyDirective) {
        Self.applyGlobalResidency(directive)
    }

    func load() async throws {
        guard !isLoaded else { return }
        try Task.checkCancellation()

        let task: Task<Void, Error>
        let loadID: UInt64
        if let existing = inFlightLoadTask {
            task = existing
            loadID = inFlightLoadID
        } else {
            inFlightLoadID &+= 1
            let newID = inFlightLoadID
            inFlightLoadWaiterIDs.removeAll()
            let newTask = Task { [self] in
                do {
                    try await self.performLoad()
                    self.clearInFlightLoad(id: newID)
                } catch {
                    self.clearInFlightLoad(id: newID)
                    throw error
                }
            }
            inFlightLoadTask = newTask
            task = newTask
            loadID = newID
        }

        let waiterID = UUID()
        inFlightLoadWaiterIDs.insert(waiterID)
        defer { removeLoadWaiter(waiterID, for: loadID) }

        try await withTaskCancellationHandler {
            try await task.value
        } onCancel: {
            Task { await self.cancelLoadWaiter(waiterID, for: loadID) }
        }
        try Task.checkCancellation()
    }

    private func clearInFlightLoad(id: UInt64) {
        guard inFlightLoadID == id else { return }
        inFlightLoadTask = nil
        inFlightLoadWaiterIDs.removeAll()
    }

    private func removeLoadWaiter(_ waiterID: UUID, for loadID: UInt64) {
        guard inFlightLoadID == loadID else { return }
        inFlightLoadWaiterIDs.remove(waiterID)
    }

    private func cancelLoadWaiter(_ waiterID: UUID, for loadID: UInt64) {
        guard inFlightLoadID == loadID else { return }
        inFlightLoadWaiterIDs.remove(waiterID)
        if inFlightLoadWaiterIDs.isEmpty {
            inFlightLoadTask?.cancel()
        }
    }

    private func performLoad() async throws {
        guard !isLoaded else { return }

        // Keep the hosting process alive for the whole download+load
        // (engine#286): in the nested-XPC packaging, launchd idle-exits the
        // service on TRANSACTION count, not open connections — once the
        // consumer's event stream closes (Settings window closed), a
        // detached multi-GB download with no activity token dies with the
        // process. Ended in the defer on every exit path (success, throw,
        // cancellation). Harmless in-process / loopback: it just also
        // disables sudden/automatic termination there for the duration.
        let keepAlive = ProcessInfo.processInfo.beginActivity(
            options: [.automaticTerminationDisabled, .suddenTerminationDisabled],
            reason: "LLM model download/load: \(modelType.rawValue)"
        )
        defer { ProcessInfo.processInfo.endActivity(keepAlive) }

        // Register this LLM/TouchUp model as resident and size MLX's global
        // buffer cache to the sum across resident categories (per-category
        // budget x category count). Replaces the prior unilateral 512 MB cap,
        // which starved a coexisting STT model's scratch. A load only grows the
        // budget, so `register` never flushes. Applied here (a real load path)
        // rather than at process start so it never touches the Metal allocator
        // in the non-GPU structural tests. Rolled back in every failure path
        // below so a failed load never leaves a phantom-resident category. See
        // `EngineCore.MLXResidency`.
        applyResidency(MLXResidency.shared.register(.touchUp))

        #if canImport(MLXLMCommon) && canImport(MLXHuggingFace)
        // Prefer a locally-bundled/preinstalled snapshot (zero-download), else a
        // Hugging Face fetch. mlx-swift-lm's resolver short-circuits the
        // downloader for a `.directory` configuration, so the `#hubDownloader()`
        // passed below is never invoked for a bundled model — no HF round-trip
        // and no second on-disk copy. (Mirrors the STT bundle/local resolver.)
        let configuration: ModelConfiguration
        var resolvedBaseHFRepoID: String?
        var resolvedQualityPlan: QualityLoadPlan?
        var resolvedQualitySharedPlan: (
            touchUp: QualityArtifactSource,
            structure: QualityArtifactSource?
        )?

        if modelType == .yoozQuality {
            let qualityPlan = Self.resolveQualityLoadPlan(localDirectoryOverride: localDirectoryOverride)
            resolvedQualityPlan = qualityPlan
            switch qualityPlan {
            case .sharedBase(let base, let touchUpAdapter, let structureAdapter):
                switch base {
                case .localDirectory(let dir):
                    mlxLLMBackendLogger.info("Loading yooz-quality shared base from local dir \(dir.path)")
                    configuration = ModelConfiguration(directory: dir)
                case .huggingFace(let id):
                    mlxLLMBackendLogger.info("Loading yooz-quality shared base from HF \(id)...")
                    configuration = ModelConfiguration(id: id)
                    resolvedBaseHFRepoID = id
                }
                resolvedQualitySharedPlan = (touchUp: touchUpAdapter, structure: structureAdapter)
            case .legacyFused(let source):
                switch source {
                case .localDirectory(let dir):
                    mlxLLMBackendLogger.info("Loading model \(self.modelType.rawValue) from local dir \(dir.path)")
                    configuration = ModelConfiguration(directory: dir)
                case .huggingFace(let id):
                    mlxLLMBackendLogger.info("Loading model \(self.modelType.rawValue) from HF \(id)...")
                    configuration = ModelConfiguration(id: id)
                    resolvedBaseHFRepoID = id
                }
            }
        } else if let localDirectoryOverride {
            mlxLLMBackendLogger.info("Loading model \(self.modelType.rawValue) from local override \(localDirectoryOverride.path)")
            configuration = ModelConfiguration(directory: localDirectoryOverride)
        } else if let localDir = Self.bundledModelDirectory(for: modelType) {
            mlxLLMBackendLogger.info("Loading model \(self.modelType.rawValue) from bundled dir \(localDir.path)")
            configuration = ModelConfiguration(directory: localDir)
        } else {
            let hfID = modelType.huggingFaceID
            mlxLLMBackendLogger.info("Loading model \(self.modelType.rawValue) from HF \(hfID)...")
            configuration = ModelConfiguration(id: hfID)
            resolvedBaseHFRepoID = hfID
        }

        activeDownloadGeneration &+= 1
        var currentDownloadGeneration = activeDownloadGeneration
        isDownloadActive = true
        downloadProgress = 0

        do {
            defer {
                if activeDownloadGeneration == currentDownloadGeneration {
                    isDownloadActive = false
                    activeDownloadGeneration &+= 1
                }
            }

            let loadedContainer: ModelContainer?
            do {
                loadedContainer = try await loadContainerAndBindAdapters(
                    configuration: configuration,
                    resolvedQualitySharedPlan: resolvedQualitySharedPlan,
                    downloadGeneration: currentDownloadGeneration
                )
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                if let qualityPlan = resolvedQualityPlan,
                   let fallbackPlan = Self.resolveOfflineLegacyFallbackPlan(failedPlan: qualityPlan),
                   case .legacyFused(.localDirectory(let legacyDir)) = fallbackPlan {
                    try Task.checkCancellation()
                    mlxLLMBackendLogger.warning(
                        """
                        Shared-base Quality load failed (\(error.localizedDescription)); \
                        falling back to locally cached legacy fused Quality at \(legacyDir.path)
                        """
                    )
                    loraRegistry.resetModelBinding()
                    for id in loraRegistry.registeredAdapterIDs {
                        _ = try? loraRegistry.unregisterAdapter(id: id)
                    }
                    activeDownloadGeneration &+= 1
                    currentDownloadGeneration = activeDownloadGeneration
                    downloadProgress = 0
                    resolvedBaseHFRepoID = nil
                    loadedContainer = try await loadContainerAndBindAdapters(
                        configuration: ModelConfiguration(directory: legacyDir),
                        resolvedQualitySharedPlan: nil,
                        downloadGeneration: currentDownloadGeneration
                    )
                } else {
                    throw error
                }
            }

            try Task.checkCancellation()
            guard let loadedContainer else {
                applyResidency(MLXResidency.shared.unregister(.touchUp))
                return
            }
            modelContainer = loadedContainer
            isLoaded = true
            // A bundled (`.directory`) load never fires the HF progress handler,
            // so pin progress to 1.0 on success — otherwise a consumer that gates
            // readiness on `downloadProgress >= 1` (rather than `isLoaded`) stalls.
            downloadProgress = 1
            mlxLLMBackendLogger.info("Model \(self.modelType.rawValue) loaded successfully")

            // Best-effort: after an HF fetch, collapse superseded snapshots so
            // repeated model updates don't stack multi-GB snapshots on disk
            // (the disk-hygiene contract; see EngineCore.ModelStore). Skipped for
            // a bundled `.directory` load (writes no hub snapshot). Never blocks
            // or fails the load — the current `refs/main` snapshot is preserved.
            if let hfID = resolvedBaseHFRepoID,
               let repoDir = ModelCacheDescriptor.hubRepoDirName(
                   forHuggingFaceID: hfID
               ) {
                do {
                    let reclaimed = try await ModelStore()
                        .collapseSnapshots(hfRepoDirName: repoDir)
                    if reclaimed > 0 {
                        mlxLLMBackendLogger.info(
                            "Collapsed superseded snapshots for \(self.modelType.rawValue): reclaimed \(reclaimed) bytes"
                        )
                    }
                } catch {
                    mlxLLMBackendLogger.debug(
                        "Post-load snapshot collapse failed for \(self.modelType.rawValue): \(error.localizedDescription) (non-fatal)"
                    )
                }
            }
        } catch is CancellationError {
            if activeDownloadGeneration == currentDownloadGeneration {
                isDownloadActive = false
                activeDownloadGeneration &+= 1
                downloadProgress = 0
            }
            applyResidency(MLXResidency.shared.unregister(.touchUp))
            throw CancellationError()
        } catch let error as LLMError {
            if activeDownloadGeneration == currentDownloadGeneration {
                isDownloadActive = false
                activeDownloadGeneration &+= 1
                downloadProgress = 0
            }
            // Roll back the registration above: no model became resident, so
            // balance `register(.touchUp)` to keep the resident set (and the
            // flush-when-empty signal) accurate. The rollback flushes only if
            // no other MLX category remains, so it never evicts a coexisting
            // STT model's warm buffers.
            applyResidency(MLXResidency.shared.unregister(.touchUp))
            throw error
        } catch {
            if activeDownloadGeneration == currentDownloadGeneration {
                isDownloadActive = false
                activeDownloadGeneration &+= 1
                downloadProgress = 0
            }
            mlxLLMBackendLogger.error("Failed to load model: \(error.localizedDescription)")
            applyResidency(MLXResidency.shared.unregister(.touchUp))
            throw LLMError.loadFailed(error.localizedDescription)
        }
        #else
        mlxLLMBackendLogger.error("MLXLMCommon / MLXHuggingFace not available")
        applyResidency(MLXResidency.shared.unregister(.touchUp))
        throw LLMError.notAvailable("MLX framework not linked. Please rebuild with mlx-swift-lm package.")
        #endif
    }

    func unload() {
        inFlightLoadTask?.cancel()
        inFlightLoadTask = nil
        inFlightLoadWaiterIDs.removeAll()
        let wasLoaded = isLoaded
        #if canImport(MLXLMCommon)
        modelContainer = nil
        promptKVCache.removeAll()
        loraRegistry.resetModelBinding()
        lastGenerateMetrics = nil
        #endif
        isLoaded = false
        isDownloadActive = false
        activeDownloadGeneration &+= 1
        downloadProgress = 0
        // Release this model's residency. Trims the global cache budget to the
        // categories still resident; the freed weight/KV buffers are returned
        // to the OS by the flush — but only when no MLX category is left
        // resident, so unloading an LLM tier never evicts a coexisting STT
        // model's warm buffers (the cross-category stomp this epic fixes). When
        // another category is still resident the lowered limit reclaims the
        // parked buffers on its next allocation. Guarded on `wasLoaded` so
        // unloading a tier that never loaded does not touch the Metal allocator
        // (which faults where `default.metallib` is absent, e.g. `swift test`).
        if wasLoaded {
            applyResidency(MLXResidency.shared.unregister(.touchUp))
        }
        mlxLLMBackendLogger.info("Model \(self.modelType.rawValue) unloaded")
    }

    /// Clear the cache ONLY if this backend is currently resident, reporting
    /// whether it did.
    ///
    /// The two-step `isLoaded` check followed by `clearSession()` is not safe
    /// from an actor's caller: each is a separate hop, and a concurrent
    /// `unload()` landing between them makes the caller report "cache dropped,
    /// weights still resident" for a tier that was in fact fully unloaded --
    /// which is precisely the distinction `/v1/llm/clear-cache` exists to
    /// make (engine#299). Both halves are synchronous, so doing them in one
    /// hop closes the window entirely.
    @discardableResult
    func clearSessionIfLoaded() -> Bool {
        guard isLoaded else { return false }
        clearSession()
        return true
    }

    /// Clear the cached system prompt KV state, forcing re-computation on the next call.
    func clearSession() {
        #if canImport(MLXLMCommon)
        promptKVCache.removeAll()
        #endif
        mlxLLMBackendLogger.debug("Prompt cache cleared")
    }

    #if canImport(MLXLMCommon)
    func isCurrentContainer(_ container: ModelContainer) -> Bool {
        isLoaded && modelContainer === container
    }
    #endif

    // MARK: - Sampling constants (engine#279 review: named so tests can pin them)

    /// Greedy decoding (ArgMaxSampler, see Evaluate.swift:148-160): deterministic
    /// output for identical dictation is a feature here, and it removes sampling
    /// variance as a corruption source.
    /// Variables handed to the tokenizer's chat template (engine#312).
    ///
    /// `enable_thinking: false` is the load-bearing one. It is a TEMPLATE
    /// variable, not a prompt convention — Qwen3.5-family templates read it to
    /// decide whether to append a `<think>` generation prompt, and default it to
    /// TRUE when it is undefined. Leaving it unset therefore put every such
    /// model into thinking mode, which a `/no_think` prefix in the prompt text
    /// cannot undo: that is text the model reads, not a variable the template
    /// branches on.
    ///
    /// Applies to every model served here. Reasoning is pure latency for this
    /// engine's workloads — a proofread or a short structured verdict — and the
    /// consumer-side timeout budget assumes it is off.
    static let templateContext: [String: any Sendable] = ["enable_thinking": false]

    static let touchUpTemperature: Float = 0

    /// Mild on purpose: the repetition-penalty ring buffer is prompt-seeded, so
    /// it also taxes legitimate copying in this copy-heavy proofreading task.
    /// 1.1 is enough to break a clause-loop attractor (the penalty compounds
    /// across a whole repeated clause) without measurably discouraging correct
    /// single-token copies at near-greedy sampling. Validated by this PR's eval
    /// harness (pre/post-Stage-1 runs).
    static let touchUpRepetitionPenalty: Float = 1.1

    /// Covers clause-loop spans without penalizing tokens far outside the loop.
    static let touchUpRepetitionContextSize = 64

    /// maxTokens sized off the USER-only token count (the system-prompt
    /// boundary is computed a few lines below `generate()`'s call site, via
    /// the KV-cache probe), floored at 160. Undersizing truncates legitimate
    /// output — a plausible contributor to the observed content-drop
    /// corruption — while a generous cap costs nothing: generation still
    /// stops at EOS, and the cap only guards against a genuine runaway. +64
    /// covers headroom for expansion (spoken numbers -> digits, contractions,
    /// punctuation) beyond a token-for-token rewrite. Sizing off the full
    /// [system, user] token count instead (an earlier version of this
    /// function did) gave short dictations a 3-5x larger runaway ceiling than
    /// needed, since the ~250-420-token system prompt dwarfed the actual user
    /// content. Pure function so tests can pin the boundary directly.
    static func computeMaxTokens(userTokenCount: Int) -> Int {
        max(160, userTokenCount + 64)
    }

    func generate(
        prompt: String,
        systemPrompt: String,
        workloadClass: MLXWorkloadClass = .background,
        postProcess: Bool = true
    ) async throws -> String {
        #if canImport(MLXLMCommon)
        let activeAdapter = loraRegistry.currentActiveAdapterID
        #else
        let activeAdapter = "vanilla"
        #endif
        return try await generate(
            prompt: prompt,
            systemPrompt: systemPrompt,
            workloadClass: workloadClass,
            postProcess: postProcess,
            adapterId: activeAdapter
        )
    }

    func generate(
        prompt: String,
        systemPrompt: String,
        workloadClass: MLXWorkloadClass = .background,
        postProcess: Bool = true,
        adapterId: String?
    ) async throws -> String {
        #if canImport(MLXLMCommon)
        let resolvedAdapter = adapterId ?? loraRegistry.currentActiveAdapterID
        #else
        let resolvedAdapter = adapterId ?? "vanilla"
        #endif
        return try await generate(
            prompt: prompt,
            systemPrompt: systemPrompt,
            workloadClass: workloadClass,
            postProcess: postProcess,
            adapterId: resolvedAdapter
        )
    }

    func generate(
        prompt: String,
        systemPrompt: String,
        workloadClass: MLXWorkloadClass = .background,
        postProcess: Bool = true,
        adapterId: String
    ) async throws -> String {
        // Unconditional zero-trust Yooz Guard scrubbing BEFORE model load
        // checks, GPU admission gate, tokenization, or KV cache mutations.
        // Zero bypass flags exist in any build configuration.
        let scrubbed = try YoozGuardMiddleware.scrubLocalLLM(
            prompt: prompt,
            systemPrompt: systemPrompt
        )
        let safePrompt = scrubbed.prompt
        let safeSystemPrompt = scrubbed.systemPrompt

        guard isLoaded else {
            throw LLMError.notLoaded
        }

        #if canImport(MLXLMCommon)
        guard let container = modelContainer else {
            throw LLMError.notLoaded
        }

        var phase = "setup"
        let totalStart = ContinuousClock.now
        // Anchor for this generation's shared aging budget (engine#228):
        // every gate checkpoint below passes this instant so the whole
        // generation defers at most one `agingInterval` total under
        // sustained interactive load, instead of paying the ceiling once
        // per token batch.
        let admissionWorkStart = ContinuousClock.now
        do {
            // GPU admission (engine#228): a background submission (TouchUp
            // generation, raw `/v1/llm/generate`) checks the gate before
            // doing any GPU work, so it queues/yields to a concurrently
            // active interactive workload (a live streaming STT session)
            // instead of contending for the GPU — the whisper#263 evidence.
            // Interactive calls skip the gate: they are never expected to
            // wait behind another submission.
            if workloadClass == .background {
                try await MLXAdmissionGate.shared.checkpoint(
                    workStartedAt: admissionWorkStart
                )
            }

            let promptSHA256 = EngineConfig.sha256Hex(safeSystemPrompt)
            let modelId = modelType.rawValue

            let messages: [Chat.Message] = [
                .system(safeSystemPrompt),
                .user(safePrompt)
            ]
            // `enable_thinking` is a CHAT-TEMPLATE variable, not a prompt
            // convention: Qwen3.5 templates read it to decide whether to append a
            // `<think>` generation prompt, and default it to TRUE when undefined.
            // Never setting it left the render in thinking mode for every model
            // whose template supports it (engine#312) -- a `/no_think` text prefix
            // cannot undo that, because it is text, not a template variable.
            let userInput = UserInput(chat: messages, additionalContext: Self.templateContext)
            let fullInput = try await container.prepare(input: userInput)
            let fullTokens = fullInput.text.tokens
            let fullTokenIDs = fullTokens.asArray(Int.self)

            let matchedSnapshot: CachedPromptKVSnapshot?
            let coldPrefix: PreparedSystemPrefix?

            if let existing = promptKVCache.lookup(
                modelId: modelId,
                adapterId: adapterId,
                promptSHA256: promptSHA256,
                systemPrompt: safeSystemPrompt,
                fullTokenIDs: fullTokenIDs
            ) {
                matchedSnapshot = existing
                coldPrefix = nil
            } else if let computed = try await prepareSystemPrefix(systemPrompt: safeSystemPrompt, using: container),
                      fullTokenIDs.count > computed.tokenCount,
                      Array(fullTokenIDs[..<computed.tokenCount]) == computed.prefixTokenIDs {
                matchedSnapshot = nil
                coldPrefix = computed
            } else {
                matchedSnapshot = nil
                coldPrefix = nil
            }

            let sysCount = matchedSnapshot?.tokenCount ?? coldPrefix?.tokenCount ?? 0
            // Size maxTokens off the USER-only portion (see `computeMaxTokens`'s doc for why).
            let userTokenCount = fullTokens.size - sysCount
            let maxTokens = Self.computeMaxTokens(userTokenCount: userTokenCount)

            let params = GenerateParameters(
                maxTokens: maxTokens,
                // topP is inert under temperature 0 (sampler() checks
                // temperature first) so it is dropped rather than kept as
                // dead configuration.
                temperature: Self.touchUpTemperature,
                repetitionPenalty: Self.touchUpRepetitionPenalty,
                repetitionContextSize: Self.touchUpRepetitionContextSize
            )

            let inputForModel: LMInput
            if sysCount > 0 {
                let userTokens = fullTokens[sysCount...]
                inputForModel = LMInput(text: .init(tokens: userTokens))
            } else {
                inputForModel = fullInput
            }

            phase = "generation"

            let result: GenerateResult = try await container.perform { (context: ModelContext) in
                guard await self.isCurrentContainer(container) else {
                    throw LLMError.notLoaded
                }
                let gpuStart = ContinuousClock.now
                let previousAdapter = self.loraRegistry.currentActiveAdapterID
                try self.loraRegistry.activate(adapterId: adapterId, on: context.model)
                defer {
                    if previousAdapter != adapterId {
                        try? self.loraRegistry.activate(adapterId: previousAdapter, on: context.model)
                    }
                }

                let resolution = Self.resolvePrefixCacheForGeneration(
                    PrefixRestoreInput(
                        matchedSnapshot: matchedSnapshot,
                        coldPrefix: coldPrefix,
                        sysCount: sysCount
                    ),
                    makeFreshCache: { context.model.newCache(parameters: params) },
                    prefillColdPrefix: { prefix in
                        let spec = PrefixSnapshotSpec(
                            prefix: prefix,
                            modelId: modelId,
                            adapterId: adapterId,
                            systemPrompt: safeSystemPrompt,
                            systemPromptSHA256: promptSHA256,
                            parameters: params
                        )
                        return Self.prefillPrefixAndSnapshot(spec: spec, context: context)
                    }
                )
                let cache = resolution.cache
                let capturedSnapshot = resolution.capturedSnapshot
                let usedCached = resolution.usedCached
                let attentionOffsetsAfterPrefix = cache.filter(\.isTrimmable).map(\.offset)
                let trimmableCount = attentionOffsetsAfterPrefix.count
                let nonTrimmableCount = cache.count - trimmableCount
                let effectiveInput = resolution.usesFullPrompt ? fullInput : inputForModel

                let iterator = try TokenIterator(
                    input: effectiveInput,
                    model: context.model,
                    cache: cache,
                    parameters: params
                )
                let (stream, genTask) = MLXLMCommon.generateTask(
                    promptTokenCount: effectiveInput.text.tokens.size,
                    modelConfiguration: context.configuration,
                    tokenizer: context.tokenizer,
                    iterator: iterator
                )

                var text = ""
                var stopReason: GenerateStopReason?
                var completion: GenerateCompletionInfo?
                var firstChunkInstant: ContinuousClock.Instant?
                try await withTaskCancellationHandler {
                    do {
                        for await generation in stream {
                            // Chunk-level yielding (engine#228): re-check the gate
                            // between token batches so an in-flight background
                            // generation pauses if an interactive workload becomes
                            // active mid-generation, rather than only queuing at
                            // submission time. Fast no-op path when no interactive
                            // workload is active (the common case). `workStartedAt`
                            // shares one aging budget across all this generation's
                            // checkpoints — see `MLXAdmissionGate.checkpoint`.
                            if workloadClass == .background {
                                try await MLXAdmissionGate.shared.checkpoint(
                                    workStartedAt: admissionWorkStart
                                )
                            }
                            // ml-explore `Generation.chunk` carries the decoded String.
                            if case let .chunk(chunk) = generation {
                                if firstChunkInstant == nil {
                                    firstChunkInstant = .now
                                }
                                text += chunk
                            } else if case let .info(completionInfo) = generation {
                                // `.length` means the maxTokens cap was hit — a silent
                                // truncation (possibly mid-JSON) if this went
                                // unlogged (engine#279 review). `.stop`/`.cancelled`
                                // are the expected, unremarkable paths.
                                completion = completionInfo
                                stopReason = completionInfo.stopReason
                                if completionInfo.stopReason == .length {
                                    let generated = completionInfo.generationTokenCount
                                    let promptTokens = completionInfo.promptTokenCount
                                    mlxLLMBackendLogger.warning(
                                        "Generation hit maxTokens cap: \(generated)/\(promptTokens) tokens (cap=\(maxTokens))"
                                    )
                                }
                            }
                        }
                        // Ensure the GPU generation task is quiescent before releasing `container.perform`.
                        _ = await genTask.value
                        try Task.checkCancellation()
                    } catch {
                        genTask.cancel()
                        _ = await genTask.value
                        throw error
                    }
                } onCancel: {
                    genTask.cancel()
                }

                let ttftMs = gpuStart.duration(to: firstChunkInstant ?? .now).millisecondsDouble
                let totalMs = gpuStart.duration(to: .now).millisecondsDouble
                let firstOffsetAfterGen = cache.first?.offset ?? 0
                let genTokens = completion?.generationTokenCount ?? 0
                let promptToks = completion?.promptTokenCount ?? effectiveInput.text.tokens.size
                let genTimeMs = (completion?.generateTime ?? 0) * 1000.0
                let tokPerSec = completion?.tokensPerSecond ?? 0
                let metrics = MLXGenerateMetrics(
                    adapterId: adapterId,
                    usedCachedPrefix: usedCached,
                    prefixTokenCount: sysCount,
                    userTokenCount: userTokenCount,
                    promptTokenCount: promptToks,
                    generationTokenCount: genTokens,
                    ttftMs: ttftMs,
                    generateTimeMs: genTimeMs,
                    tokensPerSecond: tokPerSec,
                    totalMs: totalMs,
                    layerCount: cache.count,
                    trimmableLayerCount: trimmableCount,
                    nonTrimmableLayerCount: nonTrimmableCount,
                    attentionOffsetsAfterPrefix: attentionOffsetsAfterPrefix,
                    firstLayerOffsetAfterGeneration: firstOffsetAfterGen,
                    hasValidSnapshotAfterGenerate: false
                )

                // Never drop a valid pre-user snapshot just because MambaCache cannot be trimmed post-hoc.
                return GenerateResult(
                    text: text,
                    kvSnapshot: capturedSnapshot,
                    shouldInvalidateSnapshot: resolution.shouldInvalidateSnapshot,
                    invalidatedKey: resolution.shouldInvalidateSnapshot ? matchedSnapshot?.slotKey : nil,
                    stopReason: stopReason,
                    metrics: metrics
                )
            }

            lastStopReason = result.stopReason
            var finalMetrics = result.metrics
            if isLoaded, modelContainer === container {
                let retained = applySnapshotOutcome(
                    snapshot: result.kvSnapshot,
                    shouldInvalidate: result.shouldInvalidateSnapshot,
                    invalidatedKey: result.invalidatedKey
                )
                finalMetrics.hasValidSnapshotAfterGenerate = retained
            }
            lastGenerateMetrics = finalMetrics

            let elapsedMs = Int(totalStart.duration(to: .now).millisecondsDouble)
            mlxLLMBackendLogger.debug("Generation complete, got \(result.text.count) chars in \(elapsedMs)ms")
            // `postProcess` is PROOFREADING salvage, and it is wrong for any
            // other workload (engine#312). Its commentary branch treats a reply
            // opening with "i'm sorry"/"i apologize" as chatter and, failing to
            // extract prose from it, returns the ORIGINAL INPUT -- which is
            // right for touch-up ("nothing to correct here") and catastrophic
            // for a structured verdict: a model politely declining a fork bomb
            // came back to the caller as an exact echo of the command, so a
            // refusal was indistinguishable from an answer.
            //
            // Raw `/v1/llm/generate` therefore opts out and receives what the
            // model actually produced, including nothing at all.
            guard postProcess else { return result.text }
            return postProcessResponse(result.text, originalInput: safePrompt)
        } catch let error as GuardError {
            throw error
        } catch is CancellationError {
            // Task cancellation (client disconnect, caller teardown) is not a
            // model fault: rethrow it typed instead of wrapping it into
            // `generationFailed`, so callers and error-rate triage can tell
            // "the caller went away while queued at the admission gate /
            // mid-generation" apart from a real MLX/tokenizer failure. The
            // gate's `checkpoint()` is the newest cancellation source here
            // (engine#228). Debug-level log on purpose — this is not a fault.
            //
            // Do not destroy an already-verified pre-user prefix snapshot on cancellation:
            // the snapshot never observed user tokens from this cancelled request.
            mlxLLMBackendLogger.debug("Generation cancelled during \(phase)")
            throw CancellationError()
        } catch let error as LoRAAdapterRegistryError {
            mlxLLMBackendLogger.warning("LoRA adapter error during \(phase): \(error.localizedDescription)")
            throw error
        } catch {
            promptKVCache.removeAll()
            mlxLLMBackendLogger.error("Generation failed during \(phase): \(error.localizedDescription)")
            throw LLMError.generationFailed("[\(phase)] \(error.localizedDescription)")
        }
        #else
        throw LLMError.notAvailable("MLX framework not linked")
        #endif
    }

    // MARK: - Progress

    func setDownloadProgress(_ value: Double, generation: UInt64) {
        guard isDownloadActive, generation == activeDownloadGeneration else { return }
        let clamped = min(max(value, 0.0), 1.0)
        guard clamped > downloadProgress else { return }
        downloadProgress = clamped
        mlxLLMBackendLogger.debug("Download progress: \(Int(clamped * 100))%")
    }
}

// MARK: - Factory

extension MLXLLMBackend {
    /// Single factory for every catalogued model (engine#303) — the former
    /// `createLight()` / `createQuality()` shortcuts collapsed into this,
    /// since both did nothing beyond calling this with a fixed `type`.
    static func create(
        for type: LLMModelType,
        bundleIdentifier: String = "live.yooz.engine",
        localDirectoryOverride: URL? = nil
    ) -> MLXLLMBackend {
        return MLXLLMBackend(
            modelType: type,
            bundleIdentifier: bundleIdentifier,
            localDirectoryOverride: localDirectoryOverride
        )
    }
}

// MARK: - SessionResettable

/// Per-recording-session reset boundary (engine issue #114).
///
/// Since ENG-602, verified pre-user prefix KV snapshots (`0..<sysOnlyTokenCount`)
/// never observe user or assistant tokens and are retained across recording
/// boundaries unless `YOOZ_TOUCHUP_PREWARM_ENABLED=0` or
/// `YOOZ_TOUCHUP_CLEAR_PREFIX_ON_RESET=1`.
extension MLXLLMBackend: SessionResettable {
    func resetForNewSession() async {
        #if canImport(MLXLMCommon)
        if !EngineConfig.isTouchUpPrewarmEnabled()
            || EngineConfig.shouldClearPrefixOnSessionReset() {
            clearSession()
        } else {
            promptKVCache.removeUnverified()
        }
        #endif
    }
}
