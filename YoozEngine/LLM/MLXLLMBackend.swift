// MLXLLMBackend.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import CryptoKit
import EngineCore
import Foundation
import os.log

#if canImport(MLXLMCommon)
import MLX
import MLXLMCommon
#endif

#if canImport(MLXHuggingFace)
import MLXHuggingFace
// `#huggingFaceTokenizerLoader()` expands into code that calls
// `Tokenizers.AutoTokenizer.from(modelFolder:)` and `HuggingFace.HubClient`
// constructors, so both modules must be in scope at the call site.
import Tokenizers
import HuggingFace
#endif

private let logger = Logger(subsystem: "live.yooz.engine", category: "MLXLLMBackend")

#if canImport(MLXLMCommon)
/// Verified pre-user prefix KV snapshot keyed by `(modelId, adapterId, systemPromptSHA256, tokenCount)`.
/// Captured strictly after prefix-only prefill (BEFORE any user/assistant tokens) as
/// evaluated row-contiguous `MLXArray` tensors. Note that `contiguous()` may alias the
/// underlying buffer when already row-contiguous; cross-turn isolation still holds because
/// MLX arrays are functionally immutable/COW (`KVCacheSimple` and `MambaCache` updates
/// rebind new arrays, and MLX only mutates buffers with a single reference).
///
/// Stored in `HotKVSnapshotCache` (LRU bounded by `<= 192 MiB` and `3` slots by default)
/// so multiple adapters/prompts (e.g. `vanilla:stage1`, `nava-touchup:full`,
/// `nava-touchup:standard`) stay warm simultaneously without cross-adapter contamination.
struct CachedPromptKVSnapshot: HotKVSnapshotEntry {
    let modelId: String
    let adapterId: String
    let systemPromptSHA256: String
    let systemPrompt: String
    let tokenCount: Int
    let prefixTokenIDs: [Int]
    let layerStates: [[MLXArray]]
    let estimatedBytes: Int
    let isVerifiedPreUser: Bool

    init(
        modelId: String,
        adapterId: String = LoRAAdapterRegistry.vanillaAdapterID,
        systemPromptSHA256: String,
        systemPrompt: String,
        tokenCount: Int,
        prefixTokenIDs: [Int],
        layerStates: [[MLXArray]],
        estimatedBytes: Int? = nil,
        isVerifiedPreUser: Bool
    ) {
        self.modelId = modelId
        self.adapterId = adapterId
        self.systemPromptSHA256 = systemPromptSHA256
        self.systemPrompt = systemPrompt
        self.tokenCount = tokenCount
        self.prefixTokenIDs = prefixTokenIDs
        self.layerStates = layerStates
        self.estimatedBytes = estimatedBytes ?? estimateLayerStatesBytes(layerStates)
        self.isVerifiedPreUser = isVerifiedPreUser
    }
}

/// Telemetry from the most recent `generate()` call (internal `@testable` seam for evals).
struct MLXGenerateMetrics: Sendable {
    let adapterId: String
    let usedCachedPrefix: Bool
    let prefixTokenCount: Int
    let userTokenCount: Int
    let promptTokenCount: Int
    let generationTokenCount: Int
    let ttftMs: Double
    let generateTimeMs: Double
    let tokensPerSecond: Double
    let totalMs: Double
    let layerCount: Int
    let trimmableLayerCount: Int
    let nonTrimmableLayerCount: Int
    let attentionOffsetsAfterPrefix: [Int]
    let firstLayerOffsetAfterGeneration: Int
    var hasValidSnapshotAfterGenerate: Bool
}

/// Prepared prefix tokenization boundary computed from `[.system, .user("_")]` vs `.user("A")`.
struct PreparedSystemPrefix {
    let tokenCount: Int
    let prefixTokenIDs: [Int]
    let prefixTokens: MLXArray
}

/// Inputs to `resolvePrefixCacheForGeneration` (grouped so parameter count stays within SwiftLint bounds).
struct PrefixRestoreInput {
    let matchedSnapshot: CachedPromptKVSnapshot?
    let coldPrefix: PreparedSystemPrefix?
    let sysCount: Int
}

/// Result of resolving whether generation can reuse a restored prefix snapshot, prefill a cold
/// prefix, or fall back to feeding the full `[system, user]` prompt in a clean cache.
struct PrefixRestoreResolution {
    let cache: [KVCache]
    let capturedSnapshot: CachedPromptKVSnapshot?
    let usedCached: Bool
    let usesFullPrompt: Bool
    let shouldInvalidateSnapshot: Bool
}

/// Metadata passed into `prefillPrefixAndSnapshot` so parameter count stays within SwiftLint bounds.
private struct PrefixSnapshotSpec {
    let prefix: PreparedSystemPrefix
    let modelId: String
    let adapterId: String
    let systemPrompt: String
    let systemPromptSHA256: String
    let parameters: GenerateParameters
}

/// Result from `runLegacyCacheOffsetProbe` confirming the shipped `cache.first?.offset` bug
/// on Qwen3.5 hybrid (`MambaCache` + `KVCacheSimple`) layers.
struct MLXLegacyCacheProbeResult: Sendable {
    let modelId: String
    let sysOnlyTokenCount: Int
    let layerCount: Int
    let mambaLayerCount: Int
    let attentionLayerCount: Int
    let layer0Type: String
    let layer0IsTrimmable: Bool
    let layer0TrimReturned: Int
    let layer0OffsetAfterGenerate: Int
    let layer0OffsetAfterTrim: Int
    let legacyTrimAmount: Int
    let legacyLogicDropsSnapshot: Bool
    let attentionOffsetsAfterGenerate: [Int]
}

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
    private let localDirectoryOverride: URL?

    /// Coalesces concurrent `load()` calls across actor suspension points so
    /// two callers never race `loadModelContainer(...)` or double-register
    /// `.touchUp` in `MLXResidency.shared`. Waiter IDs ensure caller task
    /// cancellation forwards to `inFlightLoadTask` once no active waiters remain.
    private var inFlightLoadTask: Task<Void, Error>?
    private var inFlightLoadID: UInt64 = 0
    private var inFlightLoadWaiterIDs: Set<UUID> = []

    #if canImport(MLXLMCommon)
    private var modelContainer: ModelContainer?

    /// Byte-budgeted multi-slot Hot-KV LRU (`<= 192 MiB`, default 3 slots),
    /// keyed by `(modelId, adapterId, systemPromptSHA256, tokenCount)`.
    private var promptKVCache = HotKVSnapshotCache<CachedPromptKVSnapshot>()

    /// Reusable runtime multi-adapter registry (`"vanilla"` + named BF16 adapters).
    private let loraRegistry = LoRAAdapterRegistry()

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

    /// Resolve a locally-bundled/preinstalled snapshot directory for `modelType`
    /// so a packaged app loads its embedded model with no Hugging Face fetch.
    /// Started as a mirror of `YoozSTTEngine.getModelDirectory`'s probe order
    /// but diverges since engine#284 (the app-group and nested-XPC host-app
    /// candidates below are LLM-only for now; STT is the tracked follow-up),
    /// and is keyed by `modelType.rawValue` (e.g. `yooz-quality-v3`) since
    /// multiple LLM tiers coexist. `config.json` is the readiness sentinel; a partial drop returns
    /// nil and the caller falls through to the HF path. In-process, `Bundle.main`
    /// is the host app, where whisper copies the model to
    /// `Contents/Resources/<id>/` (a folder-reference resource).
    private static func bundledModelDirectory(for modelType: LLMModelType) -> URL? {
        let id = modelType.rawValue
        var candidates: [URL] = [
            EngineConfig.modelsDirectory.appendingPathComponent(id)
        ]
        // Shared app-group models directory (engine#284): the production
        // path for a sandboxed XPC service to see the consumer app's
        // bundled model. The app seeds its bundled copy there on first
        // launch (APFS clone); both processes carry the same
        // `YoozAppGroupIdentifier` Info.plist key (the engine#227 weights
        // wiring), so the probe works identically in-process and in the
        // service.
        if let groupID = Bundle.main.object(
            forInfoDictionaryKey: "YoozAppGroupIdentifier"
        ) as? String,
            let sharedModels = AppGroupWeightsLocation.sharedModelsDirectory(
                groupIdentifier: groupID
            ) {
            candidates.append(sharedModels.appendingPathComponent(id))
        }
        if let resourcePath = Bundle.main.resourcePath {
            let resourceDir = URL(fileURLWithPath: resourcePath)
            candidates.append(
                resourceDir.appendingPathComponent("Models").appendingPathComponent(id)
            )
            candidates.append(resourceDir.appendingPathComponent(id))
        }
        candidates += hostAppResourceCandidates(
            forNestedServiceAt: Bundle.main.bundleURL, id: id
        )
        return firstModelDirectory(containingConfigIn: candidates)
    }

    /// Host-app resource candidates for a NESTED XPC service (the whisper#267
    /// packaging): inside the service, `Bundle.main` is the `.xpc` bundle at
    /// `<app>/Contents/XPCServices/<service>.xpc`, so the host app's own
    /// `Contents/Resources` — where a consumer bundles its zero-download
    /// model — is invisible to the `resourcePath` probes above and the
    /// service re-downloaded a model the app already carries (engine#284).
    /// Returns the host app's `Resources/Models/<id>` and `Resources/<id>`
    /// (same order the in-process probes use), or `[]` when `bundleURL` is
    /// not under `Contents/XPCServices/` (in-process builds, the menu-bar
    /// app, tests). Pure + static: derivation is testable without a real
    /// bundle.
    ///
    /// KNOWN LIMIT (verified live on a Release whisper build, engine#284):
    /// a SANDBOXED service is silently denied file access to the host
    /// app's Resources, so under the App Sandbox these candidates never
    /// match and the app-group seed above is the mechanism that actually
    /// fires. Kept because the probe is fail-safe by construction (a
    /// denied read just fails the `config.json` check and the caller falls
    /// through) and it makes UNSANDBOXED nested layouts — the dev
    /// harnesses — resolve the bundle with no seed step.
    static func hostAppResourceCandidates(
        forNestedServiceAt bundleURL: URL, id: String
    ) -> [URL] {
        let components = bundleURL.pathComponents
        guard components.count >= 3,
              components[components.count - 2] == "XPCServices",
              components[components.count - 3] == "Contents"
        else { return [] }
        let hostResources = bundleURL
            .deletingLastPathComponent() // XPCServices
            .deletingLastPathComponent() // Contents
            .appendingPathComponent("Resources")
        return [
            hostResources.appendingPathComponent("Models").appendingPathComponent(id),
            hostResources.appendingPathComponent(id),
        ]
    }

    /// Whether a complete copy of `modelType` ships in the app bundle (or the
    /// long-lived models directory) and therefore loads offline with no HF
    /// download. Used by the model-management layer to mark a hub copy as a
    /// reclaimable duplicate. Static + synchronous: no actor state.
    static func isBundled(_ modelType: LLMModelType) -> Bool {
        bundledModelDirectory(for: modelType) != nil
    }

    /// Pure probe (no `Bundle`/`EngineConfig` coupling, for testability): the
    /// first candidate directory that holds a COMPLETE snapshot — both
    /// `config.json` AND at least one `.safetensors` weights file — or nil.
    /// Requiring weights (matching `isModelCached`) means a partially-copied
    /// bundle (config present, weights missing) returns nil so the caller falls
    /// through to HF instead of hard-failing the load. Precedence = caller order.
    static func firstModelDirectory(containingConfigIn candidates: [URL]) -> URL? {
        let fileManager = FileManager.default
        for dir in candidates {
            guard fileManager.fileExists(
                atPath: dir.appendingPathComponent("config.json").path
            ) else { continue }
            let contents = (try? fileManager.contentsOfDirectory(
                at: dir, includingPropertiesForKeys: nil
            )) ?? []
            if contents.contains(where: { $0.pathExtension == "safetensors" }) {
                return dir
            }
        }
        return nil
    }

    // MARK: - Shared-Base 4-Bit Multi-Adapter Quality Resolution

    enum QualityArtifactSource: Equatable, Sendable {
        case localDirectory(URL)
        case huggingFace(id: String)

        static func == (lhs: QualityArtifactSource, rhs: QualityArtifactSource) -> Bool {
            switch (lhs, rhs) {
            case (.localDirectory(let lURL), .localDirectory(let rURL)):
                return lURL.resolvingSymlinksInPath().standardizedFileURL.path
                    == rURL.resolvingSymlinksInPath().standardizedFileURL.path
            case (.huggingFace(let lID), .huggingFace(let rID)):
                return lID == rID
            default:
                return false
            }
        }
    }

    enum QualityLoadPlan: Equatable, Sendable {
        case sharedBase(
            base: QualityArtifactSource,
            touchUpAdapter: QualityArtifactSource,
            structureAdapter: QualityArtifactSource?
        )
        case legacyFused(source: QualityArtifactSource)
    }

    static func firstAdapterDirectory(in candidates: [URL]) -> URL? {
        let fileManager = FileManager.default
        for dir in candidates {
            let hasConfig = fileManager.fileExists(
                atPath: dir.appendingPathComponent("adapter_config.json").path
            )
            let hasWeights = fileManager.fileExists(
                atPath: dir.appendingPathComponent("adapters.safetensors").path
            )
            if hasConfig && hasWeights {
                return dir
            }
        }
        return nil
    }

    static func cachedHubSnapshotDirectory(
        forHuggingFaceID id: String,
        hubCacheDirectory: URL = EngineConfig.huggingFaceCacheDirectory,
        validator: ([URL]) -> URL?
    ) -> URL? {
        guard let repoDirName = ModelCacheDescriptor.hubRepoDirName(forHuggingFaceID: id) else {
            return nil
        }
        let repoRoot = hubCacheDirectory.appendingPathComponent(repoDirName)
        let snapshotsRoot = repoRoot.appendingPathComponent("snapshots")
        let refsMain = repoRoot.appendingPathComponent("refs").appendingPathComponent("main")
        var candidates: [URL] = []
        if let mainHash = try? String(contentsOf: refsMain, encoding: .utf8)
            .trimmingCharacters(in: .whitespacesAndNewlines),
           !mainHash.isEmpty {
            candidates.append(snapshotsRoot.appendingPathComponent(mainHash))
        }
        if let entries = try? FileManager.default.contentsOfDirectory(
            at: snapshotsRoot, includingPropertiesForKeys: nil
        ) {
            for entry in entries.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) where !candidates.contains(entry) {
                candidates.append(entry)
            }
        }
        return validator(candidates)
    }

    static func isAdapterBundled(_ entry: LLMAdapterCatalogEntry) -> Bool {
        var candidates: [URL] = [
            EngineConfig.modelsDirectory.appendingPathComponent("adapters").appendingPathComponent(entry.id),
            EngineConfig.modelsDirectory.appendingPathComponent(entry.id),
        ]
        if let resourcePath = Bundle.main.resourcePath {
            let resourceDir = URL(fileURLWithPath: resourcePath)
            candidates.append(
                resourceDir.appendingPathComponent("Models/adapters").appendingPathComponent(entry.id)
            )
            candidates.append(
                resourceDir.appendingPathComponent("adapters").appendingPathComponent(entry.id)
            )
            candidates.append(
                resourceDir.appendingPathComponent("Models").appendingPathComponent(entry.id)
            )
            candidates.append(
                resourceDir.appendingPathComponent(entry.id)
            )
        }
        candidates += hostAppResourceCandidates(forNestedServiceAt: Bundle.main.bundleURL, id: entry.id)
        return firstAdapterDirectory(in: candidates) != nil
    }

    static func cachedAdapterDirectory(
        for entry: LLMAdapterCatalogEntry,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        hubCacheDirectory: URL = EngineConfig.huggingFaceCacheDirectory
    ) -> URL? {
        var candidates: [URL] = []
        let overrideEnvKey: String? = switch entry.id {
        case "nava-touchup": EngineConfig.navaTouchUpAdapterDirEnvVar
        case "nava-structure": EngineConfig.navaStructureAdapterDirEnvVar
        default: nil
        }
        if let overrideEnvKey,
           let rawOverride = environment[overrideEnvKey]?
               .trimmingCharacters(in: .whitespacesAndNewlines),
           !rawOverride.isEmpty {
            candidates.append(URL(fileURLWithPath: (rawOverride as NSString).expandingTildeInPath))
        }
        candidates.append(
            EngineConfig.modelsDirectory.appendingPathComponent("adapters").appendingPathComponent(entry.id)
        )
        candidates.append(
            EngineConfig.modelsDirectory.appendingPathComponent(entry.id)
        )
        if let resourcePath = Bundle.main.resourcePath {
            let resourceDir = URL(fileURLWithPath: resourcePath)
            candidates.append(
                resourceDir.appendingPathComponent("Models/adapters").appendingPathComponent(entry.id)
            )
            candidates.append(
                resourceDir.appendingPathComponent("adapters").appendingPathComponent(entry.id)
            )
            candidates.append(
                resourceDir.appendingPathComponent("Models").appendingPathComponent(entry.id)
            )
            candidates.append(
                resourceDir.appendingPathComponent(entry.id)
            )
        }
        candidates += hostAppResourceCandidates(forNestedServiceAt: Bundle.main.bundleURL, id: entry.id)
        if let direct = firstAdapterDirectory(in: candidates) {
            return direct
        }
        return cachedHubSnapshotDirectory(
            forHuggingFaceID: entry.huggingFaceID,
            hubCacheDirectory: hubCacheDirectory,
            validator: { firstAdapterDirectory(in: $0) }
        )
    }

    static func cachedBaseModelDirectory(
        for modelType: LLMModelType,
        hubCacheDirectory: URL = EngineConfig.huggingFaceCacheDirectory
    ) -> URL? {
        if let bundled = bundledModelDirectory(for: modelType) {
            return bundled
        }
        return cachedHubSnapshotDirectory(
            forHuggingFaceID: modelType.huggingFaceID,
            hubCacheDirectory: hubCacheDirectory,
            validator: { firstModelDirectory(containingConfigIn: $0) }
        )
    }

    static func cachedLegacyQualityDirectory(
        hubCacheDirectory: URL = EngineConfig.huggingFaceCacheDirectory
    ) -> URL? {
        cachedHubSnapshotDirectory(
            forHuggingFaceID: LLMModelType.yoozQuality.huggingFaceID,
            hubCacheDirectory: hubCacheDirectory,
            validator: { firstModelDirectory(containingConfigIn: $0) }
        )
    }

    /// Resolve an offline legacy fused fallback plan when a `.sharedBase` Quality load
    /// requires downloading at least one required artifact (`base` or `touchUpAdapter`)
    /// from HuggingFace, fails with a non-cancellation error, and a complete local
    /// `Yooz-Quality-v3-Qwen3.5-4B` snapshot is already cached on disk.
    static func resolveOfflineLegacyFallbackPlan(
        failedPlan: QualityLoadPlan,
        hubCacheDirectory: URL = EngineConfig.huggingFaceCacheDirectory
    ) -> QualityLoadPlan? {
        guard case .sharedBase(let base, let touchUpAdapter, _) = failedPlan else {
            return nil
        }
        let requiresDownload: Bool
        switch (base, touchUpAdapter) {
        case (.localDirectory, .localDirectory):
            requiresDownload = false
        default:
            requiresDownload = true
        }
        guard requiresDownload,
              let localLegacy = cachedLegacyQualityDirectory(hubCacheDirectory: hubCacheDirectory)
        else {
            return nil
        }
        return .legacyFused(source: .localDirectory(localLegacy))
    }

    /// Resolve how `yooz-quality-v3` should load:
    /// 1. Local override or bundled directory -> legacy fused local dir.
    /// 2. `sharedEnabled == true` -> `.sharedBase` (reusing any locally cached
    ///    `yooz-instruct-4b`, `"nava-touchup"`, or `"nava-structure"`, and using HF
    ///    for any uncached piece so existing legacy-cached users upgrade cleanly).
    /// 3. `sharedEnabled == false` -> `.sharedBase` if `yooz-instruct-4b` + `"nava-touchup"`
    ///    are both cached locally, else legacy fused local dir if cached, else legacy fused HF.
    static func resolveQualityLoadPlan(
        localDirectoryOverride: URL? = nil,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        hubCacheDirectory: URL = EngineConfig.huggingFaceCacheDirectory
    ) -> QualityLoadPlan {
        if let localDirectoryOverride {
            return .legacyFused(source: .localDirectory(localDirectoryOverride))
        }
        if let bundledQuality = bundledModelDirectory(for: .yoozQuality) {
            return .legacyFused(source: .localDirectory(bundledQuality))
        }

        let sharedBaseEntry = LLMModelType.yoozInstruct4B
        let touchUpEntry = LLMModelCatalog.adapter(id: "nava-touchup")
        let structureEntry = LLMModelCatalog.adapter(id: "nava-structure")
        let sharedEnabled = EngineConfig.isSharedQualityAdaptersEnabled(environment: environment)

        let localBase = cachedBaseModelDirectory(
            for: sharedBaseEntry,
            hubCacheDirectory: hubCacheDirectory
        )
        let localTouchUp = touchUpEntry.flatMap {
            cachedAdapterDirectory(for: $0, environment: environment, hubCacheDirectory: hubCacheDirectory)
        }
        let localStructure = structureEntry.flatMap {
            cachedAdapterDirectory(for: $0, environment: environment, hubCacheDirectory: hubCacheDirectory)
        }

        if sharedEnabled, let touchUpEntry {
            return .sharedBase(
                base: localBase.map(QualityArtifactSource.localDirectory)
                    ?? .huggingFace(id: sharedBaseEntry.huggingFaceID),
                touchUpAdapter: localTouchUp.map(QualityArtifactSource.localDirectory)
                    ?? .huggingFace(id: touchUpEntry.huggingFaceID),
                structureAdapter: localStructure.map(QualityArtifactSource.localDirectory)
                    ?? structureEntry.map { QualityArtifactSource.huggingFace(id: $0.huggingFaceID) }
            )
        }

        if let localBase, let localTouchUp {
            return .sharedBase(
                base: .localDirectory(localBase),
                touchUpAdapter: .localDirectory(localTouchUp),
                structureAdapter: localStructure.map(QualityArtifactSource.localDirectory)
            )
        }

        if let localLegacyQuality = cachedLegacyQualityDirectory(hubCacheDirectory: hubCacheDirectory) {
            return .legacyFused(source: .localDirectory(localLegacyQuality))
        }

        return .legacyFused(source: .huggingFace(id: LLMModelType.yoozQuality.huggingFaceID))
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
                    logger.info("Loading yooz-quality shared base from local dir \(dir.path)")
                    configuration = ModelConfiguration(directory: dir)
                case .huggingFace(let id):
                    logger.info("Loading yooz-quality shared base from HF \(id)...")
                    configuration = ModelConfiguration(id: id)
                    resolvedBaseHFRepoID = id
                }
                resolvedQualitySharedPlan = (touchUp: touchUpAdapter, structure: structureAdapter)
            case .legacyFused(let source):
                switch source {
                case .localDirectory(let dir):
                    logger.info("Loading model \(self.modelType.rawValue) from local dir \(dir.path)")
                    configuration = ModelConfiguration(directory: dir)
                case .huggingFace(let id):
                    logger.info("Loading model \(self.modelType.rawValue) from HF \(id)...")
                    configuration = ModelConfiguration(id: id)
                    resolvedBaseHFRepoID = id
                }
            }
        } else if let localDirectoryOverride {
            logger.info("Loading model \(self.modelType.rawValue) from local override \(localDirectoryOverride.path)")
            configuration = ModelConfiguration(directory: localDirectoryOverride)
        } else if let localDir = Self.bundledModelDirectory(for: modelType) {
            logger.info("Loading model \(self.modelType.rawValue) from bundled dir \(localDir.path)")
            configuration = ModelConfiguration(directory: localDir)
        } else {
            let hfID = modelType.huggingFaceID
            logger.info("Loading model \(self.modelType.rawValue) from HF \(hfID)...")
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
                    logger.warning(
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
            logger.info("Model \(self.modelType.rawValue) loaded successfully")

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
                        logger.info(
                            "Collapsed superseded snapshots for \(self.modelType.rawValue): reclaimed \(reclaimed) bytes"
                        )
                    }
                } catch {
                    logger.debug(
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
            logger.error("Failed to load model: \(error.localizedDescription)")
            applyResidency(MLXResidency.shared.unregister(.touchUp))
            throw LLMError.loadFailed(error.localizedDescription)
        }
        #else
        logger.error("MLXLMCommon / MLXHuggingFace not available")
        applyResidency(MLXResidency.shared.unregister(.touchUp))
        throw LLMError.notAvailable("MLX framework not linked. Please rebuild with mlx-swift-lm package.")
        #endif
    }

    #if canImport(MLXLMCommon) && canImport(MLXHuggingFace)
    private func loadContainerAndBindAdapters(
        configuration: ModelConfiguration,
        resolvedQualitySharedPlan: (
            touchUp: QualityArtifactSource,
            structure: QualityArtifactSource?
        )?,
        downloadGeneration: UInt64
    ) async throws -> ModelContainer? {
        let loadedContainer = try await loadModelContainer(
            from: ByteProgressMLXDownloader(),
            using: #huggingFaceTokenizerLoader(),
            configuration: configuration,
            progressHandler: { [weak self] progress in
                let fraction = progress.fractionCompleted
                Task {
                    await self?.setDownloadProgress(fraction, generation: downloadGeneration)
                }
            }
        )

        try Task.checkCancellation()
        if modelContainer != nil || isLoaded {
            return nil
        }

        if let sharedPlan = resolvedQualitySharedPlan {
            let touchUpDir = try await Self.resolveAdapterDirectory(sharedPlan.touchUp)
            try Task.checkCancellation()
            try loraRegistry.registerAdapter(
                id: "nava-touchup",
                directory: touchUpDir,
                foldScale: true
            )
            try await loadedContainer.perform { context in
                try self.loraRegistry.bindAll(to: context.model)
                try self.loraRegistry.activate(adapterId: "nava-touchup", on: context.model)
            }
            if let structureSource = sharedPlan.structure {
                do {
                    let structureDir = try await Self.resolveAdapterDirectory(structureSource)
                    try Task.checkCancellation()
                    try loraRegistry.registerAdapter(
                        id: "nava-structure",
                        directory: structureDir,
                        foldScale: true
                    )
                    try await loadedContainer.perform { context in
                        try self.loraRegistry.bindAll(to: context.model)
                        try self.loraRegistry.activate(adapterId: "nava-touchup", on: context.model)
                    }
                } catch is CancellationError {
                    throw CancellationError()
                } catch {
                    logger.warning(
                        "Optional nava-structure adapter unavailable (continuing with nava-touchup only): \(error.localizedDescription)"
                    )
                }
            }
        } else if modelType == .yoozQuality {
            for id in loraRegistry.registeredAdapterIDs {
                _ = try? loraRegistry.unregisterAdapter(id: id)
            }
        } else if loraRegistry.hasRegisteredAdapters {
            try await loadedContainer.perform { context in
                try self.loraRegistry.bindAll(to: context.model)
            }
        }

        return loadedContainer
    }
    #endif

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
        logger.info("Model \(self.modelType.rawValue) unloaded")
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
        logger.debug("Prompt cache cleared")
    }

    #if canImport(MLXLMCommon)
    /// Clear all Hot-KV LRU slots (e.g. on memory pressure).
    func clearPromptKVCache() {
        clearSession()
    }

    struct PromptKVCacheStats: Sendable {
        let slotCount: Int
        let totalBytes: Int
        let keys: [PromptKVSlotKey]
    }

    /// Snapshot of current Hot-KV LRU cache occupancy for observability and tests.
    func promptKVCacheStats() -> PromptKVCacheStats {
        PromptKVCacheStats(
            slotCount: promptKVCache.count,
            totalBytes: promptKVCache.totalBytes,
            keys: promptKVCache.orderedKeys
        )
    }

    private func isCurrentContainer(_ container: ModelContainer) -> Bool {
        isLoaded && modelContainer === container
    }

    /// Register and preload a BF16 LoRA adapter from `directory` (`adapter_config.json`
    /// + `adapters.safetensors`). If the model is already loaded, binds immediately
    /// inside `container.perform` (transactionally rolled back on bind failure).
    func registerLoRAAdapter(
        id: String,
        directory: URL,
        foldScale: Bool = false
    ) async throws {
        try loraRegistry.registerAdapter(id: id, directory: directory, foldScale: foldScale)
        if isLoaded, let container = modelContainer {
            try await container.perform { context in
                guard await self.isCurrentContainer(container) else { return }
                try self.loraRegistry.bindAll(to: context.model)
            }
        }
        let trimmed = id.trimmingCharacters(in: .whitespacesAndNewlines)
        promptKVCache.removeAll(forAdapterId: trimmed)
    }

    /// Unregister a previously registered LoRA adapter, disabling active layer handles
    /// if it was active and purging its Hot-KV slots.
    @discardableResult
    func unregisterLoRAAdapter(id: String) async throws -> Bool {
        let trimmed = id.trimmingCharacters(in: .whitespacesAndNewlines)
        let existed: Bool
        if isLoaded, let container = modelContainer {
            let removed: Bool? = try await container.perform { _ in
                guard await self.isCurrentContainer(container) else { return nil }
                return try self.loraRegistry.unregisterAdapter(id: trimmed)
            }
            guard let removed else {
                return false
            }
            existed = removed
        } else {
            existed = try loraRegistry.unregisterAdapter(id: trimmed)
        }
        promptKVCache.removeAll(forAdapterId: trimmed)
        return existed
    }

    /// Explicitly switch the active LoRA adapter (`"vanilla"` or a registered `adapterId`)
    /// inside `container.perform`.
    func switchLoRAAdapter(to adapterId: String, force: Bool = false) async throws {
        guard isLoaded, let container = modelContainer else {
            throw LLMError.notLoaded
        }
        try await container.perform { context in
            guard await self.isCurrentContainer(container) else {
                throw LLMError.notLoaded
            }
            try self.loraRegistry.activate(adapterId: adapterId, on: context.model, force: force)
        }
    }

    func activeLoRAAdapterID() -> String {
        loraRegistry.currentActiveAdapterID
    }

    func registeredLoRAAdapterIDs() -> [String] {
        loraRegistry.registeredAdapterIDs
    }

    func loraLayerCounts() -> (total: Int, qLoRA: Int) {
        (loraRegistry.cachedLoRALayerCount, loraRegistry.cachedQLoRALayerCount)
    }

    var registeredAdapterIDs: [String] {
        loraRegistry.registeredAdapterIDs
    }

    private static func resolveAdapterDirectory(_ source: QualityArtifactSource) async throws -> URL {
        switch source {
        case .localDirectory(let dir):
            return dir
        case .huggingFace(let hfID):
            #if canImport(MLXHuggingFace)
            guard let repoID = HuggingFace.Repo.ID(rawValue: hfID) else {
                throw HuggingFaceDownloaderError.invalidRepositoryID(hfID)
            }
            return try await ByteProgressHubDownloader.shared.downloadSnapshot(
                of: repoID,
                kind: .model,
                revision: "main",
                matching: [],
                localFilesOnly: false
            )
            #else
            throw LLMError.notAvailable("MLXHuggingFace framework not linked")
            #endif
        }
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

    // MARK: - Hybrid Prefix Verification & Cloning (ENG-602)

    /// Pure `KVCacheSimple`-only offset check (testable under `swift test` without Metal):
    /// requires at least one trimmable attention layer (`isTrimmable == true`) and verifies
    /// every trimmable attention layer's `offset` equals `expectedTokenCount`. Non-trimmable
    /// recurrent layers (`MambaCache`, where `offset` remains `0`) are never required to match.
    static func verifyAttentionOffsets(
        _ cache: [KVCache],
        expectedTokenCount: Int
    ) -> Bool {
        guard expectedTokenCount > 0 else { return false }
        let attentionLayers = cache.filter(\.isTrimmable)
        guard !attentionLayers.isEmpty else { return false }
        return attentionLayers.allSatisfy { $0.offset == expectedTokenCount }
    }

    #if canImport(MLXLMCommon)
    /// Full prefix-snapshot check after prefix-only prefill + `eval(cache)`.
    private static func verifyEvaluatedPrefixCache(
        _ cache: [KVCache],
        expectedTokenCount: Int
    ) -> Bool {
        guard verifyAttentionOffsets(cache, expectedTokenCount: expectedTokenCount) else {
            return false
        }
        let recurrentLayers = cache.filter { !$0.isTrimmable }
        return recurrentLayers.allSatisfy { !$0.state.isEmpty }
    }

    /// Snapshot evaluated, row-contiguous per-layer tensors.
    /// `contiguous(_:)` may share the underlying buffer when a tensor is already
    /// row-contiguous; cross-turn isolation still holds because MLX arrays use
    /// functional copy-on-write semantics (`KVCacheSimple` and `MambaCache` updates
    /// rebind new arrays, and in-place MLX ops only mutate uniquely-referenced buffers).
    private static func snapshotCacheState(_ cache: [KVCache]) -> [[MLXArray]] {
        let snapshotted: [[MLXArray]] = cache.map { layer in
            layer.state.map { contiguous($0) }
        }
        eval(snapshotted.flatMap { $0 })
        return snapshotted
    }

    /// Resolve whether generation restores a matched prefix snapshot, prefills a cold
    /// prefix, or falls back to the full `[system, user]` prompt in a clean cache.
    ///
    /// Extracted as a pure static helper so `HotKVUnitTests` can verify the
    /// offset-verification-failure fallback path under `swift test` without Metal.
    static func resolvePrefixCacheForGeneration(
        _ input: PrefixRestoreInput,
        makeFreshCache: () -> [KVCache],
        prefillColdPrefix: (PreparedSystemPrefix) -> (cache: [KVCache], snapshot: CachedPromptKVSnapshot?),
        evalRestored: ([KVCache]) -> Void = { eval($0) }
    ) -> PrefixRestoreResolution {
        var cache: [KVCache]
        var capturedSnapshot: CachedPromptKVSnapshot?
        var usedCached = false
        var shouldInvalidateSnapshot = false

        if let saved = input.matchedSnapshot {
            var restored = makeFreshCache()
            for i in 0..<min(restored.count, saved.layerStates.count) {
                restored[i].state = saved.layerStates[i].map { $0[.ellipsis] }
            }
            evalRestored(restored)
            if verifyAttentionOffsets(restored, expectedTokenCount: input.sysCount) {
                cache = restored
                capturedSnapshot = saved
                usedCached = true
            } else if let fallbackPrefix = input.coldPrefix {
                let (freshCache, freshSnap) = prefillColdPrefix(fallbackPrefix)
                cache = freshCache
                capturedSnapshot = freshSnap
                shouldInvalidateSnapshot = (freshSnap == nil)
            } else {
                // Restored cache failed offset verification and no cold prefix is available;
                // discard the suspect snapshot so the guard below falls back to `fullInput`.
                cache = makeFreshCache()
                capturedSnapshot = nil
                shouldInvalidateSnapshot = true
            }
        } else if let coldPrefix = input.coldPrefix {
            // Snapshot RIGHT AFTER prefix-only prefill (BEFORE any user tokens).
            let (freshCache, freshSnap) = prefillColdPrefix(coldPrefix)
            cache = freshCache
            capturedSnapshot = freshSnap
        } else {
            cache = makeFreshCache()
            capturedSnapshot = nil
        }

        let usesFullPrompt: Bool
        if input.sysCount > 0 && capturedSnapshot == nil && !usedCached {
            // Prefix prefill or restore failed verification; fall back to full prompt in a clean cache.
            cache = makeFreshCache()
            usesFullPrompt = true
        } else {
            usesFullPrompt = (input.sysCount == 0)
        }

        return PrefixRestoreResolution(
            cache: cache,
            capturedSnapshot: capturedSnapshot,
            usedCached: usedCached,
            usesFullPrompt: usesFullPrompt,
            shouldInvalidateSnapshot: shouldInvalidateSnapshot
        )
    }

    /// Compute `sysOnlyTokenCount` as the longest common token prefix of
    /// `[.system(systemPrompt), .user("_")]` and `[.system(systemPrompt), .user("A")]`.
    /// Chat templates are not additive (system-only tokenization differs from the system
    /// portion of a full sequence), and probes MUST pass `Self.templateContext` to match
    /// the real input's rendering.
    private func prepareSystemPrefix(
        systemPrompt: String,
        using container: ModelContainer
    ) async throws -> PreparedSystemPrefix? {
        guard !systemPrompt.isEmpty else { return nil }
        let probeA = UserInput(
            chat: [.system(systemPrompt), .user("_")],
            additionalContext: Self.templateContext
        )
        let probeB = UserInput(
            chat: [.system(systemPrompt), .user("A")],
            additionalContext: Self.templateContext
        )
        let inputA = try await container.prepare(input: probeA)
        let inputB = try await container.prepare(input: probeB)
        let tokensA = inputA.text.tokens.asArray(Int.self)
        let tokensB = inputB.text.tokens.asArray(Int.self)
        let minLen = min(tokensA.count, tokensB.count)
        var prefixLen = 0
        while prefixLen < minLen && tokensA[prefixLen] == tokensB[prefixLen] {
            prefixLen += 1
        }
        guard prefixLen > 0 else { return nil }
        return PreparedSystemPrefix(
            tokenCount: prefixLen,
            prefixTokenIDs: Array(tokensA[..<prefixLen]),
            prefixTokens: inputA.text.tokens[..<prefixLen]
        )
    }

    /// Prefill ONLY `prefixTokens` (`0..<sysCount`) into a fresh cache, verify
    /// attention layer offsets (`isTrimmable == true`) and recurrent `MambaCache`
    /// state presence, and snapshot evaluated state BEFORE feeding user tokens.
    private static func prefillPrefixAndSnapshot(
        spec: PrefixSnapshotSpec,
        context: ModelContext
    ) -> (cache: [KVCache], snapshot: CachedPromptKVSnapshot?) {
        let cache = context.model.newCache(parameters: spec.parameters)
        let stepSize = max(1, spec.parameters.prefillStepSize)
        var remaining = LMInput.Text(tokens: spec.prefix.prefixTokens)
        withPreparedCache(cache, lengths: remaining.sequenceLengths) {
            var state: LMOutput.State?
            while remaining.tokens.size > 0 {
                let chunkLen = min(stepSize, remaining.tokens.size)
                let chunk = remaining[.newAxis, ..<chunkLen]
                let output = context.model(chunk, cache: cache.isEmpty ? nil : cache, state: state)
                state = output.state
                asyncEval(cache)
                remaining = remaining[chunkLen...]
            }
            eval(cache)
        }

        let sysCount = spec.prefix.tokenCount
        guard verifyEvaluatedPrefixCache(cache, expectedTokenCount: sysCount) else {
            return (cache, nil)
        }

        let snapshot = CachedPromptKVSnapshot(
            modelId: spec.modelId,
            adapterId: spec.adapterId,
            systemPromptSHA256: spec.systemPromptSHA256,
            systemPrompt: spec.systemPrompt,
            tokenCount: sysCount,
            prefixTokenIDs: spec.prefix.prefixTokenIDs,
            layerStates: snapshotCacheState(cache),
            isVerifiedPreUser: true
        )
        return (cache, snapshot)
    }

    /// Exposed for `@testable` zero-bleed evaluations to prove cached prefix KV
    /// tensor bytes never mutate across turns.
    func snapshotTensorDigest(
        for systemPrompt: String? = nil,
        adapterId: String = LoRAAdapterRegistry.vanillaAdapterID
    ) -> String? {
        let snapshot: CachedPromptKVSnapshot?
        if let systemPrompt {
            let hash = EngineConfig.sha256Hex(systemPrompt)
            var copy = promptKVCache
            snapshot = copy.lookup(
                modelId: modelType.rawValue,
                adapterId: adapterId,
                promptSHA256: hash,
                systemPrompt: systemPrompt
            )
        } else {
            snapshot = promptKVCache.mostRecentEntry
        }
        guard let snapshot else { return nil }
        var hasher = SHA256()
        hasher.update(data: Data(snapshot.modelId.utf8))
        hasher.update(data: Data(snapshot.adapterId.utf8))
        hasher.update(data: Data(snapshot.systemPromptSHA256.utf8))
        for layer in snapshot.layerStates {
            for tensor in layer {
                let flat = contiguous(tensor)
                eval(flat)
                flat.asData(access: .copy).data.withUnsafeBytes { bytes in
                    hasher.update(bufferPointer: bytes)
                }
            }
        }
        let digest = hasher.finalize()
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    /// Whether a verified pre-user prefix KV snapshot is currently resident for `(systemPrompt, adapterId)`.
    func hasVerifiedPrefixSnapshot(
        for systemPrompt: String,
        adapterId: String = LoRAAdapterRegistry.vanillaAdapterID
    ) -> Bool {
        let hash = EngineConfig.sha256Hex(systemPrompt)
        var copy = promptKVCache
        return copy.lookup(
            modelId: modelType.rawValue,
            adapterId: adapterId,
            promptSHA256: hash,
            systemPrompt: systemPrompt
        ) != nil
    }

    /// Apply a snapshot update or invalidation from a completed `container.perform`.
    /// Returns `true` when a non-nil snapshot was retained in `promptKVCache`.
    @discardableResult
    func applySnapshotOutcome(
        snapshot: CachedPromptKVSnapshot?,
        shouldInvalidate: Bool,
        invalidatedKey: PromptKVSlotKey? = nil
    ) -> Bool {
        if let snapshot {
            let wasEmpty = promptKVCache.isEmpty
            let retained = promptKVCache.insert(snapshot)
            if retained && wasEmpty {
                logger.info("Cached system prompt KV (\(snapshot.tokenCount) tokens, adapter=\(snapshot.adapterId))")
            }
            return retained
        } else if shouldInvalidate {
            if let invalidatedKey {
                _ = promptKVCache.invalidate(key: invalidatedKey)
            } else {
                promptKVCache.removeAll()
            }
        }
        return false
    }

    func seedSnapshotForTesting(_ snapshot: CachedPromptKVSnapshot?) {
        if let snapshot {
            promptKVCache.insert(snapshot)
        } else {
            promptKVCache.removeAll()
        }
    }

    /// Step 0 diagnostic probe: executes the pre-ENG-602 `cache.first?.offset`
    /// post-generation trim logic against a real model run to confirm why v3
    /// Qwen3.5 models drop `cachedPromptKVState` when layer 0 is `MambaCache`.
    func runLegacyCacheOffsetProbe(
        prompt: String,
        systemPrompt: String
    ) async throws -> MLXLegacyCacheProbeResult {
        guard isLoaded, let container = modelContainer else {
            throw LLMError.notLoaded
        }
        guard let prefix = try await prepareSystemPrefix(systemPrompt: systemPrompt, using: container) else {
            throw LLMError.generationFailed("Probe requires non-empty system prefix")
        }
        let userInput = UserInput(
            chat: [.system(systemPrompt), .user(prompt)],
            additionalContext: Self.templateContext
        )
        let fullInput = try await container.prepare(input: userInput)
        let sysCount = prefix.tokenCount
        let maxTokens = Self.computeMaxTokens(userTokenCount: max(1, fullInput.text.tokens.size - sysCount))
        let params = GenerateParameters(
            maxTokens: maxTokens,
            temperature: Self.touchUpTemperature,
            repetitionPenalty: Self.touchUpRepetitionPenalty,
            repetitionContextSize: Self.touchUpRepetitionContextSize
        )
        let modelId = modelType.rawValue

        return try await container.perform { (context: ModelContext) in
            let cache = context.model.newCache(parameters: params)
            let stream = try MLXLMCommon.generate(
                input: fullInput,
                cache: cache,
                parameters: params,
                context: context
            )
            for await _ in stream {}

            let attentionOffsets = cache.filter(\.isTrimmable).map(\.offset)
            let mambaCount = cache.filter { !$0.isTrimmable }.count
            let layer0 = cache.first
            let layer0Type = layer0.map { String(describing: type(of: $0)) } ?? "none"
            let layer0Trimmable = layer0?.isTrimmable ?? false
            let offsetBeforeTrim = layer0?.offset ?? 0
            let trimAmount = offsetBeforeTrim - sysCount
            var trimReturned = 0
            if trimAmount > 0 {
                for (idx, layer) in cache.enumerated() {
                    let trimmed = layer.trim(trimAmount)
                    if idx == 0 {
                        trimReturned = trimmed
                    }
                }
                eval(cache)
            } else if let layer0 {
                trimReturned = layer0.trim(1)
            }
            let offsetAfterTrim = layer0?.offset ?? 0
            let legacyDrops = !(trimAmount >= 0 && offsetAfterTrim == sysCount)

            return MLXLegacyCacheProbeResult(
                modelId: modelId,
                sysOnlyTokenCount: sysCount,
                layerCount: cache.count,
                mambaLayerCount: mambaCount,
                attentionLayerCount: attentionOffsets.count,
                layer0Type: layer0Type,
                layer0IsTrimmable: layer0Trimmable,
                layer0TrimReturned: trimReturned,
                layer0OffsetAfterGenerate: offsetBeforeTrim,
                layer0OffsetAfterTrim: offsetAfterTrim,
                legacyTrimAmount: trimAmount,
                legacyLogicDropsSnapshot: legacyDrops,
                attentionOffsetsAfterGenerate: attentionOffsets
            )
        }
    }
    #endif

    func prewarm(
        systemPrompt: String,
        workloadClass: MLXWorkloadClass = .background
    ) async throws -> MLXPrewarmOutcome {
        #if canImport(MLXLMCommon)
        let activeAdapter = loraRegistry.currentActiveAdapterID
        #else
        let activeAdapter = "vanilla"
        #endif
        return try await prewarm(
            systemPrompt: systemPrompt,
            workloadClass: workloadClass,
            adapterId: activeAdapter
        )
    }

    func prewarmPrefix(
        systemPrompt: String,
        workloadClass: MLXWorkloadClass = .background,
        adapterId: String? = nil
    ) async throws -> MLXPrewarmOutcome {
        #if canImport(MLXLMCommon)
        let resolvedAdapter = adapterId ?? loraRegistry.currentActiveAdapterID
        #else
        let resolvedAdapter = adapterId ?? "vanilla"
        #endif
        return try await prewarm(
            systemPrompt: systemPrompt,
            workloadClass: workloadClass,
            adapterId: resolvedAdapter
        )
    }

    func prewarm(
        systemPrompt: String,
        workloadClass: MLXWorkloadClass = .background,
        adapterId: String?
    ) async throws -> MLXPrewarmOutcome {
        #if canImport(MLXLMCommon)
        let resolvedAdapter = adapterId ?? loraRegistry.currentActiveAdapterID
        #else
        let resolvedAdapter = adapterId ?? "vanilla"
        #endif
        return try await prewarm(
            systemPrompt: systemPrompt,
            workloadClass: workloadClass,
            adapterId: resolvedAdapter
        )
    }

    func prewarm(
        systemPrompt: String,
        workloadClass: MLXWorkloadClass = .background,
        adapterId: String
    ) async throws -> MLXPrewarmOutcome {
        let start = ContinuousClock.now
        guard isLoaded else {
            throw LLMError.notLoaded
        }

        #if canImport(MLXLMCommon)
        guard let container = modelContainer else {
            throw LLMError.notLoaded
        }

        let promptSHA256 = EngineConfig.sha256Hex(systemPrompt)
        let modelId = modelType.rawValue
        if let existing = promptKVCache.lookup(
            modelId: modelId,
            adapterId: adapterId,
            promptSHA256: promptSHA256,
            systemPrompt: systemPrompt
        ) {
            return MLXPrewarmOutcome(
                wasHit: true,
                tokenCount: existing.tokenCount,
                promptSHA256: promptSHA256,
                elapsedMs: start.duration(to: .now).millisecondsDouble
            )
        }

        let admissionWorkStart = ContinuousClock.now
        if workloadClass == .background {
            try await MLXAdmissionGate.shared.checkpoint(workStartedAt: admissionWorkStart)
        }

        guard let prefix = try await prepareSystemPrefix(systemPrompt: systemPrompt, using: container) else {
            return MLXPrewarmOutcome(
                wasHit: false,
                tokenCount: 0,
                promptSHA256: promptSHA256,
                elapsedMs: start.duration(to: .now).millisecondsDouble
            )
        }

        let params = GenerateParameters(
            maxTokens: 160,
            temperature: Self.touchUpTemperature,
            repetitionPenalty: Self.touchUpRepetitionPenalty,
            repetitionContextSize: Self.touchUpRepetitionContextSize
        )

        let snapshotSpec = PrefixSnapshotSpec(
            prefix: prefix,
            modelId: modelId,
            adapterId: adapterId,
            systemPrompt: systemPrompt,
            systemPromptSHA256: promptSHA256,
            parameters: params
        )
        let snapshot: CachedPromptKVSnapshot? = try await container.perform { (context: ModelContext) in
            guard await self.isCurrentContainer(container) else {
                throw LLMError.notLoaded
            }
            let previousAdapter = self.loraRegistry.currentActiveAdapterID
            try self.loraRegistry.activate(adapterId: adapterId, on: context.model)
            defer {
                if previousAdapter != adapterId {
                    try? self.loraRegistry.activate(adapterId: previousAdapter, on: context.model)
                }
            }
            let (_, snap) = Self.prefillPrefixAndSnapshot(spec: snapshotSpec, context: context)
            return snap
        }

        var retainedTokenCount = 0
        if let snapshot, isLoaded, modelContainer === container {
            if promptKVCache.insert(snapshot) {
                retainedTokenCount = snapshot.tokenCount
                logger.info("Prewarmed system prompt KV (\(snapshot.tokenCount) tokens, adapter=\(adapterId))")
            }
        }

        return MLXPrewarmOutcome(
            wasHit: false,
            tokenCount: retainedTokenCount,
            promptSHA256: promptSHA256,
            elapsedMs: start.duration(to: .now).millisecondsDouble
        )
        #else
        throw LLMError.notAvailable("MLX framework not linked")
        #endif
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

            let promptSHA256 = EngineConfig.sha256Hex(systemPrompt)
            let modelId = modelType.rawValue

            let messages: [Chat.Message] = [
                .system(systemPrompt),
                .user(prompt)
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
                systemPrompt: systemPrompt,
                fullTokenIDs: fullTokenIDs
            ) {
                matchedSnapshot = existing
                coldPrefix = nil
            } else if let computed = try await prepareSystemPrefix(systemPrompt: systemPrompt, using: container),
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
                            systemPrompt: systemPrompt,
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
                                    logger.warning("Generation hit maxTokens cap: \(generated)/\(promptTokens) tokens (cap=\(maxTokens))")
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

            logger.debug("Generation complete, got \(result.text.count) chars in \(Int(totalStart.duration(to: .now).millisecondsDouble))ms")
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
            return postProcessResponse(result.text, originalInput: prompt)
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
            logger.debug("Generation cancelled during \(phase)")
            throw CancellationError()
        } catch let error as LoRAAdapterRegistryError {
            logger.warning("LoRA adapter error during \(phase): \(error.localizedDescription)")
            throw error
        } catch {
            promptKVCache.removeAll()
            logger.error("Generation failed during \(phase): \(error.localizedDescription)")
            throw LLMError.generationFailed("[\(phase)] \(error.localizedDescription)")
        }
        #else
        throw LLMError.notAvailable("MLX framework not linked")
        #endif
    }

    // MARK: - Progress

    private func setDownloadProgress(_ value: Double, generation: UInt64) {
        guard isDownloadActive, generation == activeDownloadGeneration else { return }
        let clamped = min(max(value, 0.0), 1.0)
        guard clamped > downloadProgress else { return }
        downloadProgress = clamped
        logger.debug("Download progress: \(Int(clamped * 100))%")
    }

    // MARK: - Post-Processing

    private func postProcessResponse(_ response: String, originalInput: String) -> String {
        let trimmed = response.trimmingCharacters(in: .whitespacesAndNewlines)

        let commentaryPrefixes = [
            "here's", "here is", "i'm sorry", "i apologize",
            "as a transcription", "as an ai", "the corrected",
            "the cleaned", "the revised", "i think", "i believe",
            "it seems", "let me", "sure,", "certainly,", "of course,"
        ]

        let lowercased = trimmed.lowercased()
        let hasCommentary = commentaryPrefixes.contains { lowercased.hasPrefix($0) }

        if hasCommentary {
            logger.debug("Detected commentary, attempting to extract clean text...")

            if let extracted = extractQuotedText(from: trimmed) {
                return extracted
            }

            if let extracted = extractAfterColon(from: trimmed) {
                return extracted
            }

            logger.warning("Could not extract clean text, returning original input")
            return originalInput
        }

        if trimmed.count > originalInput.count * 3 && trimmed.count > 200 {
            logger.warning("Response suspiciously long, returning original input")
            return originalInput
        }

        return trimmed
    }

    private func extractQuotedText(from text: String) -> String? {
        let pattern = "\"([^\"]+)\""
        guard let regex = try? NSRegularExpression(pattern: pattern, options: []),
              let match = regex.firstMatch(in: text, options: [], range: NSRange(text.startIndex..., in: text)),
              let range = Range(match.range(at: 1), in: text) else {
            return nil
        }
        return String(text[range])
    }

    private func extractAfterColon(from text: String) -> String? {
        guard let colonIndex = text.firstIndex(of: ":") else { return nil }
        let afterColon = text[text.index(after: colonIndex)...]
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if afterColon.count > 10 {
            return afterColon
        }
        return nil
    }

    // MARK: - Cache

    /// Whether the HF snapshot for this model is already on disk.
    ///
    /// Used by Touch-up's picker UX to decide whether selecting this
    /// model triggers a fresh download. Resolves the cache root via
    /// `swift-huggingface`'s `HubCache` so the same code path works
    /// across non-sandboxed `YoozEngine.app` (`~/.cache/huggingface/hub`),
    /// sandboxed bundled helpers
    /// (`<container>/Library/Caches/huggingface/hub`), and explicit
    /// overrides via `HF_HUB_CACHE` / `HF_HOME`.
    ///
    /// A snapshot counts as cached when it contains both `config.json`
    /// and at least one `*.safetensors` file. An empty or partial
    /// snapshot dir reports `false` so the picker doesn't claim "ready"
    /// for an interrupted download. Repo IDs without an owner segment
    /// fall back to `false` (the engine never wires such IDs today).
    var isModelCached: Bool {
        if let localDirectoryOverride,
           Self.firstModelDirectory(containingConfigIn: [localDirectoryOverride]) != nil {
            return true
        }
        // A bundled/preinstalled snapshot counts as cached (it loads offline with
        // no download). Check before the HF hub probe so the picker never offers a
        // download for a model already in the app bundle.
        if Self.bundledModelDirectory(for: modelType) != nil { return true }
        if modelType == .yoozQuality {
            switch Self.resolveQualityLoadPlan(localDirectoryOverride: localDirectoryOverride) {
            case .sharedBase(.localDirectory, .localDirectory, .localDirectory),
                 .sharedBase(.localDirectory, .localDirectory, .none),
                 .legacyFused(.localDirectory):
                return true
            case .sharedBase:
                return false
            case .legacyFused:
                break
            }
        }
        #if canImport(MLXHuggingFace)
        let id = modelType.huggingFaceID
        let parts = id.split(separator: "/", maxSplits: 1, omittingEmptySubsequences: true)
        guard parts.count == 2 else { return false }
        let repoID = HuggingFace.Repo.ID(
            namespace: String(parts[0]),
            name: String(parts[1])
        )
        let snapshotsRoot = HubCache().snapshotsDirectory(repo: repoID, kind: .model)
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: snapshotsRoot, includingPropertiesForKeys: nil
        ) else {
            return false
        }
        for snapshot in entries {
            let config = snapshot.appendingPathComponent("config.json")
            guard FileManager.default.fileExists(atPath: config.path) else {
                continue
            }
            let contents = (try? FileManager.default.contentsOfDirectory(
                at: snapshot, includingPropertiesForKeys: nil
            )) ?? []
            let hasWeights = contents.contains { $0.pathExtension == "safetensors" }
            if hasWeights { return true }
        }
        return false
        #else
        return false
        #endif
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

private extension Duration {
    var millisecondsDouble: Double {
        Double(components.seconds) * 1000.0
            + Double(components.attoseconds) / 1_000_000_000_000_000.0
    }
}
