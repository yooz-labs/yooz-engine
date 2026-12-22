// MLXLLMBackend+ArtifactResolution.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation

#if canImport(MLXHuggingFace)
import HuggingFace
import MLXHuggingFace
#endif

extension MLXLLMBackend {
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
    static func bundledModelDirectory(for modelType: LLMModelType) -> URL? {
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
        HubSnapshotProbe.cachedSnapshotDirectory(
            forHuggingFaceID: id,
            hubCacheDirectory: hubCacheDirectory,
            validator: validator
        )
    }

    private static func adapterCandidateDirectories(
        for entry: LLMAdapterCatalogEntry,
        environment: [String: String]? = nil
    ) -> [URL] {
        var candidates: [URL] = []
        if let environment {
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
        return candidates
    }

    static func isAdapterBundled(_ entry: LLMAdapterCatalogEntry) -> Bool {
        firstAdapterDirectory(in: adapterCandidateDirectories(for: entry)) != nil
    }

    static func cachedAdapterDirectory(
        for entry: LLMAdapterCatalogEntry,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        hubCacheDirectory: URL = EngineConfig.huggingFaceCacheDirectory
    ) -> URL? {
        let candidates = adapterCandidateDirectories(for: entry, environment: environment)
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

    #if canImport(MLXLMCommon)
    static func resolveAdapterDirectory(_ source: QualityArtifactSource) async throws -> URL {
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
