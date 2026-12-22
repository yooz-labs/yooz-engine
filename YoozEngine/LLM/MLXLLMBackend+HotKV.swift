// MLXLLMBackend+HotKV.swift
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
struct PrefixSnapshotSpec {
    let prefix: PreparedSystemPrefix
    let modelId: String
    let adapterId: String
    let systemPrompt: String
    let systemPromptSHA256: String
    let parameters: GenerateParameters
}
#endif

extension MLXLLMBackend {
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
    func prepareSystemPrefix(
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
    static func prefillPrefixAndSnapshot(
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
                mlxLLMBackendLogger.info("Cached system prompt KV (\(snapshot.tokenCount) tokens, adapter=\(snapshot.adapterId))")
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
                mlxLLMBackendLogger.info("Prewarmed system prompt KV (\(snapshot.tokenCount) tokens, adapter=\(adapterId))")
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
}
