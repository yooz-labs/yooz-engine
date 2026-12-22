// TouchUpEngine+Prewarm.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import os.log

extension TouchUpEngine {
    /// Pre-warm the active TouchUp model's prefix KV cache (`POST /v1/touchup/prewarm`).
    ///
    /// Never triggers an HF download when weights are `.available` (not cached on disk).
    /// When the active MLX model (`.yoozLight` or `.yoozQuality`) is `.cached` on disk
    /// but not yet loaded (e.g. fresh launch before first dictation, or 16 GB Air 180s
    /// idle TTL unload), kicks off a non-blocking background load + Hot-KV prefix prewarm
    /// and immediately returns `.reloading`.
    public func prewarmPrefix(
        mode: TouchUpMode,
        workloadClass: MLXWorkloadClass = .background,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil
    ) async -> TouchUpPrewarmResponse {
        let start = ContinuousClock.now
        let prompt = await composeProofreadSystemPrompt(
            mode: mode,
            contextVocabulary: contextVocabulary,
            contextAppName: contextAppName,
            contextScenario: contextScenario
        )
        let promptSHA256 = prompt.map(EngineConfig.sha256Hex) ?? ""

        func elapsed() -> Double {
            start.duration(to: .now).millisecondsDouble
        }

        guard mode != .off,
              EngineConfig.isTouchUpPrewarmEnabled(),
              let prompt else {
            return TouchUpPrewarmResponse(
                status: .skipped,
                tokenCount: 0,
                promptSHA256: promptSHA256,
                elapsedMs: elapsed()
            )
        }

        let selection = await activeModel
        guard selection != .foundationModels else {
            return TouchUpPrewarmResponse(
                status: .skipped,
                tokenCount: 0,
                promptSHA256: promptSHA256,
                elapsedMs: elapsed()
            )
        }

        let targetType: LLMModelType = (selection == .yoozQuality) ? .yoozQuality : .yoozLight
        let targetBackend = backend(for: targetType)

        if await targetBackend.isLoaded {
            guard await activeModel == selection else {
                return TouchUpPrewarmResponse(
                    status: .skipped,
                    tokenCount: 0,
                    promptSHA256: promptSHA256,
                    elapsedMs: elapsed()
                )
            }
            return await runLoadedPrewarm(
                targetType: targetType,
                targetBackend: targetBackend,
                prompt: prompt,
                promptSHA256: promptSHA256,
                workloadClass: workloadClass,
                elapsed: elapsed
            )
        }

        // Target is not currently loaded. Never trigger an HF download if uncached.
        guard await targetBackend.isModelCached else {
            return TouchUpPrewarmResponse(
                status: .notLoaded,
                tokenCount: 0,
                promptSHA256: promptSHA256,
                elapsedMs: elapsed()
            )
        }

        // Re-check actor state after suspension points (`isLoaded` /
        // `isModelCached`): active selection may have changed or the backend
        // may have finished loading while we were suspended.
        guard await activeModel == selection else {
            return TouchUpPrewarmResponse(
                status: .skipped,
                tokenCount: 0,
                promptSHA256: promptSHA256,
                elapsedMs: elapsed()
            )
        }
        if await targetBackend.isLoaded {
            guard await activeModel == selection else {
                return TouchUpPrewarmResponse(
                    status: .skipped,
                    tokenCount: 0,
                    promptSHA256: promptSHA256,
                    elapsedMs: elapsed()
                )
            }
            return await runLoadedPrewarm(
                targetType: targetType,
                targetBackend: targetBackend,
                prompt: prompt,
                promptSHA256: promptSHA256,
                workloadClass: workloadClass,
                elapsed: elapsed
            )
        }

        // Target is `.cached` on disk and still active + unloaded: kick off a
        // non-blocking background load + Hot-KV prefix prewarm while the user
        // speaks so the first dictation does not pay the full cold load.
        pendingPrewarm[targetType] = (prompt, workloadClass)
        triggerBackgroundReloadAndPrewarm(for: targetType)
        return TouchUpPrewarmResponse(
            status: .reloading,
            tokenCount: 0,
            promptSHA256: promptSHA256,
            elapsedMs: elapsed()
        )
    }

    // swiftlint:disable:next function_parameter_count
    private func runLoadedPrewarm(
        targetType: LLMModelType,
        targetBackend: any LLMBackend,
        prompt: String,
        promptSHA256: String,
        workloadClass: MLXWorkloadClass,
        elapsed: () -> Double
    ) async -> TouchUpPrewarmResponse {
        do {
            let outcome = try await prewarmLoadedBackend(
                targetBackend,
                modelType: targetType,
                prompt: prompt,
                workloadClass: workloadClass
            )
            return TouchUpPrewarmResponse(
                status: outcome.wasHit ? .hit : .warmed,
                tokenCount: outcome.tokenCount,
                promptSHA256: promptSHA256,
                elapsedMs: elapsed()
            )
        } catch {
            touchUpEngineLogger.debug("TouchUp prewarm failed (non-fatal): \(error.localizedDescription)")
            return TouchUpPrewarmResponse(
                status: .notLoaded,
                tokenCount: 0,
                promptSHA256: promptSHA256,
                elapsedMs: elapsed()
            )
        }
    }

    func triggerBackgroundReloadAndPrewarm(for modelType: LLMModelType) {
        let modelId = modelType.rawValue
        guard backgroundPreloadTasks[modelId] == nil else { return }
        backgroundPreloadTasks[modelId] = Task {
            await self.downloadModel(modelType)
            await self.prewarmAfterBackgroundReloadIfNeeded(for: modelType)
            self.clearBackgroundPreload(modelId)
        }
    }

    func prewarmAfterBackgroundReloadIfNeeded(for modelType: LLMModelType) async {
        // Always consume the pending entry on every exit path (superseded
        // model switch, failed load, or prewarm disabled) so a stale prompt
        // can never replay on a future model switch.
        guard let pending = pendingPrewarm.removeValue(forKey: modelType) else {
            return
        }
        let expectedSelection: TouchUpModelSelection = (modelType == .yoozQuality) ? .yoozQuality : .yoozLight
        guard EngineConfig.isTouchUpPrewarmEnabled(),
              await activeModel == expectedSelection,
              let targetBackend = backends[modelType],
              await targetBackend.isLoaded else {
            return
        }
        _ = try? await prewarmLoadedBackend(
            targetBackend,
            modelType: modelType,
            prompt: pending.prompt,
            workloadClass: pending.workloadClass
        )
    }

    /// Prewarm the prefix KV cache on a loaded backend (warming optional
    /// `nava-structure` before `nava-touchup` on Quality so `nava-touchup`
    /// remains MRU) while holding `qualityInUseCount` against idle eviction.
    private func prewarmLoadedBackend(
        _ targetBackend: any LLMBackend,
        modelType: LLMModelType,
        prompt: String,
        workloadClass: MLXWorkloadClass
    ) async throws -> MLXPrewarmOutcome {
        if modelType == .yoozQuality {
            qualityInUseCount += 1
        }
        defer {
            if modelType == .yoozQuality {
                qualityInUseCount -= 1
                touchQualityActivity()
            }
        }
        let adapters = await targetBackend.registeredAdapterIDs
        let touchUpAdapterId: String? = (modelType == .yoozQuality && adapters.contains("nava-touchup"))
            ? "nava-touchup"
            : nil
        if modelType == .yoozQuality, adapters.contains("nava-structure") {
            _ = try? await targetBackend.prewarm(
                systemPrompt: YoozPrompts.navaStructure,
                workloadClass: workloadClass,
                adapterId: "nava-structure"
            )
        }
        return try await targetBackend.prewarm(
            systemPrompt: prompt,
            workloadClass: workloadClass,
            adapterId: touchUpAdapterId
        )
    }
}
