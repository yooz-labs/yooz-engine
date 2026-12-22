// MLXLLMBackend+LoRA.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import os.log

#if canImport(MLXLMCommon)
import MLX
import MLXLMCommon
#endif

#if canImport(MLXHuggingFace)
import HuggingFace
import MLXHuggingFace
import Tokenizers
#endif

extension MLXLLMBackend {
    #if canImport(MLXLMCommon) && canImport(MLXHuggingFace)
    func loadContainerAndBindAdapters(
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
            var structureDir: URL?
            if let structureSource = sharedPlan.structure {
                do {
                    structureDir = try await Self.resolveAdapterDirectory(structureSource)
                    try Task.checkCancellation()
                } catch is CancellationError {
                    throw CancellationError()
                } catch {
                    mlxLLMBackendLogger.warning(
                        "Optional nava-structure adapter unavailable (continuing with nava-touchup only): \(error.localizedDescription)"
                    )
                }
            }
            let resolvedStructureDir = structureDir
            try await loadedContainer.perform { context in
                try Self.bindSharedQualityAdapters(
                    registry: self.loraRegistry,
                    to: context.model,
                    touchUpDir: touchUpDir,
                    structureDir: resolvedStructureDir
                )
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

    /// Register `nava-touchup` and optional `nava-structure`, bind all adapters
    /// in a single `bindAll` pass, and activate `nava-touchup`. If binding fails
    /// when optional `nava-structure` was registered, `LoRAAdapterRegistry.bindAll`
    /// rolls back ALL pending registrations (including `nava-touchup`), so the
    /// fallback unregisters `nava-structure`, re-registers `nava-touchup`, and
    /// retries binding + activation with `nava-touchup` alone.
    static func bindSharedQualityAdapters(
        registry: LoRAAdapterRegistry,
        to model: LanguageModel,
        touchUpDir: URL,
        structureDir: URL?
    ) throws {
        try registry.registerAdapter(
            id: "nava-touchup",
            directory: touchUpDir,
            foldScale: true
        )
        var registeredStructure = false
        if let structureDir {
            do {
                try registry.registerAdapter(
                    id: "nava-structure",
                    directory: structureDir,
                    foldScale: true
                )
                registeredStructure = true
            } catch {
                mlxLLMBackendLogger.warning(
                    "Optional nava-structure adapter unavailable (continuing with nava-touchup only): \(error.localizedDescription)"
                )
            }
        }
        do {
            try registry.bindAll(to: model)
            try registry.activate(adapterId: "nava-touchup", on: model)
        } catch {
            guard registeredStructure else { throw error }
            mlxLLMBackendLogger.warning(
                "Optional nava-structure adapter failed to bind (continuing with nava-touchup only): \(error.localizedDescription)"
            )
            _ = try? registry.unregisterAdapter(id: "nava-structure")
            try registry.registerAdapter(
                id: "nava-touchup",
                directory: touchUpDir,
                foldScale: true
            )
            try registry.bindAll(to: model)
            try registry.activate(adapterId: "nava-touchup", on: model)
        }
    }
    #endif

    #if canImport(MLXLMCommon)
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
    #endif
}
