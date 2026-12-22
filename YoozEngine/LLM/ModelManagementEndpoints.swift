// ModelManagementEndpoints.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import os

private let logger = Logger(
    subsystem: "live.yooz.engine", category: "model-management-endpoints"
)

/// Table endpoints for the model-management (disk-hygiene) family
/// (engine#225 Phase B): `GET /v1/models`, `DELETE /v1/models/:id`,
/// `POST /v1/models/cleanup`.
///
/// Lives in LLMModule because the LLM side of the inventory
/// (`TouchUpEngine` picker state + `LLMModelCatalog` descriptors) is
/// module-owned; the one STT-owned input — the active STT model's hub repo
/// dir name, which the delete route refuses to remove — is injected as a
/// closure so this file does not depend on `STTModule` (whose linkage varies
/// by build variant; Lite has none and injects `{ nil }`).
public enum ModelManagementEndpoints {
    public static func endpoints(
        activeSTTRepoDirName: @escaping @Sendable () -> String?
    ) -> [Endpoint] {
        endpoints(
            engine: .shared,
            storeFactory: { ModelStore() },
            activeSTTRepoDirName: activeSTTRepoDirName
        )
    }

    /// Testable internal entry point allowing unit tests to inject an isolated
    /// `TouchUpEngine`, temp-directory `ModelStore`, and custom `activeSTTRepoDirName`
    /// without touching the singleton or the machine's real Hugging Face cache.
    static func endpoints(
        engine: TouchUpEngine,
        storeFactory: @escaping @Sendable () -> ModelStore,
        activeSTTRepoDirName: @escaping @Sendable () -> String?
    ) -> [Endpoint] {
        [
            // `GET /v1/models` — the cross-module inventory with real
            // on-disk sizes: the friendly LLM catalog (with bundle
            // awareness) plus a disk-first sweep of every other hub repo
            // (Parakeet, legacy) so nothing consuming disk is hidden. See
            // `ModelStore.inventory`.
            Endpoint(EndpointSpecs.modelsInventory) { _ in
                let store = storeFactory()
                let rows = await store.inventory(
                    llm: llmInventoryInputs(
                        engine: engine,
                        hubCacheDirectory: store.hubCacheDirectory
                    ),
                    activeSTTRepoDirName: activeSTTRepoDirName()
                )
                let models = rows.map {
                    ManagedModelInfo(
                        id: $0.id, module: $0.module, displayName: $0.displayName,
                        sizeBytes: $0.sizeBytes, cached: $0.cached, loaded: $0.loaded,
                        isActive: $0.isActive, deletable: $0.deletable,
                        huggingFaceID: $0.huggingFaceID
                    )
                }
                return try WireResponse.json(ManagedModelsResponse(models: models))
            },
            // `DELETE /v1/models/:id` — remove one model's (or shared-base
            // LoRA adapter's) reclaimable on-disk copies. Unloads it from
            // memory only after the disk delete succeeds (a failed delete
            // leaves the model fully usable, not unloaded-but-present);
            // refuses to delete an active model, an active shared base, or
            // an adapter actively bound on loaded `yooz-quality-v3` (409).
            Endpoint(EndpointSpecs.modelsDelete) { request in
                guard let id = request.pathParameters["id"] else {
                    throw WireError(
                        status: 400, code: "invalid_request",
                        message: "Missing 'id' path parameter"
                    )
                }
                let store = storeFactory()

                if let modelType = LLMModelType(rawValue: id) {
                    let snapshot = await engine.modelManagementSnapshot(
                        hubCacheDirectory: store.hubCacheDirectory
                    )
                    if snapshot.activeModel.rawValue == modelType.rawValue {
                        throw WireError(
                            status: 409, code: "model_active",
                            message: "Cannot delete the active model '\(id)'"
                        )
                    }
                    if modelType == .yoozInstruct4B, snapshot.sharedBaseActive {
                        throw WireError(
                            status: 409, code: "model_active",
                            message: "Cannot delete shared base '\(id)' while "
                                + "'\(TouchUpModelSelection.yoozQuality.rawValue)' is active or loaded in shared-base mode"
                        )
                    }
                    let descriptor = LLMModelCatalog.cacheDescriptors()
                        .first { $0.id == modelType.rawValue }
                    do {
                        let reclaimed = try await store.deleteModel(
                            hfRepoDirName: descriptor?.hfRepoDirName,
                            modelsDirSubdir: descriptor?.modelsDirSubdir
                        )
                        await engine.unload(modelType)
                        return try WireResponse.json(
                            DeleteModelResult(id: id, reclaimedBytes: reclaimed)
                        )
                    } catch {
                        logger.error(
                            "DELETE /v1/models/\(id) failed: \(error.localizedDescription)"
                        )
                        throw WireError(
                            status: 500, code: "delete_failed",
                            message: "Failed to delete '\(id)': \(error.localizedDescription)"
                        )
                    }
                }

                if let adapter = LLMModelCatalog.adapter(id: id) {
                    let snapshot = await engine.modelManagementSnapshot(
                        hubCacheDirectory: store.hubCacheDirectory
                    )
                    if snapshot.protectedAdapterIDs.contains(adapter.id) {
                        throw WireError(
                            status: 409, code: "model_active",
                            message: "Cannot delete adapter '\(id)' while it is active or bound on "
                                + "'\(TouchUpModelSelection.yoozQuality.rawValue)'"
                        )
                    }
                    let descriptor = LLMModelCatalog.cacheDescriptors()
                        .first { $0.id == adapter.id }
                    do {
                        let reclaimed = try await store.deleteModel(
                            hfRepoDirName: descriptor?.hfRepoDirName,
                            modelsDirSubdir: descriptor?.modelsDirSubdir
                        )
                        return try WireResponse.json(
                            DeleteModelResult(id: id, reclaimedBytes: reclaimed)
                        )
                    } catch {
                        logger.error(
                            "DELETE /v1/models/\(id) failed: \(error.localizedDescription)"
                        )
                        throw WireError(
                            status: 500, code: "delete_failed",
                            message: "Failed to delete '\(id)': \(error.localizedDescription)"
                        )
                    }
                }

                if id.hasPrefix("models--") {
                    if id == activeSTTRepoDirName() {
                        throw WireError(
                            status: 409, code: "model_active",
                            message: "Cannot delete the active model '\(id)'"
                        )
                    }
                    do {
                        let reclaimed = try await store.deleteModel(
                            hfRepoDirName: id, modelsDirSubdir: nil
                        )
                        return try WireResponse.json(
                            DeleteModelResult(id: id, reclaimedBytes: reclaimed)
                        )
                    } catch {
                        logger.error(
                            "DELETE /v1/models/\(id) failed: \(error.localizedDescription)"
                        )
                        throw WireError(
                            status: 500, code: "delete_failed",
                            message: "Failed to delete '\(id)': \(error.localizedDescription)"
                        )
                    }
                }

                throw WireError(
                    status: 404, code: "unknown_model",
                    message: "Unknown model '\(id)'"
                )
            },
            // `POST /v1/models/cleanup` — one-shot disk-hygiene migration:
            // collapse superseded snapshots + drop duplicates a
            // higher-priority copy supersedes. Idempotent.
            Endpoint(EndpointSpecs.modelsCleanup) { _ in
                let store = storeFactory()
                do {
                    let report = try await store.cleanupAll(
                        descriptors: LLMModelCatalog.cacheDescriptors()
                    )
                    return try WireResponse.json(ModelCleanupResult(
                        totalReclaimedBytes: report.totalReclaimedBytes,
                        perRepo: report.perRepo
                    ))
                } catch {
                    logger.error(
                        "POST /v1/models/cleanup failed: \(error.localizedDescription)"
                    )
                    throw WireError(
                        status: 500, code: "cleanup_failed",
                        message: "Cleanup failed: \(error.localizedDescription)"
                    )
                }
            },
        ]
    }

    /// LLM rows for the model-management inventory: the cache descriptors
    /// paired with live display/loaded/active state. Reflects actively bound
    /// shared-base adapters and `yooz-instruct-4b` when `yooz-quality-v3` is
    /// active in shared-base mode so `GET /v1/models` `deletable` flags match
    /// `DELETE /v1/models/:id`'s 409 guards.
    static func llmInventoryInputs(
        engine: TouchUpEngine = .shared,
        hubCacheDirectory: URL = EngineConfig.huggingFaceCacheDirectory
    ) async -> [ModelStore.LLMInventoryInput] {
        let snapshot = await engine.modelManagementSnapshot(
            hubCacheDirectory: hubCacheDirectory
        )

        return LLMModelCatalog.cacheDescriptors().map { descriptor in
            if LLMModelCatalog.adapter(id: descriptor.id) != nil {
                let isBound = snapshot.boundQualityAdapterIDs.contains(descriptor.id)
                let isProtected = snapshot.protectedAdapterIDs.contains(descriptor.id)
                return ModelStore.LLMInventoryInput(
                    descriptor: descriptor,
                    displayName: descriptor.id,
                    loaded: isBound,
                    isActive: isProtected
                )
            }
            let row = snapshot.pickerRows.first { $0.id == descriptor.id }
            let catalogLoaded = snapshot.modelInfo
                .first { $0.type.rawValue == descriptor.id }?.isLoaded ?? false
            let isSharedBase = descriptor.id == LLMModelType.yoozInstruct4B.rawValue
            let loaded = catalogLoaded || (isSharedBase && snapshot.qualityLoadedWithSharedBase)
            let isActive = (row?.isActive ?? false) || (isSharedBase && snapshot.sharedBaseActive)
            return ModelStore.LLMInventoryInput(
                descriptor: descriptor,
                displayName: row?.displayName ?? descriptor.id,
                loaded: loaded,
                isActive: isActive
            )
        }
    }
}
