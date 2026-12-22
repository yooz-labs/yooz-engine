// ModelManagementEndpointsTests.swift
// LLMModuleTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import XCTest
@testable import LLMModule

/// Unit tests for `ModelManagementEndpoints` adapter deletion, active
/// shared-base protection, and `yooz-quality-v3` estimated size parity.
/// Runs 100% CPU-only against an isolated temp `ModelStore` and fresh
/// `TouchUpEngine` with mock `LLMBackend` instances.
final class ModelManagementEndpointsTests: XCTestCase {
    private actor MockBackend: LLMBackend {
        let identifier: String
        let modelType: LLMModelType
        var isLoaded: Bool
        let downloadProgress: Double = 0
        var registeredAdapterIDs: [String]
        let isModelCached: Bool = true

        init(
            modelType: LLMModelType,
            isLoaded: Bool,
            registeredAdapterIDs: [String] = []
        ) {
            self.identifier = modelType.rawValue
            self.modelType = modelType
            self.isLoaded = isLoaded
            self.registeredAdapterIDs = registeredAdapterIDs
        }

        func load() async throws {
            isLoaded = true
        }

        func unload() {
            isLoaded = false
            registeredAdapterIDs = []
        }

        func generate(
            prompt: String,
            systemPrompt: String,
            workloadClass: MLXWorkloadClass,
            postProcess: Bool
        ) async throws -> String {
            prompt
        }

        func prewarm(
            systemPrompt: String,
            workloadClass: MLXWorkloadClass
        ) async throws -> MLXPrewarmOutcome {
            MLXPrewarmOutcome(wasHit: false, tokenCount: 0, promptSHA256: "", elapsedMs: 0)
        }

        func clearSessionIfLoaded() -> Bool { false }
        func clearSession() {}
        func resetForNewSession() async {}
    }

    private struct TempStoreFixture {
        let hubDir: URL
        let store: ModelStore
        let cleanup: () -> Void
    }

    private func makeTempStore() throws -> TempStoreFixture {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(
            "model-mgmt-tests-\(UUID().uuidString)"
        )
        let hubDir = root.appendingPathComponent("hub")
        let modelsDir = root.appendingPathComponent("models")
        try fm.createDirectory(at: hubDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: modelsDir, withIntermediateDirectories: true)
        let store = ModelStore(hubCacheDirectory: hubDir, modelsDirectory: modelsDir)
        return TempStoreFixture(hubDir: hubDir, store: store, cleanup: { try? fm.removeItem(at: root) })
    }

    private func seedHubRepo(hubDir: URL, huggingFaceID: String, byteCount: Int = 8_192) throws -> URL {
        let fm = FileManager.default
        let dirName = try XCTUnwrap(ModelCacheDescriptor.hubRepoDirName(forHuggingFaceID: huggingFaceID))
        let repo = hubDir.appendingPathComponent(dirName)
        let blobs = repo.appendingPathComponent("blobs")
        try fm.createDirectory(at: blobs, withIntermediateDirectories: true)
        try Data(repeating: 0xAB, count: byteCount).write(to: blobs.appendingPathComponent("weights"))
        return repo
    }

    private func makeTable(engine: TouchUpEngine, store: ModelStore) -> EndpointTable {
        EndpointTable.trusted(
            ModelManagementEndpoints.endpoints(
                engine: engine,
                storeFactory: { store },
                activeSTTRepoDirName: { nil }
            )
        )
    }

    private func sendDelete(_ table: EndpointTable, id: String) async throws -> WireResponse {
        let match = try XCTUnwrap(table.match(method: .delete, path: "/v1/models/\(id)"))
        return try await match.endpoint.handler(WireRequest(pathParameters: match.pathParameters))
    }

    private func sendInventory(_ table: EndpointTable) async throws -> ManagedModelsResponse {
        let match = try XCTUnwrap(table.match(method: .get, path: "/v1/models"))
        let response = try await match.endpoint.handler(WireRequest())
        XCTAssertEqual(response.status, 200)
        return try JSONDecoder().decode(ManagedModelsResponse.self, from: response.body)
    }

    // MARK: - Estimated Size Parity

    func testYoozQualityEstimatedSizeMatchesCatalogAndSelection() {
        let expected: Int64 = 2460 * 1024 * 1024
        XCTAssertEqual(LLMModelType.yoozQuality.estimatedSize, expected)
        XCTAssertEqual(TouchUpModelSelection.yoozQuality.estimatedSize, expected)
    }

    // MARK: - Adapter Deletion & Active Bound Guard

    func testDeleteAdaptersSucceedsWhenNotBoundOnLoadedQuality() async throws {
        let fixture = try makeTempStore()
        defer { fixture.cleanup() }
        let hubDir = fixture.hubDir
        let store = fixture.store

        let touchUpAdapter = try XCTUnwrap(LLMModelCatalog.adapter(id: "nava-touchup"))
        let structureAdapter = try XCTUnwrap(LLMModelCatalog.adapter(id: "nava-structure"))
        let touchUpRepo = try seedHubRepo(hubDir: hubDir, huggingFaceID: touchUpAdapter.huggingFaceID)
        let structureRepo = try seedHubRepo(hubDir: hubDir, huggingFaceID: structureAdapter.huggingFaceID)

        let engine = TouchUpEngine()
        _ = try await engine.setActiveModel(.yoozLight, preload: false)
        let table = makeTable(engine: engine, store: store)

        let before = try await sendInventory(table)
        XCTAssertEqual(before.models.first { $0.id == "nava-touchup" }?.deletable, true)
        XCTAssertEqual(before.models.first { $0.id == "nava-structure" }?.deletable, true)

        let delTouchUp = try await sendDelete(table, id: "nava-touchup")
        XCTAssertEqual(delTouchUp.status, 200)
        let resTouchUp = try JSONDecoder().decode(DeleteModelResult.self, from: delTouchUp.body)
        XCTAssertEqual(resTouchUp.id, "nava-touchup")
        XCTAssertGreaterThan(resTouchUp.reclaimedBytes, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: touchUpRepo.path))

        let delStructure = try await sendDelete(table, id: "nava-structure")
        XCTAssertEqual(delStructure.status, 200)
        let resStructure = try JSONDecoder().decode(DeleteModelResult.self, from: delStructure.body)
        XCTAssertEqual(resStructure.id, "nava-structure")
        XCTAssertGreaterThan(resStructure.reclaimedBytes, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: structureRepo.path))
    }

    func testDeleteAdapterReturns409WhenActivelyBoundOnLoadedQuality() async throws {
        let fixture = try makeTempStore()
        defer { fixture.cleanup() }
        let hubDir = fixture.hubDir
        let store = fixture.store

        let touchUpAdapter = try XCTUnwrap(LLMModelCatalog.adapter(id: "nava-touchup"))
        let structureAdapter = try XCTUnwrap(LLMModelCatalog.adapter(id: "nava-structure"))
        let touchUpRepo = try seedHubRepo(hubDir: hubDir, huggingFaceID: touchUpAdapter.huggingFaceID)
        let structureRepo = try seedHubRepo(hubDir: hubDir, huggingFaceID: structureAdapter.huggingFaceID)

        let engine = TouchUpEngine(backendFactory: { type, _ in
            if type == .yoozQuality {
                return MockBackend(
                    modelType: .yoozQuality,
                    isLoaded: true,
                    registeredAdapterIDs: ["nava-touchup", "nava-structure"]
                )
            }
            return MockBackend(modelType: type, isLoaded: false)
        })
        _ = try await engine.setActiveModel(.yoozQuality, preload: false)
        // Materialize backend entry via preloadModel (mock returns immediately).
        try await engine.preloadModel(.yoozQuality)

        let table = makeTable(engine: engine, store: store)

        let inventory = try await sendInventory(table)
        XCTAssertEqual(inventory.models.first { $0.id == "nava-touchup" }?.isActive, true)
        XCTAssertEqual(inventory.models.first { $0.id == "nava-touchup" }?.deletable, false)
        XCTAssertEqual(inventory.models.first { $0.id == "nava-structure" }?.isActive, true)
        XCTAssertEqual(inventory.models.first { $0.id == "nava-structure" }?.deletable, false)

        for adapterID in ["nava-touchup", "nava-structure"] {
            do {
                _ = try await sendDelete(table, id: adapterID)
                XCTFail("Expected 409 model_active when deleting bound adapter \(adapterID)")
            } catch let error as WireError {
                XCTAssertEqual(error.status, 409)
                XCTAssertEqual(error.code, "model_active")
            }
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: touchUpRepo.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: structureRepo.path))
    }

    // MARK: - Shared Base (`yooz-instruct-4b`) Protection

    func testDeleteSharedBaseReturns409WhenQualityIsActiveInSharedBaseMode() async throws {
        let fixture = try makeTempStore()
        defer { fixture.cleanup() }
        let hubDir = fixture.hubDir
        let store = fixture.store

        let baseRepo = try seedHubRepo(
            hubDir: hubDir,
            huggingFaceID: LLMModelType.yoozInstruct4B.huggingFaceID
        )

        let engine = TouchUpEngine(backendFactory: { type, _ in
            if type == .yoozQuality {
                return MockBackend(
                    modelType: .yoozQuality,
                    isLoaded: true,
                    registeredAdapterIDs: ["nava-touchup"]
                )
            }
            return MockBackend(modelType: type, isLoaded: false)
        })
        _ = try await engine.setActiveModel(.yoozQuality, preload: false)
        try await engine.preloadModel(.yoozQuality)

        let table = makeTable(engine: engine, store: store)

        let inventory = try await sendInventory(table)
        let baseRow = try XCTUnwrap(inventory.models.first { $0.id == "yooz-instruct-4b" })
        XCTAssertTrue(baseRow.isActive)
        XCTAssertTrue(baseRow.loaded)
        XCTAssertFalse(baseRow.deletable)

        do {
            _ = try await sendDelete(table, id: "yooz-instruct-4b")
            XCTFail("Expected 409 model_active when deleting active shared base")
        } catch let error as WireError {
            XCTAssertEqual(error.status, 409)
            XCTAssertEqual(error.code, "model_active")
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: baseRepo.path))
    }

    func testDeleteSharedBaseSucceedsWhenLightIsActive() async throws {
        let fixture = try makeTempStore()
        defer { fixture.cleanup() }
        let hubDir = fixture.hubDir
        let store = fixture.store

        let baseRepo = try seedHubRepo(
            hubDir: hubDir,
            huggingFaceID: LLMModelType.yoozInstruct4B.huggingFaceID
        )

        let engine = TouchUpEngine()
        _ = try await engine.setActiveModel(.yoozLight, preload: false)
        let table = makeTable(engine: engine, store: store)

        let inventory = try await sendInventory(table)
        let baseRow = try XCTUnwrap(inventory.models.first { $0.id == "yooz-instruct-4b" })
        XCTAssertFalse(baseRow.isActive)
        XCTAssertTrue(baseRow.deletable)

        let response = try await sendDelete(table, id: "yooz-instruct-4b")
        XCTAssertEqual(response.status, 200)
        let result = try JSONDecoder().decode(DeleteModelResult.self, from: response.body)
        XCTAssertEqual(result.id, "yooz-instruct-4b")
        XCTAssertGreaterThan(result.reclaimedBytes, 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: baseRepo.path))
    }

    func testDeleteSharedBaseReturns409WhenLightActiveButQualityLoadedInSharedBaseMode() async throws {
        let fixture = try makeTempStore()
        defer { fixture.cleanup() }
        let hubDir = fixture.hubDir
        let store = fixture.store

        let baseRepo = try seedHubRepo(
            hubDir: hubDir,
            huggingFaceID: LLMModelType.yoozInstruct4B.huggingFaceID
        )
        let touchUpAdapter = try XCTUnwrap(LLMModelCatalog.adapter(id: "nava-touchup"))
        let touchUpRepo = try seedHubRepo(hubDir: hubDir, huggingFaceID: touchUpAdapter.huggingFaceID)

        let engine = TouchUpEngine(backendFactory: { type, _ in
            if type == .yoozQuality {
                return MockBackend(
                    modelType: .yoozQuality,
                    isLoaded: true,
                    registeredAdapterIDs: ["nava-touchup"]
                )
            }
            return MockBackend(modelType: type, isLoaded: false)
        })
        // Active picker stays on Light while Quality is preloaded in shared-base mode.
        _ = try await engine.setActiveModel(.yoozLight, preload: false)
        try await engine.preloadModel(.yoozQuality)

        let table = makeTable(engine: engine, store: store)
        let inventory = try await sendInventory(table)
        let baseRow = try XCTUnwrap(inventory.models.first { $0.id == "yooz-instruct-4b" })
        XCTAssertTrue(baseRow.isActive)
        XCTAssertTrue(baseRow.loaded)
        XCTAssertFalse(baseRow.deletable)

        for protectedID in ["yooz-instruct-4b", "nava-touchup"] {
            do {
                _ = try await sendDelete(table, id: protectedID)
                XCTFail("Expected 409 model_active for \(protectedID) while Quality stays loaded")
            } catch let error as WireError {
                XCTAssertEqual(error.status, 409)
                XCTAssertEqual(error.code, "model_active")
            }
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: baseRepo.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: touchUpRepo.path))
    }

    func testDeleteSharedBaseAndTouchUpAdapterReturn409WhenQualityUnloadedInSharedBaseMode() async throws {
        let fixture = try makeTempStore()
        defer { fixture.cleanup() }
        let hubDir = fixture.hubDir
        let store = fixture.store

        let baseRepo = try seedHubRepo(
            hubDir: hubDir,
            huggingFaceID: LLMModelType.yoozInstruct4B.huggingFaceID
        )
        let touchUpAdapter = try XCTUnwrap(LLMModelCatalog.adapter(id: "nava-touchup"))
        let structureAdapter = try XCTUnwrap(LLMModelCatalog.adapter(id: "nava-structure"))
        let touchUpRepo = try seedHubRepo(hubDir: hubDir, huggingFaceID: touchUpAdapter.huggingFaceID)
        let structureRepo = try seedHubRepo(hubDir: hubDir, huggingFaceID: structureAdapter.huggingFaceID)

        // Quality is selected as active, NOT loaded, and default shared-base plan is active.
        let engine = TouchUpEngine()
        _ = try await engine.setActiveModel(.yoozQuality, preload: false)

        let table = makeTable(engine: engine, store: store)
        let inventory = try await sendInventory(table)

        let baseRow = try XCTUnwrap(inventory.models.first { $0.id == "yooz-instruct-4b" })
        XCTAssertTrue(baseRow.isActive)
        XCTAssertFalse(baseRow.loaded)
        XCTAssertFalse(baseRow.deletable)

        let touchUpRow = try XCTUnwrap(inventory.models.first { $0.id == "nava-touchup" })
        XCTAssertTrue(touchUpRow.isActive)
        XCTAssertFalse(touchUpRow.loaded)
        XCTAssertFalse(touchUpRow.deletable)

        // Optional nava-structure is NOT loaded and NOT required for shared-base Quality, so it remains deletable.
        let structureRow = try XCTUnwrap(inventory.models.first { $0.id == "nava-structure" })
        XCTAssertFalse(structureRow.isActive)
        XCTAssertTrue(structureRow.deletable)

        for protectedID in ["yooz-instruct-4b", "nava-touchup"] {
            do {
                _ = try await sendDelete(table, id: protectedID)
                XCTFail("Expected 409 model_active for \(protectedID) when Quality is active in shared-base mode")
            } catch let error as WireError {
                XCTAssertEqual(error.status, 409)
                XCTAssertEqual(error.code, "model_active")
            }
        }
        XCTAssertTrue(FileManager.default.fileExists(atPath: baseRepo.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: touchUpRepo.path))

        let deletedStructure = try await sendDelete(table, id: "nava-structure")
        XCTAssertEqual(deletedStructure.status, 200)
        XCTAssertFalse(FileManager.default.fileExists(atPath: structureRepo.path))
    }
}
