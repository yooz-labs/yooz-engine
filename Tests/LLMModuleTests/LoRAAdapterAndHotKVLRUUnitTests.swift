// LoRAAdapterAndHotKVLRUUnitTests.swift
// LLMModuleTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import MLXLMCommon
import XCTest
@testable import LLMModule

/// CPU-only unit tests for the `adapterId`-keyed byte-budgeted Hot-KV LRU
/// (`HotKVSnapshotCache`) and `LoRAAdapterValidator` / `LoRAAdapterRegistry`
/// configuration, key, and shape checks. Zero Metal GPU calls.
final class LoRAAdapterAndHotKVLRUUnitTests: XCTestCase {

    private struct MockSnapshotEntry: HotKVSnapshotEntry, Equatable {
        let modelId: String
        let adapterId: String
        let systemPromptSHA256: String
        let systemPrompt: String
        let tokenCount: Int
        let prefixTokenIDs: [Int]
        let estimatedBytes: Int
        let isVerifiedPreUser: Bool
    }

    private func makeEntry(
        modelId: String = "yooz-instruct-4b",
        adapterId: String,
        systemPrompt: String,
        tokenCount: Int = 128,
        prefixTokenIDs: [Int]? = nil,
        estimatedBytes: Int = 50 * 1024 * 1024,
        isVerifiedPreUser: Bool = true
    ) -> MockSnapshotEntry {
        MockSnapshotEntry(
            modelId: modelId,
            adapterId: adapterId,
            systemPromptSHA256: EngineConfig.sha256Hex(systemPrompt),
            systemPrompt: systemPrompt,
            tokenCount: tokenCount,
            prefixTokenIDs: prefixTokenIDs ?? Array(0..<tokenCount),
            estimatedBytes: estimatedBytes,
            isVerifiedPreUser: isVerifiedPreUser
        )
    }

    // MARK: - HotKVSnapshotCache Tests

    func testAdapterIdKeyIsolationPreventsCrossAdapterHits() {
        var cache = HotKVSnapshotCache<MockSnapshotEntry>(
            maxBytes: 192 * 1024 * 1024,
            maxSlots: 3
        )
        let prompt = "Proofread this text."
        let hash = EngineConfig.sha256Hex(prompt)

        let vanilla = makeEntry(adapterId: "vanilla", systemPrompt: prompt, tokenCount: 64)
        let touchup = makeEntry(adapterId: "nava-touchup", systemPrompt: prompt, tokenCount: 64)

        cache.insert(vanilla)
        cache.insert(touchup)

        XCTAssertEqual(cache.count, 2)
        let hitVanilla = cache.lookup(
            modelId: "yooz-instruct-4b",
            adapterId: "vanilla",
            promptSHA256: hash,
            systemPrompt: prompt,
            fullTokenIDs: Array(0..<80)
        )
        let hitTouchup = cache.lookup(
            modelId: "yooz-instruct-4b",
            adapterId: "nava-touchup",
            promptSHA256: hash,
            systemPrompt: prompt,
            fullTokenIDs: Array(0..<80)
        )
        let missOther = cache.lookup(
            modelId: "yooz-instruct-4b",
            adapterId: "other-adapter",
            promptSHA256: hash,
            systemPrompt: prompt,
            fullTokenIDs: Array(0..<80)
        )

        XCTAssertEqual(hitVanilla?.adapterId, "vanilla")
        XCTAssertEqual(hitTouchup?.adapterId, "nava-touchup")
        XCTAssertNil(missOther)
    }

    func testThreeHotKVSlotsCoexistUnder192MiBBudgetAndEvictTrueLRU() {
        let mib = 1024 * 1024
        var cache = HotKVSnapshotCache<MockSnapshotEntry>(
            maxBytes: 192 * mib,
            maxSlots: 3
        )

        let stage1 = makeEntry(
            adapterId: "vanilla",
            systemPrompt: "stage1 splitter",
            tokenCount: 100,
            estimatedBytes: 58 * mib
        )
        let full = makeEntry(
            adapterId: "nava-touchup",
            systemPrompt: "touchup full",
            tokenCount: 220,
            estimatedBytes: 60 * mib
        )
        let standard = makeEntry(
            adapterId: "nava-touchup",
            systemPrompt: "touchup standard",
            tokenCount: 180,
            estimatedBytes: 59 * mib
        )

        cache.insert(stage1)
        cache.insert(full)
        cache.insert(standard)

        XCTAssertEqual(cache.count, 3)
        XCTAssertEqual(cache.totalBytes, (58 + 60 + 59) * mib)
        XCTAssertLessThanOrEqual(cache.totalBytes, 192 * mib)

        // Touch `stage1` so it becomes MRU; `full` becomes LRU.
        let stage1Hit = cache.lookup(
            modelId: stage1.modelId,
            adapterId: stage1.adapterId,
            promptSHA256: stage1.systemPromptSHA256,
            systemPrompt: stage1.systemPrompt
        )
        XCTAssertNotNil(stage1Hit)

        // Insert a 4th slot -> `full` (LRU) must be evicted, `stage1` and `standard` stay warm.
        let extra = makeEntry(
            adapterId: "nava-touchup",
            systemPrompt: "validate prompt",
            tokenCount: 150,
            estimatedBytes: 55 * mib
        )
        let evicted = cache.insert(extra)
        XCTAssertEqual(evicted, [full.slotKey])
        XCTAssertEqual(cache.count, 3)
        XCTAssertLessThanOrEqual(cache.totalBytes, 192 * mib)

        XCTAssertNotNil(cache.lookup(
            modelId: stage1.modelId,
            adapterId: stage1.adapterId,
            promptSHA256: stage1.systemPromptSHA256,
            systemPrompt: stage1.systemPrompt
        ))
        XCTAssertNil(cache.lookup(
            modelId: full.modelId,
            adapterId: full.adapterId,
            promptSHA256: full.systemPromptSHA256,
            systemPrompt: full.systemPrompt
        ))
    }

    func testByteBudgetEvictionEvenBelowSlotLimit() {
        let mib = 1024 * 1024
        var cache = HotKVSnapshotCache<MockSnapshotEntry>(
            maxBytes: 192 * mib,
            maxSlots: 5
        )

        let slotA = makeEntry(adapterId: "vanilla", systemPrompt: "A", estimatedBytes: 90 * mib)
        let slotB = makeEntry(adapterId: "nava-touchup", systemPrompt: "B", estimatedBytes: 90 * mib)
        let slotC = makeEntry(adapterId: "nava-touchup", systemPrompt: "C", estimatedBytes: 80 * mib)

        cache.insert(slotA)
        cache.insert(slotB)
        XCTAssertEqual(cache.totalBytes, 180 * mib)

        // 180 + 80 = 260 > 192 -> must evict slotA (leaving 90 + 80 = 170 <= 192).
        let evicted = cache.insert(slotC)
        XCTAssertEqual(evicted, [slotA.slotKey])
        XCTAssertEqual(cache.count, 2)
        XCTAssertEqual(cache.totalBytes, 170 * mib)

        // Oversized entry > 192 MiB must be skipped without disturbing existing slots.
        let huge = makeEntry(adapterId: "vanilla", systemPrompt: "HUGE", estimatedBytes: 200 * mib)
        let evictedByHuge = cache.insert(huge)
        XCTAssertTrue(evictedByHuge.isEmpty)
        XCTAssertEqual(cache.count, 2)
        XCTAssertEqual(cache.totalBytes, 170 * mib)
    }

    func testPrefixTokenIDVerificationRejectsMismatchedPrefixTokens() {
        var cache = HotKVSnapshotCache<MockSnapshotEntry>()
        let prompt = "Proofread this."
        let entry = makeEntry(
            adapterId: "vanilla",
            systemPrompt: prompt,
            tokenCount: 4,
            prefixTokenIDs: [10, 20, 30, 40],
            estimatedBytes: 1024
        )
        cache.insert(entry)

        // Same prompt & hash, but different leading token IDs -> must miss.
        let mismatch = cache.lookup(
            modelId: entry.modelId,
            adapterId: "vanilla",
            promptSHA256: entry.systemPromptSHA256,
            systemPrompt: prompt,
            fullTokenIDs: [10, 20, 99, 40, 50]
        )
        XCTAssertNil(mismatch)

        // Too-short fullTokenIDs (not strictly longer than tokenCount) -> must miss.
        let tooShort = cache.lookup(
            modelId: entry.modelId,
            adapterId: "vanilla",
            promptSHA256: entry.systemPromptSHA256,
            systemPrompt: prompt,
            fullTokenIDs: [10, 20, 30, 40]
        )
        XCTAssertNil(tooShort)

        // Exact prefix match with > tokenCount tokens -> must hit.
        let exact = cache.lookup(
            modelId: entry.modelId,
            adapterId: "vanilla",
            promptSHA256: entry.systemPromptSHA256,
            systemPrompt: prompt,
            fullTokenIDs: [10, 20, 30, 40, 50, 60]
        )
        XCTAssertEqual(exact, entry)
    }

    func testClearPromptKVCacheDropsAllSlotsOnBackend() async {
        let backend = MLXLLMBackend.create(for: .yoozInstruct4B)
        let snapVanilla = CachedPromptKVSnapshot(
            modelId: LLMModelType.yoozInstruct4B.rawValue,
            adapterId: "vanilla",
            systemPromptSHA256: EngineConfig.sha256Hex("stage1"),
            systemPrompt: "stage1",
            tokenCount: 16,
            prefixTokenIDs: Array(0..<16),
            layerStates: [],
            estimatedBytes: 1024,
            isVerifiedPreUser: true
        )
        let snapTouchup = CachedPromptKVSnapshot(
            modelId: LLMModelType.yoozInstruct4B.rawValue,
            adapterId: "nava-touchup",
            systemPromptSHA256: EngineConfig.sha256Hex("full"),
            systemPrompt: "full",
            tokenCount: 24,
            prefixTokenIDs: Array(0..<24),
            layerStates: [],
            estimatedBytes: 2048,
            isVerifiedPreUser: true
        )

        await backend.seedSnapshotForTesting(snapVanilla)
        await backend.applySnapshotOutcome(snapshot: snapTouchup, shouldInvalidate: false)

        let before = await backend.promptKVCacheStats()
        XCTAssertEqual(before.slotCount, 2)
        XCTAssertEqual(before.totalBytes, 3072)

        let hasVanilla = await backend.hasVerifiedPrefixSnapshot(for: "stage1", adapterId: "vanilla")
        let hasTouchup = await backend.hasVerifiedPrefixSnapshot(for: "full", adapterId: "nava-touchup")
        let crossMiss = await backend.hasVerifiedPrefixSnapshot(for: "full", adapterId: "vanilla")
        XCTAssertTrue(hasVanilla)
        XCTAssertTrue(hasTouchup)
        XCTAssertFalse(crossMiss)

        await backend.clearPromptKVCache()
        let after = await backend.promptKVCacheStats()
        XCTAssertEqual(after.slotCount, 0)
        XCTAssertEqual(after.totalBytes, 0)
    }

    // MARK: - LoRAAdapterValidator & Registry CPU Tests

    private func writeSyntheticAdapterDir(
        configJSON: [String: Any],
        tensors: [String: (dtype: String, shape: [Int])]
    ) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("lora-unit-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let configData = try JSONSerialization.data(withJSONObject: configJSON, options: [.prettyPrinted])
        try configData.write(to: dir.appendingPathComponent("adapter_config.json"))

        var headerDict: [String: Any] = [:]
        var offset = 0
        for (name, spec) in tensors.sorted(by: { $0.key < $1.key }) {
            let elemCount = spec.shape.reduce(1, *)
            let byteWidth = (spec.dtype == "F32") ? 4 : 2
            let byteLen = elemCount * byteWidth
            headerDict[name] = [
                "dtype": spec.dtype,
                "shape": spec.shape,
                "data_offsets": [offset, offset + byteLen],
            ]
            offset += byteLen
        }
        let headerJSON = try JSONSerialization.data(withJSONObject: headerDict, options: [.sortedKeys])
        var fileData = Data()
        var headerLenLE = UInt64(headerJSON.count).littleEndian
        withUnsafeBytes(of: &headerLenLE) { fileData.append(contentsOf: $0) }
        fileData.append(headerJSON)
        fileData.append(Data(count: offset))
        try fileData.write(to: dir.appendingPathComponent("adapters.safetensors"))
        return dir
    }

    func testValidatorRejectsMalformedConfigKeysAndShapes() throws {
        // 1. Valid synthetic adapter passes both header and model-dimension checks.
        let validDir = try writeSyntheticAdapterDir(
            configJSON: [
                "fine_tune_type": "lora",
                "num_layers": 16,
                "lora_parameters": ["rank": 8, "scale": 20.0],
            ],
            tensors: [
                "language_model.model.layers.16.mlp.down_proj.lora_a": ("F32", [9216, 8]),
                "language_model.model.layers.16.mlp.down_proj.lora_b": ("F32", [8, 2560]),
            ]
        )
        defer { try? FileManager.default.removeItem(at: validDir) }

        let manifest = try LoRAAdapterValidator.validateDirectory(
            at: validDir,
            expectedLayerDimensions: [
                "language_model.model.layers.16.mlp.down_proj": (inDim: 9216, outDim: 2560)
            ]
        )
        XCTAssertEqual(manifest.rank, 8)
        XCTAssertEqual(manifest.numLayers, 16)
        XCTAssertEqual(manifest.tensorCount, 2)

        // 2. Dimension mismatch against model layer shape is caught.
        XCTAssertThrowsError(
            try LoRAAdapterValidator.validateDirectory(
                at: validDir,
                expectedLayerDimensions: [
                    "language_model.model.layers.16.mlp.down_proj": (inDim: 2560, outDim: 2560)
                ]
            )
        ) { error in
            XCTAssertEqual(
                error as? LoRAAdapterRegistryError,
                .shapeMismatch(
                    path: "language_model.model.layers.16.mlp.down_proj.lora_a",
                    expected: [2560, 8],
                    actual: [9216, 8]
                )
            )
        }

        // 3. Missing target layer on model is caught.
        XCTAssertThrowsError(
            try LoRAAdapterValidator.validateDirectory(
                at: validDir,
                expectedLayerDimensions: [:]
            )
        ) { error in
            XCTAssertEqual(
                error as? LoRAAdapterRegistryError,
                .missingTargetLayer("language_model.model.layers.16.mlp.down_proj")
            )
        }

        // 4. Unexpected tensor key is caught.
        let badKeyDir = try writeSyntheticAdapterDir(
            configJSON: [
                "fine_tune_type": "lora",
                "num_layers": 16,
                "lora_parameters": ["rank": 8, "scale": 20.0],
            ],
            tensors: [
                "language_model.model.layers.16.mlp.down_proj.weight": ("F32", [2560, 9216]),
            ]
        )
        defer { try? FileManager.default.removeItem(at: badKeyDir) }
        XCTAssertThrowsError(try LoRAAdapterValidator.validateDirectory(at: badKeyDir)) { error in
            XCTAssertEqual(
                error as? LoRAAdapterRegistryError,
                .invalidTensorKey("language_model.model.layers.16.mlp.down_proj.weight")
            )
        }

        // 5. Unpaired tensor (.lora_a without .lora_b) is caught.
        let unpairedDir = try writeSyntheticAdapterDir(
            configJSON: [
                "fine_tune_type": "lora",
                "num_layers": 16,
                "lora_parameters": ["rank": 8, "scale": 20.0],
            ],
            tensors: [
                "language_model.model.layers.16.mlp.down_proj.lora_a": ("F32", [9216, 8]),
            ]
        )
        defer { try? FileManager.default.removeItem(at: unpairedDir) }
        XCTAssertThrowsError(try LoRAAdapterValidator.validateDirectory(at: unpairedDir)) { error in
            XCTAssertEqual(
                error as? LoRAAdapterRegistryError,
                .unpairedAdapterTensors(
                    missingA: [],
                    missingB: ["language_model.model.layers.16.mlp.down_proj"]
                )
            )
        }

        // 6. Rank mismatch in lora_b is caught.
        let badRankDir = try writeSyntheticAdapterDir(
            configJSON: [
                "fine_tune_type": "lora",
                "num_layers": 16,
                "lora_parameters": ["rank": 8, "scale": 20.0],
            ],
            tensors: [
                "language_model.model.layers.16.mlp.down_proj.lora_a": ("F32", [9216, 8]),
                "language_model.model.layers.16.mlp.down_proj.lora_b": ("F32", [16, 2560]),
            ]
        )
        defer { try? FileManager.default.removeItem(at: badRankDir) }
        XCTAssertThrowsError(try LoRAAdapterValidator.validateDirectory(at: badRankDir)) { error in
            XCTAssertEqual(
                error as? LoRAAdapterRegistryError,
                .shapeMismatch(
                    path: "language_model.model.layers.16.mlp.down_proj.lora_b",
                    expected: [8, -1],
                    actual: [16, 2560]
                )
            )
        }
    }

    func testRegistryRejectsReservedAndEmptyAdapterIDs() throws {
        let registry = LoRAAdapterRegistry()
        let dummyURL = URL(fileURLWithPath: "/tmp")

        XCTAssertThrowsError(try registry.registerAdapter(id: "", directory: dummyURL)) { error in
            XCTAssertEqual(error as? LoRAAdapterRegistryError, .emptyAdapterID)
        }
        XCTAssertThrowsError(try registry.registerAdapter(id: "vanilla", directory: dummyURL)) { error in
            XCTAssertEqual(error as? LoRAAdapterRegistryError, .reservedAdapterID("vanilla"))
        }
        XCTAssertEqual(registry.currentActiveAdapterID, "vanilla")
    }

    func testRealNavaTouchUpAdapterManifestOnDiskIfPresent() throws {
        let adapterDir = URL(fileURLWithPath: "/Volumes/S1/yooz/research/issue-24/results/finetune/kd-quality/adapters")
        let safetensorsPath = adapterDir.appendingPathComponent("adapters.safetensors").path
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: safetensorsPath),
            "Local Spike-0 adapter weights not present on disk"
        )

        let manifest = try LoRAAdapterValidator.validateDirectory(at: adapterDir)
        XCTAssertEqual(manifest.numLayers, 16)
        XCTAssertEqual(manifest.rank, 8)
        XCTAssertEqual(manifest.scale, 20.0)
        XCTAssertEqual(manifest.tensorCount, 248)
        XCTAssertEqual(manifest.layerDimensions.count, 124)
        XCTAssertEqual(manifest.tensorDTypes, ["F32"])
        XCTAssertEqual(
            manifest.layerDimensions["language_model.model.layers.16.linear_attn.in_proj_a"]?.inDim,
            2560
        )
        XCTAssertEqual(
            manifest.layerDimensions["language_model.model.layers.16.linear_attn.in_proj_a"]?.outDim,
            32
        )
        XCTAssertEqual(
            manifest.layerDimensions["language_model.model.layers.31.self_attn.v_proj"]?.inDim,
            2560
        )
        XCTAssertEqual(
            manifest.layerDimensions["language_model.model.layers.31.self_attn.v_proj"]?.outDim,
            1024
        )
    }
}
