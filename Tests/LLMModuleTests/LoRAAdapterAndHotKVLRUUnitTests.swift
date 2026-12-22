// LoRAAdapterAndHotKVLRUUnitTests.swift
// LLMModuleTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import MLX
import MLXLMCommon
import MLXNN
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
        XCTAssertTrue(cache.insert(extra))
        XCTAssertEqual(cache.count, 3)
        XCTAssertEqual(cache.orderedKeys, [standard.slotKey, stage1.slotKey, extra.slotKey])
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
        XCTAssertTrue(cache.insert(slotC))
        XCTAssertEqual(cache.count, 2)
        XCTAssertEqual(cache.orderedKeys, [slotB.slotKey, slotC.slotKey])
        XCTAssertEqual(cache.totalBytes, 170 * mib)

        // Oversized entry > 192 MiB must be skipped without disturbing existing slots.
        let huge = makeEntry(adapterId: "vanilla", systemPrompt: "HUGE", estimatedBytes: 200 * mib)
        XCTAssertFalse(cache.insert(huge))
        XCTAssertEqual(cache.count, 2)
        XCTAssertEqual(cache.totalBytes, 170 * mib)
    }

    func testKeyReplacementMultiSlotEvictionZeroLimitsAndRemoveUnverifiedAndByAdapterId() {
        let mib = 1024 * 1024
        var cache = HotKVSnapshotCache<MockSnapshotEntry>(
            maxBytes: 100 * mib,
            maxSlots: 5
        )

        let slotA = makeEntry(adapterId: "vanilla", systemPrompt: "A", estimatedBytes: 30 * mib)
        let slotB = makeEntry(adapterId: "nava-touchup", systemPrompt: "B", estimatedBytes: 30 * mib)
        let slotC = makeEntry(adapterId: "nava-touchup", systemPrompt: "C", estimatedBytes: 30 * mib)
        XCTAssertTrue(cache.insert(slotA))
        XCTAssertTrue(cache.insert(slotB))
        XCTAssertTrue(cache.insert(slotC))
        XCTAssertEqual(cache.totalBytes, 90 * mib)

        // Key-replacement byte accounting: replace slotB (30 MiB) with 35 MiB same key.
        let slotBUpdated = makeEntry(adapterId: "nava-touchup", systemPrompt: "B", estimatedBytes: 35 * mib)
        XCTAssertTrue(cache.insert(slotBUpdated))
        XCTAssertEqual(cache.count, 3)
        XCTAssertEqual(cache.totalBytes, 95 * mib)
        XCTAssertEqual(cache.orderedKeys, [slotA.slotKey, slotC.slotKey, slotBUpdated.slotKey])

        // Multi-entry eviction: inserting a 60 MiB entry requires evicting BOTH slotA (30) and slotC (30).
        let big = makeEntry(adapterId: "vanilla", systemPrompt: "BIG", estimatedBytes: 60 * mib)
        XCTAssertTrue(cache.insert(big))
        XCTAssertEqual(cache.count, 2)
        XCTAssertEqual(cache.totalBytes, 95 * mib)
        XCTAssertEqual(cache.orderedKeys, [slotBUpdated.slotKey, big.slotKey])

        // Replacing an existing key with an oversized entry returns false and keeps existing state.
        let oversizedReplace = makeEntry(adapterId: "nava-touchup", systemPrompt: "B", estimatedBytes: 120 * mib)
        XCTAssertFalse(cache.insert(oversizedReplace))
        XCTAssertEqual(cache.count, 2)
        XCTAssertEqual(cache.totalBytes, 95 * mib)

        // removeAll(forAdapterId:) drops only that adapter's slots.
        cache.removeAll(forAdapterId: "nava-touchup")
        XCTAssertEqual(cache.count, 1)
        XCTAssertEqual(cache.totalBytes, 60 * mib)
        XCTAssertEqual(cache.orderedKeys, [big.slotKey])

        // removeUnverified() purges only unverified entries.
        let unverified = makeEntry(
            adapterId: "nava-touchup",
            systemPrompt: "UNVERIFIED",
            estimatedBytes: 10 * mib,
            isVerifiedPreUser: false
        )
        XCTAssertTrue(cache.insert(unverified))
        XCTAssertEqual(cache.count, 2)
        XCTAssertEqual(cache.totalBytes, 70 * mib)
        cache.removeUnverified()
        XCTAssertEqual(cache.count, 1)
        XCTAssertEqual(cache.totalBytes, 60 * mib)
        XCTAssertEqual(cache.orderedKeys, [big.slotKey])

        // Zero limits reject inserts cleanly.
        var zeroSlotCache = HotKVSnapshotCache<MockSnapshotEntry>(maxBytes: 100 * mib, maxSlots: 0)
        XCTAssertFalse(zeroSlotCache.insert(slotA))
        XCTAssertTrue(zeroSlotCache.isEmpty)
        var zeroByteCache = HotKVSnapshotCache<MockSnapshotEntry>(maxBytes: 0, maxSlots: 3)
        XCTAssertFalse(zeroByteCache.insert(slotA))
        XCTAssertTrue(zeroByteCache.isEmpty)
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

    func testBackendUnregisterAdapterPurgesOnlyTargetAdapterHotKVSlotsAndOversizedOutcomeReturnsFalse() async throws {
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
        let oversized = CachedPromptKVSnapshot(
            modelId: LLMModelType.yoozInstruct4B.rawValue,
            adapterId: "vanilla",
            systemPromptSHA256: EngineConfig.sha256Hex("huge"),
            systemPrompt: "huge",
            tokenCount: 32,
            prefixTokenIDs: Array(0..<32),
            layerStates: [],
            estimatedBytes: 300 * 1024 * 1024,
            isVerifiedPreUser: true
        )

        let retainedVanilla = await backend.applySnapshotOutcome(snapshot: snapVanilla, shouldInvalidate: false)
        let retainedTouchup = await backend.applySnapshotOutcome(snapshot: snapTouchup, shouldInvalidate: false)
        let retainedHuge = await backend.applySnapshotOutcome(snapshot: oversized, shouldInvalidate: false)
        XCTAssertTrue(retainedVanilla)
        XCTAssertTrue(retainedTouchup)
        XCTAssertFalse(retainedHuge)

        _ = try await backend.unregisterLoRAAdapter(id: "nava-touchup")
        let stats = await backend.promptKVCacheStats()
        XCTAssertEqual(stats.slotCount, 1)
        XCTAssertEqual(stats.totalBytes, 1024)
        let hasVanilla = await backend.hasVerifiedPrefixSnapshot(for: "stage1", adapterId: "vanilla")
        let hasTouchup = await backend.hasVerifiedPrefixSnapshot(for: "full", adapterId: "nava-touchup")
        XCTAssertTrue(hasVanilla)
        XCTAssertFalse(hasTouchup)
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

    func testValidatorRejectsNonFiniteScaleBadCountsUnsupportedDTypeAndOverflowingHeaders() throws {
        // 1. Non-finite scale (JSON 1e39 fits in Double, overflows Float to .infinity or fails decode)
        let infScaleDir = try writeSyntheticAdapterDir(
            configJSON: [
                "fine_tune_type": "lora",
                "num_layers": 2,
                "lora_parameters": ["rank": 2, "scale": 1e39],
            ],
            tensors: [
                "layers.0.proj_a.lora_a": ("F32", [4, 2]),
                "layers.0.proj_a.lora_b": ("F32", [2, 4]),
            ]
        )
        defer { try? FileManager.default.removeItem(at: infScaleDir) }
        XCTAssertThrowsError(try LoRAAdapterValidator.validateDirectory(at: infScaleDir)) { error in
            if case LoRAAdapterRegistryError.invalidConfiguration = error {
                return
            }
            if case DecodingError.dataCorrupted = error {
                return
            }
            XCTFail("Expected invalidConfiguration or DecodingError.dataCorrupted, got \(error)")
        }

        // 2. num_layers <= 0
        let zeroLayersDir = try writeSyntheticAdapterDir(
            configJSON: [
                "fine_tune_type": "lora",
                "num_layers": 0,
                "lora_parameters": ["rank": 2, "scale": 1.0],
            ],
            tensors: [
                "layers.0.proj_a.lora_a": ("F32", [4, 2]),
                "layers.0.proj_a.lora_b": ("F32", [2, 4]),
            ]
        )
        defer { try? FileManager.default.removeItem(at: zeroLayersDir) }
        XCTAssertThrowsError(try LoRAAdapterValidator.validateDirectory(at: zeroLayersDir)) { error in
            guard case LoRAAdapterRegistryError.invalidConfiguration = error else {
                return XCTFail("Expected invalidConfiguration, got \(error)")
            }
        }

        // 3. Unsupported non-float safetensors dtype ("I32")
        let badDTypeDir = try writeSyntheticAdapterDir(
            configJSON: [
                "fine_tune_type": "lora",
                "num_layers": 1,
                "lora_parameters": ["rank": 2, "scale": 1.0],
            ],
            tensors: [
                "layers.0.proj_a.lora_a": ("I32", [4, 2]),
                "layers.0.proj_a.lora_b": ("I32", [2, 4]),
            ]
        )
        defer { try? FileManager.default.removeItem(at: badDTypeDir) }
        XCTAssertThrowsError(try LoRAAdapterValidator.validateDirectory(at: badDTypeDir)) { error in
            guard case LoRAAdapterRegistryError.invalidConfiguration = error else {
                return XCTFail("Expected invalidConfiguration, got \(error)")
            }
        }

        // 4. Overflowing / truncated safetensors headers (UInt64.max, Int.max - 2, 0, < 8 bytes)
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("safetensors-edge-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        for (name, headerLen): (String, UInt64?) in [
            ("u64max.safetensors", UInt64.max),
            ("intmax_minus_2.safetensors", UInt64(Int.max) - 2),
            ("zero.safetensors", 0),
            ("short.safetensors", nil),
        ] {
            let fileURL = tempDir.appendingPathComponent(name)
            var bytes = Data()
            if let headerLen {
                var le = headerLen.littleEndian
                withUnsafeBytes(of: &le) { bytes.append(contentsOf: $0) }
                bytes.append(Data(repeating: 0x20, count: 16))
            } else {
                bytes.append(Data([1, 2, 3, 4]))
            }
            try bytes.write(to: fileURL)
            XCTAssertThrowsError(
                try LoRAAdapterValidator.inspectSafetensorsHeader(at: fileURL),
                "Expected error for \(name)"
            ) { error in
                guard case LoRAAdapterRegistryError.invalidConfiguration = error else {
                    return XCTFail("Expected invalidConfiguration for \(name), got \(error)")
                }
            }
        }
    }

    // MARK: - CPU LoRAModel Tests (Wider->Narrower, Vanilla, Rollback, Active Re-Registration)

    private final class TinyBlock: Module {
        @ModuleInfo(key: "proj_a") var projA: Linear
        @ModuleInfo(key: "proj_b") var projB: Linear

        override init() {
            self._projA.wrappedValue = Linear(
                weight: MLXArray.eye(4, dtype: .float32),
                bias: nil
            )
            self._projB.wrappedValue = Linear(
                weight: MLXArray.eye(4, dtype: .float32),
                bias: nil
            )
        }
    }

    private final class TinyLoRAModel: Module, LanguageModel, LoRAModel {
        @ModuleInfo(key: "layers") var layers: [TinyBlock]

        override init() {
            self._layers.wrappedValue = [TinyBlock(), TinyBlock()]
        }

        var loraLayers: [Module] { layers }
        var loraDefaultKeys: [String] { ["proj_a", "proj_b"] }

        func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
            .tokens(input.text)
        }

        func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
            inputs
        }

        func newCache(parameters: GenerateParameters?) -> [KVCache] { [] }
    }

    private func writeRealCPUSafetensorsAdapterDir(
        numLayers: Int = 2,
        rank: Int = 2,
        scale: Float = 1.0,
        weights: [String: (a: MLXArray, b: MLXArray)]
    ) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("lora-cpu-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let configJSON: [String: Any] = [
            "fine_tune_type": "lora",
            "num_layers": numLayers,
            "lora_parameters": ["rank": rank, "scale": scale],
        ]
        let configData = try JSONSerialization.data(withJSONObject: configJSON, options: [.prettyPrinted])
        try configData.write(to: dir.appendingPathComponent("adapter_config.json"))

        var flat: [String: MLXArray] = [:]
        for (path, pair) in weights {
            flat["\(path).lora_a"] = pair.a
            flat["\(path).lora_b"] = pair.b
        }
        try MLX.save(arrays: flat, url: dir.appendingPathComponent("adapters.safetensors"))
        return dir
    }

    func testWiderToNarrowerAndVanillaDeactivateUntouchedHandlesOnCPU() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = TinyLoRAModel()
            let registry = LoRAAdapterRegistry()

            let onesA = MLXArray.ones([4, 2], dtype: .bfloat16)
            let onesB = MLXArray.ones([2, 4], dtype: .bfloat16)
            let twosB = MLXArray.ones([2, 4], dtype: .bfloat16) * 2.0

            let widerDir = try writeRealCPUSafetensorsAdapterDir(weights: [
                "layers.0.proj_a": (onesA, onesB),
                "layers.0.proj_b": (onesA, onesB),
                "layers.1.proj_a": (onesA, onesB),
                "layers.1.proj_b": (onesA, onesB),
            ])
            defer { try? FileManager.default.removeItem(at: widerDir) }

            let narrowerDir = try writeRealCPUSafetensorsAdapterDir(weights: [
                "layers.1.proj_b": (onesA, twosB),
            ])
            defer { try? FileManager.default.removeItem(at: narrowerDir) }

            try registry.registerAdapter(id: "wider", directory: widerDir)
            try registry.registerAdapter(id: "narrower", directory: narrowerDir)
            try registry.bindAll(to: model)
            XCTAssertEqual(registry.cachedLoRALayerCount, 4)

            let handlesByPath = Dictionary(uniqueKeysWithValues: model.loraLayerHandles())
            let x = MLXArray.ones([1, 4], dtype: .float32)

            // 1. Activate wider: all 4 handles enabled and produce base + LoRA output.
            try registry.activate(adapterId: "wider", on: model)
            XCTAssertEqual(registry.currentActiveAdapterID, "wider")
            XCTAssertTrue(handlesByPath.values.allSatisfy(\.loraEnabled))
            let widerProjAOut = model.layers[0].projA(x)
            eval(widerProjAOut)
            XCTAssertGreaterThan(widerProjAOut[0, 0].item(Float.self), 1.5)

            // 2. Switch wider -> narrower: untouched handles MUST be disabled (`loraEnabled == false`).
            try registry.activate(adapterId: "narrower", on: model)
            XCTAssertEqual(registry.currentActiveAdapterID, "narrower")
            XCTAssertFalse(handlesByPath["layers.0.proj_a"]!.loraEnabled)
            XCTAssertFalse(handlesByPath["layers.0.proj_b"]!.loraEnabled)
            XCTAssertFalse(handlesByPath["layers.1.proj_a"]!.loraEnabled)
            XCTAssertTrue(handlesByPath["layers.1.proj_b"]!.loraEnabled)

            let disabledProjAOut = model.layers[0].projA(x)
            let enabledProjBOut = model.layers[1].projB(x)
            eval(disabledProjAOut, enabledProjBOut)
            XCTAssertEqual(disabledProjAOut[0, 0].item(Float.self), 1.0, accuracy: 1e-5)
            XCTAssertGreaterThan(enabledProjBOut[0, 0].item(Float.self), 10.0)

            // 3. Switch to vanilla: ALL handles disabled.
            try registry.activate(adapterId: "vanilla", on: model)
            XCTAssertEqual(registry.currentActiveAdapterID, "vanilla")
            XCTAssertTrue(handlesByPath.values.allSatisfy { !$0.loraEnabled })
            let vanillaProjBOut = model.layers[1].projB(x)
            eval(vanillaProjBOut)
            XCTAssertEqual(vanillaProjBOut[0, 0].item(Float.self), 1.0, accuracy: 1e-5)
        }
    }

    func testTransactionalBindRollbackActiveReregistrationAndUnregisterOnCPU() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = TinyLoRAModel()
            let registry = LoRAAdapterRegistry()

            let onesA = MLXArray.ones([4, 2], dtype: .bfloat16)
            let onesB = MLXArray.ones([2, 4], dtype: .bfloat16)
            let threesB = MLXArray.ones([2, 4], dtype: .bfloat16) * 3.0

            let goodV1Dir = try writeRealCPUSafetensorsAdapterDir(weights: [
                "layers.0.proj_a": (onesA, onesB),
                "layers.1.proj_b": (onesA, onesB),
            ])
            defer { try? FileManager.default.removeItem(at: goodV1Dir) }

            let goodV2NarrowerDir = try writeRealCPUSafetensorsAdapterDir(weights: [
                "layers.1.proj_b": (onesA, threesB),
            ])
            defer { try? FileManager.default.removeItem(at: goodV2NarrowerDir) }

            let badShapeDir = try writeRealCPUSafetensorsAdapterDir(weights: [
                "layers.1.proj_b": (MLXArray.ones([9, 2], dtype: .bfloat16), onesB),
            ])
            defer { try? FileManager.default.removeItem(at: badShapeDir) }

            try registry.registerAdapter(id: "good", directory: goodV1Dir)
            try registry.bindAll(to: model)
            try registry.activate(adapterId: "good", on: model)
            XCTAssertEqual(registry.currentActiveAdapterID, "good")

            // 1. Registering a bad adapter and failing bindAll rolls back `"bad"` cleanly without wedging `"good"` or `"vanilla"`.
            try registry.registerAdapter(id: "bad", directory: badShapeDir)
            XCTAssertThrowsError(try registry.bindAll(to: model))
            XCTAssertEqual(registry.registeredAdapterIDs, ["good"])
            XCTAssertEqual(registry.currentActiveAdapterID, "good")
            XCTAssertNoThrow(try registry.activate(adapterId: "vanilla", on: model))
            XCTAssertNoThrow(try registry.activate(adapterId: "good", on: model))

            // 2. Re-registering active `"good"` with a broken adapter rolls back to `"good"` v1 and keeps `"good"` active.
            try registry.registerAdapter(id: "good", directory: badShapeDir)
            XCTAssertThrowsError(try registry.bindAll(to: model))
            XCTAssertEqual(registry.registeredAdapterIDs, ["good"])
            XCTAssertEqual(registry.currentActiveAdapterID, "good")

            // 3. Re-registering active `"good"` with valid narrower v2 invalidates active state, disables stale handles,
            //    and applies v2 on next activate(force: false).
            try registry.registerAdapter(id: "good", directory: goodV2NarrowerDir)
            XCTAssertEqual(registry.currentActiveAdapterID, "vanilla")
            try registry.bindAll(to: model)

            let handlesByPath = Dictionary(uniqueKeysWithValues: model.loraLayerHandles())
            XCTAssertTrue(handlesByPath.values.allSatisfy { !$0.loraEnabled })

            try registry.activate(adapterId: "good", on: model, force: false)
            XCTAssertEqual(registry.currentActiveAdapterID, "good")
            XCTAssertFalse(handlesByPath["layers.0.proj_a"]!.loraEnabled)
            XCTAssertTrue(handlesByPath["layers.1.proj_b"]!.loraEnabled)

            // 4. Unregistering active `"good"` disables layer handles and resets activeAdapterID to `"vanilla"`.
            let removed = try registry.unregisterAdapter(id: "good")
            XCTAssertTrue(removed)
            XCTAssertEqual(registry.registeredAdapterIDs, [])
            XCTAssertEqual(registry.currentActiveAdapterID, "vanilla")
            XCTAssertTrue(handlesByPath.values.allSatisfy { !$0.loraEnabled })
            XCTAssertFalse(try registry.unregisterAdapter(id: "good"))

            // 5. resetModelBinding() clears pendingRollback so a failed bindAll on a new model
            //    cannot restore stale layer handles or activeAdapterId from a previously unloaded model.
            let model1 = TinyLoRAModel()
            try registry.registerAdapter(id: "good", directory: goodV1Dir)
            try registry.bindAll(to: model1)
            try registry.activate(adapterId: "good", on: model1)
            try registry.registerAdapter(id: "good", directory: badShapeDir)
            registry.resetModelBinding()

            let model2 = TinyLoRAModel()
            XCTAssertThrowsError(try registry.bindAll(to: model2))
            XCTAssertEqual(registry.currentActiveAdapterID, "vanilla")
            XCTAssertEqual(registry.cachedLoRALayerCount, 0)
        }
    }

    func testBindSharedQualityAdaptersRollsBackBadOptionalStructureAndPreservesTouchUp() throws {
        try Device.withDefaultDevice(.cpu) {
            let onesA = MLXArray.ones([4, 2], dtype: .bfloat16)
            let onesB = MLXArray.ones([2, 4], dtype: .bfloat16)
            let twosB = MLXArray.full([2, 4], values: MLXArray(Float(2.0)).asType(.bfloat16))

            let validTouchUpDir = try writeRealCPUSafetensorsAdapterDir(weights: [
                "layers.0.proj_a": (onesA, onesB),
                "layers.1.proj_b": (onesA, onesB),
            ])
            defer { try? FileManager.default.removeItem(at: validTouchUpDir) }

            let validStructureDir = try writeRealCPUSafetensorsAdapterDir(weights: [
                "layers.1.proj_b": (onesA, twosB),
            ])
            defer { try? FileManager.default.removeItem(at: validStructureDir) }

            let badShapeStructureDir = try writeRealCPUSafetensorsAdapterDir(weights: [
                "layers.1.proj_b": (MLXArray.ones([9, 2], dtype: .bfloat16), onesB),
            ])
            defer { try? FileManager.default.removeItem(at: badShapeStructureDir) }

            // 1. Optional nava-structure fails bindAll -> bindAll's pendingRollback wipes both
            //    pending adapters; fallback re-registers nava-touchup and activates it cleanly.
            let fallbackModel = TinyLoRAModel()
            let fallbackRegistry = LoRAAdapterRegistry()
            try MLXLLMBackend.bindSharedQualityAdapters(
                registry: fallbackRegistry,
                to: fallbackModel,
                touchUpDir: validTouchUpDir,
                structureDir: badShapeStructureDir
            )
            XCTAssertEqual(fallbackRegistry.registeredAdapterIDs, ["nava-touchup"])
            XCTAssertEqual(fallbackRegistry.currentActiveAdapterID, "nava-touchup")

            // 2. Both valid -> single bindAll binds both and activates nava-touchup.
            let happyModel = TinyLoRAModel()
            let happyRegistry = LoRAAdapterRegistry()
            try MLXLLMBackend.bindSharedQualityAdapters(
                registry: happyRegistry,
                to: happyModel,
                touchUpDir: validTouchUpDir,
                structureDir: validStructureDir
            )
            XCTAssertEqual(
                Set(happyRegistry.registeredAdapterIDs),
                Set(["nava-touchup", "nava-structure"])
            )
            XCTAssertEqual(happyRegistry.currentActiveAdapterID, "nava-touchup")
        }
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
