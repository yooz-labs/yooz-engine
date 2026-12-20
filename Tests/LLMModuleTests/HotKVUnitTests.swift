// HotKVUnitTests.swift
// LLMModuleTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import MLXLMCommon
import XCTest
@testable import LLMModule

/// Pure unit tests for ENG-602 (`KVCacheSimple`-only offset verification,
/// prompt SHA-256 parity between `prewarmPrefix` and `process`, and the
/// 16 GB Air vs 64 GB Residency Governor) — runs under `swift test` with zero
/// Metal / model weights required.
final class HotKVUnitTests: XCTestCase {
    private let gib: UInt64 = 1024 * 1024 * 1024
    private let mib: Int = 1024 * 1024

    // MARK: - Test-only Stub LLMBackend

    private actor StubLLMBackend: LLMBackend {
        let identifier: String
        let modelType: LLMModelType
        private var loadedState: Bool
        private(set) var downloadProgress: Double = 0
        var isModelCached: Bool

        private(set) var loadCount = 0
        private(set) var unloadCount = 0
        private(set) var clearSessionCount = 0
        private(set) var resetSessionCount = 0
        private(set) var prewarmPrompts: [String] = []
        private(set) var generateCalls: [(prompt: String, systemPrompt: String)] = []
        private var cachedPromptHash: String?

        var loadDelayNanoseconds: UInt64 = 0
        var fixedTokenCount: Int = 128

        private var pauseNextIsLoaded = false
        private var isLoadedPausedContinuation: CheckedContinuation<Void, Never>?
        private var isLoadedEnteredContinuation: CheckedContinuation<Void, Never>?

        private var pauseGenerate = false
        private var generatePausedContinuation: CheckedContinuation<Void, Never>?
        private var generateEnteredContinuation: CheckedContinuation<Void, Never>?

        var isLoaded: Bool {
            get async {
                if pauseNextIsLoaded {
                    pauseNextIsLoaded = false
                    isLoadedEnteredContinuation?.resume()
                    isLoadedEnteredContinuation = nil
                    await withCheckedContinuation { cont in
                        isLoadedPausedContinuation = cont
                    }
                }
                return loadedState
            }
        }

        init(
            modelType: LLMModelType,
            isLoaded: Bool = false,
            isModelCached: Bool = true
        ) {
            self.identifier = modelType.rawValue
            self.modelType = modelType
            self.loadedState = isLoaded
            self.isModelCached = isModelCached
        }

        func setLoadDelay(nanoseconds: UInt64) {
            loadDelayNanoseconds = nanoseconds
        }

        func armNextIsLoadedPause() {
            pauseNextIsLoaded = true
        }

        func waitUntilIsLoadedPaused() async {
            if isLoadedPausedContinuation != nil { return }
            await withCheckedContinuation { cont in
                isLoadedEnteredContinuation = cont
            }
        }

        func resumePausedIsLoaded() {
            isLoadedPausedContinuation?.resume()
            isLoadedPausedContinuation = nil
        }

        func armGeneratePause() {
            pauseGenerate = true
        }

        func waitUntilGeneratePaused() async {
            if generatePausedContinuation != nil { return }
            await withCheckedContinuation { cont in
                generateEnteredContinuation = cont
            }
        }

        func resumePausedGenerate() {
            pauseGenerate = false
            generatePausedContinuation?.resume()
            generatePausedContinuation = nil
        }

        func setModelCached(_ cached: Bool) {
            isModelCached = cached
        }

        func load() async throws {
            loadCount += 1
            if loadDelayNanoseconds > 0 {
                try await Task.sleep(nanoseconds: loadDelayNanoseconds)
            }
            loadedState = true
            downloadProgress = 1.0
        }

        func unload() {
            unloadCount += 1
            loadedState = false
            downloadProgress = 0
            cachedPromptHash = nil
        }

        func clearSession() {
            clearSessionCount += 1
            cachedPromptHash = nil
        }

        @discardableResult
        func clearSessionIfLoaded() -> Bool {
            guard loadedState else { return false }
            clearSession()
            return true
        }

        func resetForNewSession() async {
            resetSessionCount += 1
            if !EngineConfig.isTouchUpPrewarmEnabled() || EngineConfig.shouldClearPrefixOnSessionReset() {
                clearSession()
            }
        }

        func prewarm(
            systemPrompt: String,
            workloadClass: MLXWorkloadClass
        ) async throws -> MLXPrewarmOutcome {
            guard loadedState else { throw LLMError.notLoaded }
            prewarmPrompts.append(systemPrompt)
            let hash = EngineConfig.sha256Hex(systemPrompt)
            let wasHit = (cachedPromptHash == hash)
            cachedPromptHash = hash
            return MLXPrewarmOutcome(
                wasHit: wasHit,
                tokenCount: fixedTokenCount,
                promptSHA256: hash,
                elapsedMs: wasHit ? 0.05 : 12.0
            )
        }

        func generate(
            prompt: String,
            systemPrompt: String,
            workloadClass: MLXWorkloadClass,
            postProcess: Bool
        ) async throws -> String {
            guard loadedState else { throw LLMError.notLoaded }
            if pauseGenerate {
                generateEnteredContinuation?.resume()
                generateEnteredContinuation = nil
                await withCheckedContinuation { cont in
                    generatePausedContinuation = cont
                }
            }
            generateCalls.append((prompt: prompt, systemPrompt: systemPrompt))
            return #"{"result": "\#(prompt)"}"#
        }
    }

    private final class ClockBox: @unchecked Sendable {
        private let lock = NSLock()
        private var current: Date

        init(_ initial: Date = Date(timeIntervalSince1970: 1_700_000_000)) {
            self.current = initial
        }

        func now() -> Date {
            lock.lock()
            defer { lock.unlock() }
            return current
        }

        func advance(seconds: TimeInterval) {
            lock.lock()
            defer { lock.unlock() }
            current = current.addingTimeInterval(seconds)
        }
    }

    // MARK: - KVCacheSimple-only offset verification

    func testHybridCacheVerificationIgnoresMambaCacheZeroOffset() {
        // Mimic Qwen3.5 hybrid pattern: 3 MambaCache + 1 KVCacheSimple per 4 layers.
        let m0 = MambaCache()
        let m1 = MambaCache()
        let m2 = MambaCache()
        let attn3 = KVCacheSimple()
        let m4 = MambaCache()
        let m5 = MambaCache()
        let m6 = MambaCache()
        let attn7 = KVCacheSimple()

        XCTAssertFalse(m0.isTrimmable)
        XCTAssertEqual(m0.trim(1), 0)
        XCTAssertEqual(m0.offset, 0)
        XCTAssertTrue(attn3.isTrimmable)

        let sysCount = 214
        attn3.offset = sysCount
        attn7.offset = sysCount

        let hybridCache: [KVCache] = [m0, m1, m2, attn3, m4, m5, m6, attn7]

        // Old bug condition: layer 0 is MambaCache with offset 0 -> would drop cache!
        XCTAssertEqual(hybridCache.first?.offset, 0)
        XCTAssertLessThan((hybridCache.first?.offset ?? 0) - sysCount, 0)

        // New KVCacheSimple-only verification succeeds.
        XCTAssertTrue(MLXLLMBackend.verifyAttentionOffsets(hybridCache, expectedTokenCount: sysCount))

        // Drifted attention layer fails verification.
        attn7.offset = sysCount - 1
        XCTAssertFalse(MLXLLMBackend.verifyAttentionOffsets(hybridCache, expectedTokenCount: sysCount))

        // All-Mamba cache with zero attention layers fails verification.
        XCTAssertFalse(MLXLLMBackend.verifyAttentionOffsets([m0, m1, m2], expectedTokenCount: sysCount))
    }

    func testRestoreVerificationFailureFallsBackToFullPromptAndInvalidatesSnapshot() async {
        let systemPrompt = "Proofread this dictation."
        let promptHash = EngineConfig.sha256Hex(systemPrompt)
        let sysCount = 42
        let snapshot = CachedPromptKVSnapshot(
            modelId: LLMModelType.yoozQuality.rawValue,
            systemPromptSHA256: promptHash,
            systemPrompt: systemPrompt,
            tokenCount: sysCount,
            prefixTokenIDs: Array(0..<sysCount),
            layerStates: [],
            isVerifiedPreUser: true
        )

        let backend = MLXLLMBackend.create(for: .yoozQuality)
        await backend.seedSnapshotForTesting(snapshot)
        let seededBefore = await backend.hasVerifiedPrefixSnapshot(for: systemPrompt)
        XCTAssertTrue(seededBefore)

        // When matchedSnapshot is present (`coldPrefix == nil`) and restored attention offsets
        // stay at 0 (e.g. RotatingKVCache whose `state` setter does not restore `offset`),
        // resolution must discard the snapshot, force full-prompt prefill on a fresh cache,
        // and request actor snapshot invalidation.
        let resolution = MLXLLMBackend.resolvePrefixCacheForGeneration(
            PrefixRestoreInput(
                matchedSnapshot: snapshot,
                coldPrefix: nil,
                sysCount: sysCount
            ),
            makeFreshCache: { [MambaCache(), KVCacheSimple()] },
            prefillColdPrefix: { _ in
                XCTFail("Unexpected cold prefill when coldPrefix is nil")
                return ([], nil)
            },
            evalRestored: { _ in }
        )

        XCTAssertNil(resolution.capturedSnapshot)
        XCTAssertFalse(resolution.usedCached)
        XCTAssertTrue(resolution.usesFullPrompt, "Verification failure must fall back to full [system, user] prompt")
        XCTAssertTrue(resolution.shouldInvalidateSnapshot, "Verification failure must invalidate cached snapshot")
        XCTAssertEqual(resolution.cache.filter(\.isTrimmable).map(\.offset), [0])

        await backend.applySnapshotOutcome(
            snapshot: resolution.capturedSnapshot,
            shouldInvalidate: resolution.shouldInvalidateSnapshot
        )
        let seededAfter = await backend.hasVerifiedPrefixSnapshot(for: systemPrompt)
        XCTAssertFalse(seededAfter)

        // Verify the contrasting success path when evalRestored brings attention offsets to sysCount.
        let successResolution = MLXLLMBackend.resolvePrefixCacheForGeneration(
            PrefixRestoreInput(
                matchedSnapshot: snapshot,
                coldPrefix: nil,
                sysCount: sysCount
            ),
            makeFreshCache: { [MambaCache(), KVCacheSimple()] },
            prefillColdPrefix: { _ in ([], nil) },
            evalRestored: { cache in
                for case let attn as KVCacheSimple in cache {
                    attn.offset = sysCount
                }
            }
        )
        XCTAssertNotNil(successResolution.capturedSnapshot)
        XCTAssertTrue(successResolution.usedCached)
        XCTAssertFalse(successResolution.usesFullPrompt)
        XCTAssertFalse(successResolution.shouldInvalidateSnapshot)
    }

    // MARK: - Prompt SHA-256 parity between prewarmPrefix and process

    func testPrewarmAndProcessPromptSHA256ParityAcrossModesAndModels() async throws {
        let lightStub = StubLLMBackend(modelType: .yoozLight, isLoaded: true, isModelCached: true)
        let qualityStub = StubLLMBackend(modelType: .yoozQuality, isLoaded: true, isModelCached: true)

        let engine = TouchUpEngine(
            residencyPolicy: TouchUpResidencyPolicy(physicalMemoryBytes: 64 * gib, environment: [:]),
            backendFactory: { type, _ in
                type == .yoozQuality ? qualityStub : lightStub
            }
        )

        let vocab = ["  Kubernetes ", "AWS S3", "kubernetes", "PostgreSQL"]
        let appName = "Slack\nDesktop"

        // 1. Light active, .standard mode
        _ = try await engine.setActiveModel(.yoozLight, preload: true)
        let lightPrewarm = await engine.prewarmPrefix(
            mode: .standard,
            contextVocabulary: vocab,
            contextAppName: appName,
            contextScenario: "chat"
        )
        XCTAssertEqual(lightPrewarm.status, .warmed)
        XCTAssertEqual(lightPrewarm.tokenCount, 128)

        let lightHit = await engine.prewarmPrefix(
            mode: .standard,
            contextVocabulary: vocab,
            contextAppName: appName,
            contextScenario: "chat"
        )
        XCTAssertEqual(lightHit.status, .hit)
        XCTAssertEqual(lightHit.promptSHA256, lightPrewarm.promptSHA256)

        _ = await engine.processWithActiveModel(
            text: "deploy kubernetes to aws s3",
            mode: .standard,
            contextVocabulary: vocab,
            contextAppName: appName,
            contextScenario: "chat"
        )
        let lightGeneratePrompt = await lightStub.generateCalls.last?.systemPrompt
        XCTAssertNotNil(lightGeneratePrompt)
        XCTAssertEqual(EngineConfig.sha256Hex(lightGeneratePrompt!), lightPrewarm.promptSHA256)

        // 2. Quality active, .full mode
        _ = try await engine.setActiveModel(.yoozQuality, preload: true)
        let qualityPrewarm = await engine.prewarmPrefix(
            mode: .full,
            contextVocabulary: vocab,
            contextAppName: appName,
            contextScenario: "prose"
        )
        XCTAssertEqual(qualityPrewarm.status, .warmed)

        _ = await engine.processWithActiveModel(
            text: "check postgres replication",
            mode: .full,
            contextVocabulary: vocab,
            contextAppName: appName,
            contextScenario: "prose"
        )
        let qualityGeneratePrompt = await qualityStub.generateCalls.last?.systemPrompt
        XCTAssertNotNil(qualityGeneratePrompt)
        XCTAssertEqual(EngineConfig.sha256Hex(qualityGeneratePrompt!), qualityPrewarm.promptSHA256)
    }

    func testPrewarmDoesNotDownloadUncachedWeights() async throws {
        let lightStub = StubLLMBackend(modelType: .yoozLight, isLoaded: false, isModelCached: false)
        let qualityStub = StubLLMBackend(modelType: .yoozQuality, isLoaded: false, isModelCached: false)
        let engine = TouchUpEngine(
            residencyPolicy: TouchUpResidencyPolicy(physicalMemoryBytes: 64 * gib, environment: [:]),
            backendFactory: { type, _ in
                type == .yoozQuality ? qualityStub : lightStub
            }
        )

        let lightResponse = await engine.prewarmPrefix(mode: .standard)
        XCTAssertEqual(lightResponse.status, .notLoaded)
        let lightLoads = await lightStub.loadCount
        XCTAssertEqual(lightLoads, 0, "prewarm must never trigger an HF download for uncached light weights")

        _ = try await engine.setActiveModel(.yoozQuality, preload: false)
        let qualityResponse = await engine.prewarmPrefix(mode: .standard)
        XCTAssertEqual(qualityResponse.status, .notLoaded)
        let qualityLoads = await qualityStub.loadCount
        XCTAssertEqual(qualityLoads, 0, "prewarm must never trigger an HF download for uncached quality weights")
    }

    func testPrewarmPreloadsCachedUnloadedLightAndQualityOnHighRAMMac() async throws {
        let lightStub = StubLLMBackend(modelType: .yoozLight, isLoaded: false, isModelCached: true)
        let qualityStub = StubLLMBackend(modelType: .yoozQuality, isLoaded: false, isModelCached: true)
        let engine = TouchUpEngine(
            residencyPolicy: TouchUpResidencyPolicy(physicalMemoryBytes: 64 * gib, environment: [:]),
            backendFactory: { type, _ in
                type == .yoozQuality ? qualityStub : lightStub
            }
        )

        // 1. Fresh launch with `.yoozLight` cached on disk but not yet loaded -> returns `.reloading`
        //    and loads + prewarms in the background.
        _ = try await engine.setActiveModel(.yoozLight, preload: false)
        let lightPrewarm = await engine.prewarmPrefix(
            mode: .standard,
            contextVocabulary: ["YoozEngine"],
            contextAppName: "Notes"
        )
        XCTAssertEqual(lightPrewarm.status, .reloading)

        let lightDeadline = ContinuousClock.now + .seconds(5)
        while ContinuousClock.now < lightDeadline {
            if await engine.isLightModelLoaded,
               !(await lightStub.prewarmPrompts.isEmpty) {
                break
            }
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        let lightLoaded = await engine.isLightModelLoaded
        let lightPrewarmCount = await lightStub.prewarmPrompts.count
        XCTAssertTrue(lightLoaded, "prewarm must background-load cached-but-unloaded yoozLight")
        XCTAssertEqual(lightPrewarmCount, 1, "prewarm must warm Hot-KV prefix after background load")

        let lightHit = await engine.prewarmPrefix(
            mode: .standard,
            contextVocabulary: ["YoozEngine"],
            contextAppName: "Notes"
        )
        XCTAssertEqual(lightHit.status, .hit)

        // 2. Switch to `.yoozQuality` (preload: false) on 64 GB Mac where it is cached on disk
        //    but not yet loaded -> returns `.reloading` and loads + prewarms in the background.
        _ = try await engine.setActiveModel(.yoozQuality, preload: false)
        let qualityPrewarm = await engine.prewarmPrefix(
            mode: .standard,
            contextVocabulary: ["YoozEngine"],
            contextAppName: "Notes"
        )
        XCTAssertEqual(qualityPrewarm.status, .reloading)

        let qualityDeadline = ContinuousClock.now + .seconds(5)
        while ContinuousClock.now < qualityDeadline {
            if await engine.isQualityModelLoaded,
               !(await qualityStub.prewarmPrompts.isEmpty) {
                break
            }
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        let qualityLoaded = await engine.isQualityModelLoaded
        let qualityPrewarmCount = await qualityStub.prewarmPrompts.count
        XCTAssertTrue(qualityLoaded, "prewarm must background-load cached-but-unloaded yoozQuality on 24 GB+ Macs")
        XCTAssertEqual(qualityPrewarmCount, 1, "prewarm must warm Hot-KV prefix after quality background load")

        let qualityHit = await engine.prewarmPrefix(
            mode: .standard,
            contextVocabulary: ["YoozEngine"],
            contextAppName: "Notes"
        )
        XCTAssertEqual(qualityHit.status, .hit)
    }

    func testPrewarmAndConcurrentProcessCoalesceLightLoadWithoutDoubleLoad() async throws {
        let lightStub = StubLLMBackend(modelType: .yoozLight, isLoaded: false, isModelCached: true)
        await lightStub.setLoadDelay(nanoseconds: 200_000_000)

        let engine = TouchUpEngine(
            residencyPolicy: TouchUpResidencyPolicy(physicalMemoryBytes: 64 * gib, environment: [:]),
            backendFactory: { _, _ in lightStub }
        )

        _ = try await engine.setActiveModel(.yoozLight, preload: false)
        let prewarm = await engine.prewarmPrefix(mode: .standard, contextAppName: "Notes")
        XCTAssertEqual(prewarm.status, .reloading)

        // First dictation arrives while prewarm's background load is still in flight:
        // must coalesce onto `enqueueLoad(.yoozLight)` instead of invoking a second `load()`.
        let result = await engine.processWithActiveModel(
            text: "hello world",
            mode: .standard,
            contextAppName: "Notes"
        )
        XCTAssertEqual(result.modelUsed, .light)

        // Let the background preload task settle.
        try await Task.sleep(nanoseconds: 50_000_000)
        let loads = await lightStub.loadCount
        XCTAssertEqual(loads, 1, "Concurrent prewarm + process must coalesce into a single backend.load() call")
    }

    func testSupersededBackgroundReloadDropsStalePendingPrewarm() async throws {
        let lightStub = StubLLMBackend(modelType: .yoozLight, isLoaded: false, isModelCached: true)
        let qualityStub = StubLLMBackend(modelType: .yoozQuality, isLoaded: false, isModelCached: true)
        await lightStub.setLoadDelay(nanoseconds: 200_000_000)

        let engine = TouchUpEngine(
            residencyPolicy: TouchUpResidencyPolicy(physicalMemoryBytes: 64 * gib, environment: [:]),
            backendFactory: { type, _ in
                type == .yoozQuality ? qualityStub : lightStub
            }
        )

        _ = try await engine.setActiveModel(.yoozLight, preload: false)
        let prewarm = await engine.prewarmPrefix(
            mode: .standard,
            contextVocabulary: ["StaleCanary"],
            contextAppName: "Notes"
        )
        XCTAssertEqual(prewarm.status, .reloading)

        // Switch away to Quality while Light's background reload is in flight.
        _ = try await engine.setActiveModel(.yoozQuality, preload: false)

        // Wait for Light's superseded background task to finish and clear stale pendingPrewarm.
        try await Task.sleep(nanoseconds: 300_000_000)
        let lightPrewarmsAfterSupersede = await lightStub.prewarmPrompts.count
        XCTAssertEqual(lightPrewarmsAfterSupersede, 0, "Superseded reload must not prewarm an inactive model")

        // Switch back to Light with preload — stale prompt must NOT replay.
        _ = try await engine.setActiveModelAsync(.yoozLight, preload: true)
        let deadline = ContinuousClock.now + .seconds(5)
        while ContinuousClock.now < deadline {
            if await engine.isLightModelLoaded { break }
            try await Task.sleep(nanoseconds: 25_000_000)
        }
        try await Task.sleep(nanoseconds: 50_000_000)
        let lightPrewarmsAfterSwitchBack = await lightStub.prewarmPrompts.count
        XCTAssertEqual(lightPrewarmsAfterSwitchBack, 0, "Stale pendingPrewarm from superseded reload must not replay")
    }

    // MARK: - 16 GB Air Residency Governor

    func test16GBAirGovernorKeepsLightHotCaps4BIdleUnloadsAndFallsBackWithoutStall() async throws {
        let clock = ClockBox()
        let residency = MLXResidency()
        // Simulate STT already resident to verify combined cap math.
        _ = residency.register(.stt)

        let lightStub = StubLLMBackend(modelType: .yoozLight, isLoaded: false, isModelCached: true)
        let qualityStub = StubLLMBackend(modelType: .yoozQuality, isLoaded: false, isModelCached: true)

        let engine = TouchUpEngine(
            residencyPolicy: TouchUpResidencyPolicy(
                physicalMemoryBytes: 16 * gib,
                environment: [:]
            ),
            residency: residency,
            now: { clock.now() },
            backendFactory: { type, _ in
                type == .yoozQuality ? qualityStub : lightStub
            }
        )

        // Load Light, then switch to Quality.
        _ = try await engine.setActiveModel(.yoozLight, preload: true)
        let lightLoadedInitial = await engine.isLightModelLoaded
        XCTAssertTrue(lightLoadedInitial)
        _ = residency.register(.touchUp) // Simulate MLXLLMBackend.load() residency registration

        _ = try await engine.setActiveModel(.yoozQuality, preload: true)
        _ = residency.register(.touchUp)

        // On 16 GB Air, Light stays hot when Quality becomes active and .touchUp cap is 384 MB.
        let lightLoadedAfterSwitch = await engine.isLightModelLoaded
        let qualityLoadedAfterSwitch = await engine.isQualityModelLoaded
        XCTAssertTrue(lightLoadedAfterSwitch, "yooz-light-v3 must stay hot on 16 GB Air")
        XCTAssertTrue(qualityLoadedAfterSwitch)
        let lightUnloadsAfterSwitch = await lightStub.unloadCount
        XCTAssertEqual(lightUnloadsAfterSwitch, 0)
        XCTAssertEqual(residency.currentCacheLimitBytes(), (512 + 384) * mib)

        // Before 180s idle TTL: Quality remains loaded.
        clock.advance(seconds: 179)
        let unloadedEarly = await engine.evaluateQualityIdleUnloadIfNeeded()
        XCTAssertFalse(unloadedEarly)
        let qualityLoadedBeforeTTL = await engine.isQualityModelLoaded
        XCTAssertTrue(qualityLoadedBeforeTTL)

        // At 180s idle TTL: Quality unloads, activeModel STAYS .yoozQuality, Light stays hot, cap restores to 512 MB.
        clock.advance(seconds: 1)
        let unloadedAtTTL = await engine.evaluateQualityIdleUnloadIfNeeded()
        XCTAssertTrue(unloadedAtTTL)
        let qualityLoadedAtTTL = await engine.isQualityModelLoaded
        let lightLoadedAtTTL = await engine.isLightModelLoaded
        XCTAssertFalse(qualityLoadedAtTTL)
        XCTAssertTrue(lightLoadedAtTTL)
        let activeAfterUnload = await engine.activeModel
        XCTAssertEqual(activeAfterUnload, .yoozQuality)
        XCTAssertEqual(residency.currentCacheLimitBytes(), (512 + 512) * mib)

        // Simulate delayed Quality reload (350 ms) so processWithActiveModel arrives mid-reload.
        await qualityStub.setLoadDelay(nanoseconds: 350_000_000)

        // prewarm arrives at startRecording while Quality 4B is .cached -> returns .reloading immediately!
        let prewarmResponse = await engine.prewarmPrefix(
            mode: .standard,
            contextVocabulary: ["YoozLabs"],
            contextAppName: "Notes"
        )
        XCTAssertEqual(prewarmResponse.status, .reloading)

        // process arrives BEFORE 4B finishes reloading -> must serve immediately on already-hot Light!
        let fallbackResult = await engine.processWithActiveModel(
            text: "hello world",
            mode: .standard,
            contextVocabulary: ["YoozLabs"],
            contextAppName: "Notes"
        )
        XCTAssertEqual(fallbackResult.modelUsed, .light)
        let lightGenCount = await lightStub.generateCalls.count
        XCTAssertEqual(lightGenCount, 1)
        let qualityGenBeforeReload = await qualityStub.generateCalls.count
        XCTAssertEqual(qualityGenBeforeReload, 0)

        // Wait for background Quality reload + prewarm to complete.
        let deadline = ContinuousClock.now + .seconds(5)
        while ContinuousClock.now < deadline {
            if await engine.isQualityModelLoaded,
               !(await qualityStub.prewarmPrompts.isEmpty) {
                break
            }
            try await Task.sleep(nanoseconds: 50_000_000)
        }
        let qualityLoadedAfterReload = await engine.isQualityModelLoaded
        XCTAssertTrue(qualityLoadedAfterReload)
        let qualityPrewarms = await qualityStub.prewarmPrompts
        XCTAssertFalse(qualityPrewarms.isEmpty, "background reload must prewarm prefix for next dictation")

        // Next dictation runs directly on reloaded + prewarmed Quality!
        let nextResult = await engine.processWithActiveModel(
            text: "second dictation",
            mode: .standard,
            contextVocabulary: ["YoozLabs"],
            contextAppName: "Notes"
        )
        XCTAssertEqual(nextResult.modelUsed, .quality)
        let qualityGenAfterReload = await qualityStub.generateCalls.count
        XCTAssertEqual(qualityGenAfterReload, 1)

        // Memory pressure .warning drops KV cache without unloading Quality weights.
        await engine.handleMemoryPressure(.warning)
        let qualityLoadedAfterWarning = await engine.isQualityModelLoaded
        XCTAssertTrue(qualityLoadedAfterWarning)
        let qualityClears = await qualityStub.clearSessionCount
        XCTAssertGreaterThanOrEqual(qualityClears, 1)

        // Memory pressure .critical drops KV cache AND unloads idle Quality while keeping activeModel == .yoozQuality.
        await engine.handleMemoryPressure(.critical)
        let qualityLoadedAfterCritical = await engine.isQualityModelLoaded
        let lightLoadedAfterCritical = await engine.isLightModelLoaded
        XCTAssertFalse(qualityLoadedAfterCritical)
        XCTAssertTrue(lightLoadedAfterCritical)
        let activeAfterCritical = await engine.activeModel
        XCTAssertEqual(activeAfterCritical, .yoozQuality)
    }

    func test64GBGovernorDoesNotIdleUnloadAndEvictsLightOnSwitch() async throws {
        let clock = ClockBox()
        let lightStub = StubLLMBackend(modelType: .yoozLight, isLoaded: false, isModelCached: true)
        let qualityStub = StubLLMBackend(modelType: .yoozQuality, isLoaded: false, isModelCached: true)

        let engine = TouchUpEngine(
            residencyPolicy: TouchUpResidencyPolicy(
                physicalMemoryBytes: 64 * gib,
                environment: [:]
            ),
            now: { clock.now() },
            backendFactory: { type, _ in
                type == .yoozQuality ? qualityStub : lightStub
            }
        )

        _ = try await engine.setActiveModel(.yoozLight, preload: true)
        _ = try await engine.setActiveModel(.yoozQuality, preload: true)

        let lightLoaded64 = await engine.isLightModelLoaded
        let qualityLoaded64 = await engine.isQualityModelLoaded
        XCTAssertFalse(lightLoaded64, "64 GB tier retains single-resident eviction of Light")
        XCTAssertTrue(qualityLoaded64)

        clock.advance(seconds: 3600)
        let unloaded = await engine.evaluateQualityIdleUnloadIfNeeded()
        XCTAssertFalse(unloaded, "64 GB tier has 0 idle TTL unload")
        let qualityStillLoaded64 = await engine.isQualityModelLoaded
        XCTAssertTrue(qualityStillLoaded64)

        // Critical memory pressure clears KV cache on 64 GB without unloading Quality.
        await engine.handleMemoryPressure(.critical)
        let qualityStillLoadedAfterCritical = await engine.isQualityModelLoaded
        XCTAssertTrue(qualityStillLoadedAfterCritical, "64 GB tier must keep Quality resident on .critical pressure")
        let qualityClears = await qualityStub.clearSessionCount
        XCTAssertGreaterThanOrEqual(qualityClears, 1)
    }

    func testInUseQualityIsNotUnloadedAcrossAsyncCheck() async throws {
        let clock = ClockBox()
        let lightStub = StubLLMBackend(modelType: .yoozLight, isLoaded: false, isModelCached: true)
        let qualityStub = StubLLMBackend(modelType: .yoozQuality, isLoaded: false, isModelCached: true)

        let engine = TouchUpEngine(
            residencyPolicy: TouchUpResidencyPolicy(
                physicalMemoryBytes: 16 * gib,
                environment: [:]
            ),
            now: { clock.now() },
            backendFactory: { type, _ in
                type == .yoozQuality ? qualityStub : lightStub
            }
        )

        _ = try await engine.setActiveModel(.yoozQuality, preload: true)
        clock.advance(seconds: 180)

        // Pause `evaluateQualityIdleUnloadIfNeeded` inside `await isQualityModelLoaded`
        // while an incoming dictation acquires Quality and enters `generate()`.
        await qualityStub.armNextIsLoadedPause()
        await qualityStub.armGeneratePause()

        let idleTask = Task { await engine.evaluateQualityIdleUnloadIfNeeded() }
        await qualityStub.waitUntilIsLoadedPaused()

        let firstGenTask = Task {
            await engine.processWithActiveModel(text: "in flight dictation", mode: .standard)
        }
        await qualityStub.waitUntilGeneratePaused()

        await qualityStub.resumePausedIsLoaded()
        let didIdleUnload = await idleTask.value
        XCTAssertFalse(didIdleUnload, "Idle TTL check must not unload Quality if generation starts during async probe")
        let unloadsDuringGen = await qualityStub.unloadCount
        XCTAssertEqual(unloadsDuringGen, 0)

        await qualityStub.resumePausedGenerate()
        let firstResult = await firstGenTask.value
        XCTAssertEqual(firstResult.modelUsed, .quality)

        // Repeat the same deterministic interleaving for `.critical` memory pressure.
        await qualityStub.armNextIsLoadedPause()
        await qualityStub.armGeneratePause()

        let pressureTask = Task { await engine.handleMemoryPressure(.critical) }
        await qualityStub.waitUntilIsLoadedPaused()

        let secondGenTask = Task {
            await engine.processWithActiveModel(text: "second in flight dictation", mode: .standard)
        }
        await qualityStub.waitUntilGeneratePaused()

        await qualityStub.resumePausedIsLoaded()
        await pressureTask.value
        let unloadsAfterPressureRace = await qualityStub.unloadCount
        XCTAssertEqual(unloadsAfterPressureRace, 0, "Critical pressure must not unload Quality if generation starts during async probe")

        await qualityStub.resumePausedGenerate()
        let secondResult = await secondGenTask.value
        XCTAssertEqual(secondResult.modelUsed, .quality)

        // Once Quality is genuinely idle and TTL has elapsed, idle unload proceeds.
        clock.advance(seconds: 180)
        let unloadedWhenIdle = await engine.evaluateQualityIdleUnloadIfNeeded()
        XCTAssertTrue(unloadedWhenIdle)
        let finalUnloads = await qualityStub.unloadCount
        XCTAssertEqual(finalUnloads, 1)
    }

    func testPreloadWithQualityAppliesGovernorCapAndIdleTTL() async throws {
        let clock = ClockBox()
        let residency = MLXResidency()
        _ = residency.register(.stt)
        let lightStub = StubLLMBackend(modelType: .yoozLight, isLoaded: false, isModelCached: true)
        let qualityStub = StubLLMBackend(modelType: .yoozQuality, isLoaded: false, isModelCached: true)

        let engine = TouchUpEngine(
            residencyPolicy: TouchUpResidencyPolicy(
                physicalMemoryBytes: 16 * gib,
                environment: [:]
            ),
            residency: residency,
            now: { clock.now() },
            backendFactory: { type, _ in
                type == .yoozQuality ? qualityStub : lightStub
            }
        )

        try await engine.preload(loadQuality: true)
        _ = residency.register(.touchUp) // Simulate MLXLLMBackend.load() residency registration
        XCTAssertEqual(residency.currentCacheLimitBytes(), (512 + 384) * mib)

        clock.advance(seconds: 180)
        let unloaded = await engine.evaluateQualityIdleUnloadIfNeeded()
        XCTAssertTrue(unloaded, "preload(loadQuality: true) must arm the governor idle TTL")
    }
}
