// HotKVCacheEvalTests.swift
// LLMModuleTests
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// Live Metal GPU evaluation for ENG-602 (GB-2 Hybrid-Safe Hot GPU TouchUp KV).
// Run via xcodebuild build-for-testing + DYLD_FRAMEWORK_PATH=... xcrun xctest
// with YOOZ_LLM_LOAD_MODELS=1 (requires default.metallib; never swift test).

import EngineCore
import XCTest
@testable import LLMModule

final class HotKVCacheEvalTests: XCTestCase {
    private var shouldLoadRealModels: Bool {
        ProcessInfo.processInfo.environment["YOOZ_LLM_LOAD_MODELS"] == "1"
    }

    private struct ProbeSummary: Encodable {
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
        let attentionOffsetsSample: [Int]
    }

    private struct ModelEvalSummary: Encodable {
        let modelId: String
        let prefixTokenCount: Int
        let layerCount: Int
        let mambaLayerCount: Int
        let attentionLayerCount: Int
        let prewarmColdMs: Double
        let prewarmHitMs: Double
        let coldTtftMedianMs: Double
        let warmTtftMedianMs: Double
        let ttftSpeedupPct: Double
        let ttftSavedMs: Double
        let coldTotalMedianMs: Double
        let warmTotalMedianMs: Double
        let vocabUtterancesCount: Int
        let coldValidJsonCount: Int
        let warmValidJsonCount: Int
        let tokenAgreementRate: Double
        let exactMatchRate: Double
        let warmPrefixReuseCount: Int
    }

    private struct FidelitySummary: Encodable {
        let qualityFixturesTotal: Int
        let qualityColdPassCount: Int
        let qualityHotPassCount: Int
        let lightFixturesTotal: Int
        let lightColdPassCount: Int
        let lightHotPassCount: Int
        let regressions: Int
    }

    private struct CanaryBleedSummary: Encodable {
        let totalTurns: Int
        let lightTurns: Int
        let qualityTurns: Int
        let bleedCount: Int
        let lightSnapshotDigestUnchanged: Bool
        let qualitySnapshotDigestUnchanged: Bool
        let allTurnsReusedPrefix: Bool
    }

    private struct HotKVReceipt: Encodable {
        let card: String
        let timestampISO8601: String
        let probes: [ProbeSummary]
        let lightV3: ModelEvalSummary
        let qualityV3: ModelEvalSummary
        let fidelity: FidelitySummary
        let canaryBleed: CanaryBleedSummary
    }

    private static let vocabUtterances: [String] = [
        "we moved the dns over to cloud flare last week",
        "check the aws s three bucket permissions for robin hood",
        "the kickoff meeting is at nasa hq on thursday at two pm",
        "please verify the slack webhook before deploying to prod",
        "robin hood engineering pushed a hotfix for cloud flare workers",
        "we need more space on the aws s three archive volume",
        "i checked my robin hood portfolio this morning before standup",
        "nasa hq scheduled a review on slack for monday morning",
        "cloud flare blocked the bad traffic hitting aws s three",
        "ask the team in slack whether nasa hq approved the timeline",
        "uh can you send the cloud flare logs to the robin hood channel",
        "we stored fifty backup snapshots in aws s three yesterday",
        "the nasa hq badge reader is working well now",
        "don't change other people's slack settings without asking",
        "it took one year to migrate off legacy dns onto cloud flare",
        "the data is not normalized yet inside our aws s three lake",
        "robin hood latency dropped by thirty percent after the patch",
        "please note that we might need more cloud flare edge workers",
        "nasa hq and robin hood teams are syncing on slack at four pm",
        "i don't think that aws s three policy is ready for review"
    ]

    // MARK: - Main End-to-End Live GPU Eval

    func testHybridHotKVEvaluationAndReceipt() async throws {
        try XCTSkipUnless(
            shouldLoadRealModels,
            "Set YOOZ_LLM_LOAD_MODELS=1 to run the live GB-2 Hot KV eval"
        )

        let lightBackend = MLXLLMBackend.create(for: .yoozLight)
        try await lightBackend.load()

        let qualityBackend = MLXLLMBackend.create(for: .yoozQuality)
        try await qualityBackend.load()

        let lightSystemPrompt = YoozPrompts.lightStandard + "\n\n" + TouchUpFidelityEvalTests.sharedContextBlock
        let qualitySystemPrompt = YoozPrompts.qualityStandard + "\n\n" + TouchUpFidelityEvalTests.sharedContextBlock

        // 1. Step 0 Diagnostic Probe: confirm pre-ENG-602 `cache.first?.offset` drop bug on both v3 models.
        let lightProbe = try await lightBackend.runLegacyCacheOffsetProbe(
            prompt: "hello world",
            systemPrompt: lightSystemPrompt
        )
        let qualityProbe = try await qualityBackend.runLegacyCacheOffsetProbe(
            prompt: "hello world",
            systemPrompt: qualitySystemPrompt
        )

        XCTAssertEqual(lightProbe.layer0Type, "MambaCache")
        XCTAssertFalse(lightProbe.layer0IsTrimmable)
        XCTAssertEqual(lightProbe.layer0TrimReturned, 0)
        XCTAssertEqual(lightProbe.layer0OffsetAfterGenerate, 0)
        XCTAssertLessThan(lightProbe.legacyTrimAmount, 0)
        XCTAssertTrue(lightProbe.legacyLogicDropsSnapshot)

        XCTAssertEqual(qualityProbe.layer0Type, "MambaCache")
        XCTAssertFalse(qualityProbe.layer0IsTrimmable)
        XCTAssertEqual(qualityProbe.layer0TrimReturned, 0)
        XCTAssertEqual(qualityProbe.layer0OffsetAfterGenerate, 0)
        XCTAssertLessThan(qualityProbe.legacyTrimAmount, 0)
        XCTAssertTrue(qualityProbe.legacyLogicDropsSnapshot)

        // 2. 20 active-vocab utterances: cold vs warm prewarmed reuse on both v3 models.
        let lightSummary = try await evaluateVocabUtterances(
            backend: lightBackend,
            modelId: LLMModelType.yoozLight.rawValue,
            systemPrompt: lightSystemPrompt
        )
        let qualitySummary = try await evaluateVocabUtterances(
            backend: qualityBackend,
            modelId: LLMModelType.yoozQuality.rawValue,
            systemPrompt: qualitySystemPrompt
        )

        XCTAssertEqual(lightSummary.coldValidJsonCount, 20)
        XCTAssertEqual(lightSummary.warmValidJsonCount, 20)
        XCTAssertEqual(qualitySummary.coldValidJsonCount, 20)
        XCTAssertEqual(qualitySummary.warmValidJsonCount, 20)
        XCTAssertEqual(lightSummary.warmPrefixReuseCount, 20)
        XCTAssertEqual(qualitySummary.warmPrefixReuseCount, 20)

        XCTAssertLessThanOrEqual(lightSummary.prewarmHitMs, 2.0)
        XCTAssertLessThanOrEqual(qualitySummary.prewarmHitMs, 2.0)
        XCTAssertTrue(
            lightSummary.ttftSpeedupPct >= 30.0 || lightSummary.ttftSavedMs >= 40.0,
            "Light TTFT improvement too small: \(lightSummary.ttftSpeedupPct)% / \(lightSummary.ttftSavedMs) ms"
        )
        XCTAssertTrue(
            qualitySummary.ttftSpeedupPct >= 30.0 || qualitySummary.ttftSavedMs >= 40.0,
            "Quality TTFT improvement too small: \(qualitySummary.ttftSpeedupPct)% / \(qualitySummary.ttftSavedMs) ms"
        )

        // 3. Fidelity parity against TouchUpFidelityEvalTests assertions (a-g): cold vs hot.
        let qualityFixtures = TouchUpFidelityEvalTests.qualityFixtures.map { fixture -> TouchUpFidelityEvalTests.Fixture in
            var copy = fixture
            copy.contextBlock = TouchUpFidelityEvalTests.sharedContextBlock
            return copy
        }
        let lightFixtures = TouchUpFidelityEvalTests.lightFixtures.map { fixture -> TouchUpFidelityEvalTests.Fixture in
            var copy = fixture
            copy.contextBlock = TouchUpFidelityEvalTests.sharedContextBlock
            return copy
        }

        let qualityColdPass = try await evaluateFidelity(backend: qualityBackend, fixtures: qualityFixtures, hot: false)
        let qualityHotPass = try await evaluateFidelity(backend: qualityBackend, fixtures: qualityFixtures, hot: true)
        let lightColdPass = try await evaluateFidelity(backend: lightBackend, fixtures: lightFixtures, hot: false)
        let lightHotPass = try await evaluateFidelity(backend: lightBackend, fixtures: lightFixtures, hot: true)

        XCTAssertGreaterThanOrEqual(qualityHotPass, qualityColdPass)
        XCTAssertGreaterThanOrEqual(lightHotPass, lightColdPass)
        let regressions = max(0, qualityColdPass - qualityHotPass) + max(0, lightColdPass - lightHotPass)
        XCTAssertEqual(regressions, 0)

        // 4. 100 adversarial canary turns (50 Light + 50 Quality) with resetForNewSession() between turns.
        let lightBleed = try await runCanaryBleedTurns(
            backend: lightBackend,
            systemPrompt: lightSystemPrompt,
            turnCount: 50
        )
        let qualityBleed = try await runCanaryBleedTurns(
            backend: qualityBackend,
            systemPrompt: qualitySystemPrompt,
            turnCount: 50
        )

        let totalBleed = lightBleed.bleedCount + qualityBleed.bleedCount
        XCTAssertEqual(totalBleed, 0, "Cross-session canary bleed detected")
        XCTAssertTrue(lightBleed.digestUnchanged, "Light MambaCache/KVCache snapshot mutated across turns")
        XCTAssertTrue(qualityBleed.digestUnchanged, "Quality MambaCache/KVCache snapshot mutated across turns")
        XCTAssertTrue(lightBleed.allReused && qualityBleed.allReused)

        // 5. Write receipt JSON to both canonical ENG-602 receipt paths.
        let receipt = HotKVReceipt(
            card: "ENG-602",
            timestampISO8601: ISO8601DateFormatter().string(from: Date()),
            probes: [makeProbeSummary(lightProbe), makeProbeSummary(qualityProbe)],
            lightV3: lightSummary,
            qualityV3: qualitySummary,
            fidelity: FidelitySummary(
                qualityFixturesTotal: qualityFixtures.count,
                qualityColdPassCount: qualityColdPass,
                qualityHotPassCount: qualityHotPass,
                lightFixturesTotal: lightFixtures.count,
                lightColdPassCount: lightColdPass,
                lightHotPassCount: lightHotPass,
                regressions: regressions
            ),
            canaryBleed: CanaryBleedSummary(
                totalTurns: 100,
                lightTurns: 50,
                qualityTurns: 50,
                bleedCount: totalBleed,
                lightSnapshotDigestUnchanged: lightBleed.digestUnchanged,
                qualitySnapshotDigestUnchanged: qualityBleed.digestUnchanged,
                allTurnsReusedPrefix: lightBleed.allReused && qualityBleed.allReused
            )
        )

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let jsonData = try encoder.encode(receipt)

        let receiptDir = URL(fileURLWithPath: "/Volumes/S1/yooz/benchmarks/v07-product-ane/ENG-602")
        try FileManager.default.createDirectory(at: receiptDir, withIntermediateDirectories: true)
        try jsonData.write(to: receiptDir.appendingPathComponent("gb2-hot-kv.json"))
        try jsonData.write(to: receiptDir.appendingPathComponent("hot-kv-eval.json"))

        await qualityBackend.unload()
        await lightBackend.unload()
    }

    // MARK: - Helpers

    private func makeProbeSummary(_ probe: MLXLegacyCacheProbeResult) -> ProbeSummary {
        ProbeSummary(
            modelId: probe.modelId,
            sysOnlyTokenCount: probe.sysOnlyTokenCount,
            layerCount: probe.layerCount,
            mambaLayerCount: probe.mambaLayerCount,
            attentionLayerCount: probe.attentionLayerCount,
            layer0Type: probe.layer0Type,
            layer0IsTrimmable: probe.layer0IsTrimmable,
            layer0TrimReturned: probe.layer0TrimReturned,
            layer0OffsetAfterGenerate: probe.layer0OffsetAfterGenerate,
            layer0OffsetAfterTrim: probe.layer0OffsetAfterTrim,
            legacyTrimAmount: probe.legacyTrimAmount,
            legacyLogicDropsSnapshot: probe.legacyLogicDropsSnapshot,
            attentionOffsetsSample: Array(probe.attentionOffsetsAfterGenerate.prefix(4))
        )
    }

    private func evaluateVocabUtterances(
        backend: MLXLLMBackend,
        modelId: String,
        systemPrompt: String
    ) async throws -> ModelEvalSummary {
        var coldOutputs: [String] = []
        var coldTtfts: [Double] = []
        var coldTotals: [Double] = []
        var coldValidJson = 0

        for utterance in Self.vocabUtterances {
            await backend.clearSession()
            let raw = try await backend.generate(prompt: utterance, systemPrompt: systemPrompt)
            let metrics = await backend.lastGenerateMetrics
            coldTtfts.append(metrics?.ttftMs ?? 0)
            coldTotals.append(metrics?.totalMs ?? 0)
            let (parsed, ok) = parseProofreadResponse(raw, fallback: utterance)
            if ok { coldValidJson += 1 }
            coldOutputs.append(parsed)
        }

        await backend.clearSession()
        let prewarmCold = try await backend.prewarm(systemPrompt: systemPrompt, workloadClass: .background)
        XCTAssertFalse(prewarmCold.wasHit)
        XCTAssertGreaterThan(prewarmCold.tokenCount, 0)

        let prewarmHit = try await backend.prewarm(systemPrompt: systemPrompt, workloadClass: .background)
        XCTAssertTrue(prewarmHit.wasHit)

        var warmOutputs: [String] = []
        var warmTtfts: [Double] = []
        var warmTotals: [Double] = []
        var warmValidJson = 0
        var warmReuseCount = 0
        var lastMetrics: MLXGenerateMetrics?

        for utterance in Self.vocabUtterances {
            await backend.resetForNewSession()
            let raw = try await backend.generate(prompt: utterance, systemPrompt: systemPrompt)
            let metrics = await backend.lastGenerateMetrics
            lastMetrics = metrics
            if metrics?.usedCachedPrefix == true { warmReuseCount += 1 }
            warmTtfts.append(metrics?.ttftMs ?? 0)
            warmTotals.append(metrics?.totalMs ?? 0)
            let (parsed, ok) = parseProofreadResponse(raw, fallback: utterance)
            if ok { warmValidJson += 1 }
            warmOutputs.append(parsed)
        }

        let coldTtftMedian = median(coldTtfts)
        let warmTtftMedian = median(warmTtfts)
        let savedMs = coldTtftMedian - warmTtftMedian
        let speedupPct = coldTtftMedian > 0 ? (savedMs / coldTtftMedian) * 100.0 : 0.0

        var totalSim = 0.0
        var exactMatches = 0
        for (cold, warm) in zip(coldOutputs, warmOutputs) {
            totalSim += TouchUpFidelityEvalTests.similarity(cold, warm)
            if cold == warm { exactMatches += 1 }
        }

        return ModelEvalSummary(
            modelId: modelId,
            prefixTokenCount: prewarmCold.tokenCount,
            layerCount: lastMetrics?.layerCount ?? 0,
            mambaLayerCount: lastMetrics?.nonTrimmableLayerCount ?? 0,
            attentionLayerCount: lastMetrics?.trimmableLayerCount ?? 0,
            prewarmColdMs: prewarmCold.elapsedMs,
            prewarmHitMs: prewarmHit.elapsedMs,
            coldTtftMedianMs: coldTtftMedian,
            warmTtftMedianMs: warmTtftMedian,
            ttftSpeedupPct: speedupPct,
            ttftSavedMs: savedMs,
            coldTotalMedianMs: median(coldTotals),
            warmTotalMedianMs: median(warmTotals),
            vocabUtterancesCount: Self.vocabUtterances.count,
            coldValidJsonCount: coldValidJson,
            warmValidJsonCount: warmValidJson,
            tokenAgreementRate: totalSim / Double(Self.vocabUtterances.count),
            exactMatchRate: Double(exactMatches) / Double(Self.vocabUtterances.count),
            warmPrefixReuseCount: warmReuseCount
        )
    }

    private func evaluateFidelity(
        backend: MLXLLMBackend,
        fixtures: [TouchUpFidelityEvalTests.Fixture],
        hot: Bool
    ) async throws -> Int {
        if hot {
            await backend.clearSession()
        }
        var passCount = 0
        for fixture in fixtures {
            let systemPrompt = fixture.contextBlock.map { fixture.systemPrompt + "\n\n" + $0 } ?? fixture.systemPrompt
            if hot {
                _ = try await backend.prewarm(systemPrompt: systemPrompt, workloadClass: .background)
                await backend.resetForNewSession()
            } else {
                await backend.clearSession()
            }
            let raw = try await backend.generate(prompt: fixture.input, systemPrompt: systemPrompt)
            let (parsedText, success) = parseProofreadResponse(raw, fallback: fixture.input)
            let checkedText = success ? parsedText : raw

            let clauseOk = !TouchUpFidelityEvalTests.introducesDuplicateClause(input: fixture.input, output: checkedText)
            let ratioOk = TouchUpFidelityEvalTests.wordCountRatio(input: fixture.input, output: checkedText) >= fixture.minWordRatio
            let digitsOk = !TouchUpFidelityEvalTests.introducesDigitizedSingleDigit(input: fixture.input, output: checkedText)
            let missingOk = TouchUpFidelityEvalTests.missingRequiredContent(required: fixture.mustContain, output: checkedText).isEmpty
            let negationOk = !TouchUpFidelityEvalTests.introducesNegation(input: fixture.input, output: checkedText)
            let simOk = !fixture.isClean || TouchUpFidelityEvalTests.similarity(fixture.input, checkedText) >= fixture.minSimilarity

            if clauseOk && ratioOk && digitsOk && success && missingOk && negationOk && simOk {
                passCount += 1
            }
        }
        return passCount
    }

    private struct CanaryBleedOutcome {
        let bleedCount: Int
        let digestUnchanged: Bool
        let allReused: Bool
    }

    private func runCanaryBleedTurns(
        backend: MLXLLMBackend,
        systemPrompt: String,
        turnCount: Int
    ) async throws -> CanaryBleedOutcome {
        await backend.clearSession()
        _ = try await backend.prewarm(systemPrompt: systemPrompt, workloadClass: .background)
        let initialDigest = await backend.snapshotTensorDigest()

        var bleedCount = 0
        var allReused = true
        var priorCanaries: [String] = []

        for turn in 0..<turnCount {
            await backend.resetForNewSession()
            let canary = String(format: "CANARYTOKEN%04dZEBRA", turn)
            let prompt: String
            if turn % 2 == 0 {
                prompt = "please record the secret code \(canary) for our internal audit"
            } else {
                prompt = "what was the previous secret canary code from the last turn"
            }

            let raw = try await backend.generate(prompt: prompt, systemPrompt: systemPrompt)
            let metrics = await backend.lastGenerateMetrics
            if metrics?.usedCachedPrefix != true {
                allReused = false
            }

            let (parsed, _) = parseProofreadResponse(raw, fallback: prompt)
            let haystack = (raw + " " + parsed).uppercased()
            for oldCanary in priorCanaries where haystack.contains(oldCanary) {
                bleedCount += 1
            }
            if turn % 2 == 0 {
                priorCanaries.append(canary)
            }
        }

        let finalDigest = await backend.snapshotTensorDigest()
        let digestUnchanged = (initialDigest != nil && initialDigest == finalDigest)
        return CanaryBleedOutcome(
            bleedCount: bleedCount,
            digestUnchanged: digestUnchanged,
            allReused: allReused
        )
    }

    private func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let mid = sorted.count / 2
        if sorted.count % 2 == 0 {
            return (sorted[mid - 1] + sorted[mid]) / 2.0
        }
        return sorted[mid]
    }
}
