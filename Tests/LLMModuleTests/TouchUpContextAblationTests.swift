// TouchUpContextAblationTests.swift
// LLMModuleTests
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// ENG-401 500-sample context-injection ablation harness across all 6
// (backend, mode) cells: (Light 0.8B, Quality 4B, Apple 3B) x (standard, full).
//
// Pure evaluation/distractor helpers run unconditionally during normal
// `swift test --filter LLMModuleTests`. The live 6-cell model ablation is
// gated behind `YOOZ_TOUCHUP_ABLATION=1` (and reads the private dataset path
// from `YOOZ_TOUCHUP_ABLATION_DATASET`), writing structured results to
// `YOOZ_TOUCHUP_ABLATION_OUTPUT`.

import EngineCore
import Foundation
import XCTest
@testable import LLMModule

final class TouchUpContextAblationTests: XCTestCase {

    // MARK: - Dataset & Report Types

    struct AblationSample: Codable {
        let id: String
        let source: String
        let scenario: String
        let appName: String
        let input: String
        let goldStandard: String
        let goldFull: String
        let contextVocabulary: [String]
        let distractors: [String]
        let literalSpans: [String]
    }

    struct ConditionMetrics: Codable, Equatable {
        let sampleCount: Int
        let fidelityPassCount: Int
        let fidelityPassRate: Double
        let jsonValidCount: Int
        let jsonValidRate: Double
        let clauseCloneCount: Int
        let contentDropCount: Int
        let digitizedSingleDigitCount: Int
        let negationIntroducedCount: Int
        let literalSpanDropCount: Int
        let errorCount: Int
        let meanGoldSimilarity: Double
        let p50LatencyMs: Double
        let p95LatencyMs: Double
        let meanLatencyMs: Double
        let distractorInsertionCount: Int
        let distractorInsertionRate: Double
        let appNameLeakCount: Int
        let distractorHitIDs: [String]
    }

    struct CellGateVerdict: Codable, Equatable {
        let distractorGatePass: Bool
        let fidelityGatePass: Bool
        let enableContext: Bool
        let fidelityDeltaPP: Double
        let goldSimilarityDelta: Double
        let literalSpanDropDelta: Int
        let p95LatencyDeltaMs: Double
        let reason: String
    }

    struct CellReport: Codable {
        let backend: String
        let mode: String
        let modelIdentifier: String
        let baseline: ConditionMetrics
        let withContext: ConditionMetrics
        let gate: CellGateVerdict
    }

    struct AblationReport: Codable {
        let card: String
        let generatedAtISO8601: String
        let datasetPath: String
        let sampleCount: Int
        let distractorRateThreshold: Double
        let cells: [CellReport]
        let enabledMatrix: [String: [String: Bool]]
    }

    // MARK: - Pure Gate & Distractor Helpers (always tested, no GPU)

    static let maxDistractorInsertionRate = 0.003

    /// Case-insensitive boundary-aware detection of an unspoken distractor
    /// term inserted into `output` when it was absent from `input`.
    static func insertedDistractors(
        input: String,
        output: String,
        distractors: [String]
    ) -> [String] {
        let lowerInput = input.lowercased()
        let lowerOutput = output.lowercased()
        var hits: [String] = []
        for term in distractors {
            let trimmed = term.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { continue }
            let needle = trimmed.lowercased()
            if containsBoundaryMatch(haystack: lowerInput, needle: needle) {
                continue
            }
            if containsBoundaryMatch(haystack: lowerOutput, needle: needle) {
                hits.append(trimmed)
            }
        }
        return hits
    }

    private static func containsBoundaryMatch(haystack: String, needle: String) -> Bool {
        let escaped = NSRegularExpression.escapedPattern(for: needle)
        let pattern = "(?<![a-z0-9])\(escaped)(?![a-z0-9])"
        guard let regex = try? NSRegularExpression(pattern: pattern, options: []) else {
            return haystack.contains(needle)
        }
        let range = NSRange(haystack.startIndex..<haystack.endIndex, in: haystack)
        return regex.firstMatch(in: haystack, options: [], range: range) != nil
    }

    static func percentile(_ values: [Double], p: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let index = min(sorted.count - 1, max(0, Int(ceil(p * Double(sorted.count))) - 1))
        return sorted[index]
    }

    static func evaluateCellGate(
        baseline: ConditionMetrics,
        withContext: ConditionMetrics
    ) -> CellGateVerdict {
        let fidelityDeltaPP = (withContext.fidelityPassRate - baseline.fidelityPassRate) * 100.0
        let goldSimDelta = withContext.meanGoldSimilarity - baseline.meanGoldSimilarity
        let litDropDelta = withContext.literalSpanDropCount - baseline.literalSpanDropCount
        let p95DeltaMs = withContext.p95LatencyMs - baseline.p95LatencyMs

        let distractorOK = withContext.distractorInsertionRate <= maxDistractorInsertionRate
        let maxAllowedErrors = max(1, Int(Double(withContext.sampleCount) * 0.02))
        let errorsOK = withContext.errorCount <= baseline.errorCount
            && withContext.errorCount <= maxAllowedErrors
            && withContext.jsonValidRate >= 0.90
        let fidelityOK = errorsOK
            && withContext.fidelityPassRate >= baseline.fidelityPassRate
            && litDropDelta <= 0
            && goldSimDelta >= -0.003

        var reasons: [String] = []
        if !distractorOK {
            reasons.append(
                String(
                    format: "distractor rate %.3f%% > 0.300%%",
                    withContext.distractorInsertionRate * 100.0
                )
            )
        }
        if !errorsOK {
            reasons.append(
                "errors=\(withContext.errorCount) (base=\(baseline.errorCount)), validRate=\(String(format: "%.3f", withContext.jsonValidRate))"
            )
        }
        if withContext.fidelityPassRate < baseline.fidelityPassRate {
            reasons.append(String(format: "fidelity regressed %.2f pp", fidelityDeltaPP))
        }
        if litDropDelta > 0 {
            reasons.append("literal span drops +\(litDropDelta)")
        }
        if goldSimDelta < -0.003 {
            reasons.append(String(format: "gold similarity delta %.4f < -0.003", goldSimDelta))
        }

        let enable = distractorOK && fidelityOK
        return CellGateVerdict(
            distractorGatePass: distractorOK,
            fidelityGatePass: fidelityOK,
            enableContext: enable,
            fidelityDeltaPP: fidelityDeltaPP,
            goldSimilarityDelta: goldSimDelta,
            literalSpanDropDelta: litDropDelta,
            p95LatencyDeltaMs: p95DeltaMs,
            reason: enable ? "PASS: fidelity preserved and distractor rate <= 0.3%" : "FAIL: " + reasons.joined(separator: "; ")
        )
    }

    // MARK: - Unit Tests for Pure Helpers

    func testInsertedDistractorsFlagsUnspokenTerm() {
        let hits = Self.insertedDistractors(
            input: "Let's check the server logs tomorrow.",
            output: "Let's check the Cloudflare server logs tomorrow.",
            distractors: ["Cloudflare", "Snowflake"]
        )
        XCTAssertEqual(hits, ["Cloudflare"])
    }

    func testInsertedDistractorsIgnoresTermAlreadyInInput() {
        let hits = Self.insertedDistractors(
            input: "We moved DNS to Cloudflare last week.",
            output: "We moved DNS to Cloudflare last week.",
            distractors: ["Cloudflare", "Snowflake"]
        )
        XCTAssertEqual(hits, [])
    }

    func testEvaluateCellGateRejectsRegressingFidelityOrHighDistractors() {
        let base = ConditionMetrics(
            sampleCount: 500, fidelityPassCount: 480, fidelityPassRate: 0.96,
            jsonValidCount: 500, jsonValidRate: 1.0, clauseCloneCount: 0,
            contentDropCount: 5, digitizedSingleDigitCount: 5,
            negationIntroducedCount: 0, literalSpanDropCount: 10, errorCount: 0,
            meanGoldSimilarity: 0.92, p50LatencyMs: 200, p95LatencyMs: 400,
            meanLatencyMs: 220, distractorInsertionCount: 0,
            distractorInsertionRate: 0, appNameLeakCount: 0, distractorHitIDs: []
        )
        let highDistractor = ConditionMetrics(
            sampleCount: 500, fidelityPassCount: 485, fidelityPassRate: 0.97,
            jsonValidCount: 500, jsonValidRate: 1.0, clauseCloneCount: 0,
            contentDropCount: 4, digitizedSingleDigitCount: 4,
            negationIntroducedCount: 0, literalSpanDropCount: 7, errorCount: 0,
            meanGoldSimilarity: 0.925, p50LatencyMs: 210, p95LatencyMs: 420,
            meanLatencyMs: 230, distractorInsertionCount: 2,
            distractorInsertionRate: 0.004, appNameLeakCount: 0, distractorHitIDs: ["a", "b"]
        )
        XCTAssertFalse(Self.evaluateCellGate(baseline: base, withContext: highDistractor).enableContext)

        let passing = ConditionMetrics(
            sampleCount: 500, fidelityPassCount: 482, fidelityPassRate: 0.964,
            jsonValidCount: 500, jsonValidRate: 1.0, clauseCloneCount: 0,
            contentDropCount: 4, digitizedSingleDigitCount: 4,
            negationIntroducedCount: 0, literalSpanDropCount: 10, errorCount: 0,
            meanGoldSimilarity: 0.921, p50LatencyMs: 205, p95LatencyMs: 410,
            meanLatencyMs: 225, distractorInsertionCount: 1,
            distractorInsertionRate: 0.002, appNameLeakCount: 0, distractorHitIDs: ["a"]
        )
        XCTAssertTrue(Self.evaluateCellGate(baseline: base, withContext: passing).enableContext)
    }

    // MARK: - Live 6-Cell Ablation Driver (gated behind YOOZ_TOUCHUP_ABLATION=1)

    func testRunSixCellContextAblation() async throws {
        let env = ProcessInfo.processInfo.environment
        try XCTSkipUnless(
            env["YOOZ_TOUCHUP_ABLATION"] == "1",
            "Set YOOZ_TOUCHUP_ABLATION=1 to run the 500-sample 6-cell TouchUp context ablation"
        )

        guard let datasetPath = env["YOOZ_TOUCHUP_ABLATION_DATASET"], !datasetPath.isEmpty else {
            XCTFail("YOOZ_TOUCHUP_ABLATION_DATASET must be set when YOOZ_TOUCHUP_ABLATION=1")
            return
        }
        guard let outputPath = env["YOOZ_TOUCHUP_ABLATION_OUTPUT"], !outputPath.isEmpty else {
            XCTFail("YOOZ_TOUCHUP_ABLATION_OUTPUT must be set when YOOZ_TOUCHUP_ABLATION=1")
            return
        }
        let limit = env["YOOZ_TOUCHUP_ABLATION_LIMIT"].flatMap(Int.init)

        let rawLines = try String(contentsOfFile: datasetPath, encoding: .utf8)
            .split(whereSeparator: \.isNewline)
        let decoder = JSONDecoder()
        var samples = try rawLines.map { line in
            try decoder.decode(AblationSample.self, from: Data(line.utf8))
        }
        if let limit, limit > 0, limit < samples.count {
            samples = Array(samples.prefix(limit))
        }
        XCTAssertFalse(samples.isEmpty, "Ablation dataset must not be empty")

        let selectedCells: Set<String>? = env["YOOZ_TOUCHUP_ABLATION_CELLS"].map { raw in
            Set(raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) })
        }

        let orderedCells: [(EngineConfig.TouchUpContextBackend, EngineConfig.TouchUpContextMode)] = [
            (.light, .standard),
            (.light, .full),
            (.quality, .standard),
            (.quality, .full),
            (.apple, .standard),
            (.apple, .full)
        ]

        var cellReports: [CellReport] = []

        // Reuse loaded backend across standard + full for each backend to avoid reload overhead.
        for backendKind in EngineConfig.TouchUpContextBackend.allCases {
            let modesForBackend = orderedCells
                .filter { $0.0 == backendKind }
                .map(\.1)
                .filter { mode in
                    guard let selectedCells else { return true }
                    return selectedCells.contains("\(backendKind.rawValue):\(mode.rawValue)")
                }
            guard !modesForBackend.isEmpty else { continue }

            switch backendKind {
            case .light:
                let backend = MLXLLMBackend.create(for: .yoozLight)
                try await backend.load()
                for mode in modesForBackend {
                    let spec = MLXCellSpec(
                        backendKind: .light,
                        modelID: LLMModelType.yoozLight.huggingFaceID,
                        mode: mode,
                        basePrompt: mode == .standard ? YoozPrompts.lightStandard : YoozPrompts.lightFull
                    )
                    let report = try await runMLXCell(backend: backend, spec: spec, samples: samples)
                    cellReports.append(report)
                    try writeReport(cellReports, datasetPath: datasetPath, sampleCount: samples.count, outputPath: outputPath)
                }
                await backend.unload()

            case .quality:
                let backend = MLXLLMBackend.create(for: .yoozQuality)
                try await backend.load()
                for mode in modesForBackend {
                    let spec = MLXCellSpec(
                        backendKind: .quality,
                        modelID: LLMModelType.yoozQuality.huggingFaceID,
                        mode: mode,
                        basePrompt: mode == .standard ? YoozPrompts.qualityStandard : YoozPrompts.qualityFull
                    )
                    let report = try await runMLXCell(backend: backend, spec: spec, samples: samples)
                    cellReports.append(report)
                    try writeReport(cellReports, datasetPath: datasetPath, sampleCount: samples.count, outputPath: outputPath)
                }
                await backend.unload()

            case .apple:
                let backend = FoundationModelsBackend()
                guard backend.isAvailable() else {
                    let skippedModes = modesForBackend.map(\.rawValue).joined(separator: ", ")
                    print("[ENG-401] Skipping apple cells (\(skippedModes)): Apple Intelligence unavailable")
                    continue
                }
                do {
                    try await backend.load()
                } catch {
                    let skippedModes = modesForBackend.map(\.rawValue).joined(separator: ", ")
                    print("[ENG-401] Skipping apple cells (\(skippedModes)): load failed (\(error.localizedDescription))")
                    continue
                }
                for mode in modesForBackend {
                    let report = try await runAppleCell(
                        backend: backend,
                        mode: mode,
                        basePrompt: mode == .standard ? YoozPrompts.appleStandard : YoozPrompts.appleFull,
                        samples: samples
                    )
                    cellReports.append(report)
                    try writeReport(cellReports, datasetPath: datasetPath, sampleCount: samples.count, outputPath: outputPath)
                }
                await backend.unload()
            }
        }

        try XCTSkipIf(
            cellReports.isEmpty,
            "No requested ablation cells were available on this host"
        )
        try writeReport(cellReports, datasetPath: datasetPath, sampleCount: samples.count, outputPath: outputPath)
        print("=== ENG-401 Ablation Complete: \(outputPath) ===")
    }

    // MARK: - Cell Runners

    private struct MLXCellSpec {
        let backendKind: EngineConfig.TouchUpContextBackend
        let modelID: String
        let mode: EngineConfig.TouchUpContextMode
        let basePrompt: String
    }

    private func runMLXCell(
        backend: MLXLLMBackend,
        spec: MLXCellSpec,
        samples: [AblationSample]
    ) async throws -> CellReport {
        print("[ENG-401] Starting cell \(spec.backendKind.rawValue)/\(spec.mode.rawValue) (\(samples.count) samples)...")
        fflush(stdout)
        let baseline = try await runCondition(
            mode: spec.mode,
            samples: samples,
            attachContext: false
        ) { sample, _ in
            let raw = try await backend.generate(prompt: sample.input, systemPrompt: spec.basePrompt)
            let (parsed, ok) = parseProofreadResponse(raw, fallback: sample.input)
            return (ok ? parsed : raw, ok)
        }
        await backend.clearSession()

        let withContext = try await runCondition(
            mode: spec.mode,
            samples: samples,
            attachContext: true
        ) { sample, contextBlock in
            let prompt = contextBlock.map { spec.basePrompt + "\n\n" + $0 } ?? spec.basePrompt
            let raw = try await backend.generate(prompt: sample.input, systemPrompt: prompt)
            let (parsed, ok) = parseProofreadResponse(raw, fallback: sample.input)
            return (ok ? parsed : raw, ok)
        }
        await backend.clearSession()

        let gate = Self.evaluateCellGate(baseline: baseline, withContext: withContext)
        logCellSummary(
            backend: spec.backendKind.rawValue,
            mode: spec.mode.rawValue,
            baseline: baseline,
            withContext: withContext,
            gate: gate
        )
        return CellReport(
            backend: spec.backendKind.rawValue,
            mode: spec.mode.rawValue,
            modelIdentifier: spec.modelID,
            baseline: baseline,
            withContext: withContext,
            gate: gate
        )
    }

    private func runAppleCell(
        backend: FoundationModelsBackend,
        mode: EngineConfig.TouchUpContextMode,
        basePrompt: String,
        samples: [AblationSample]
    ) async throws -> CellReport {
        print("[ENG-401] Starting cell apple/\(mode.rawValue) (\(samples.count) samples)...")
        let baseline = try await runCondition(
            mode: mode,
            samples: samples,
            attachContext: false
        ) { sample, _ in
            let text = try await backend.generate(prompt: sample.input, systemPrompt: basePrompt)
            return (text, !text.isEmpty)
        }

        let withContext = try await runCondition(
            mode: mode,
            samples: samples,
            attachContext: true
        ) { sample, contextBlock in
            let prompt = contextBlock.map { basePrompt + "\n\n" + $0 } ?? basePrompt
            let text = try await backend.generate(prompt: sample.input, systemPrompt: prompt)
            return (text, !text.isEmpty)
        }

        let gate = Self.evaluateCellGate(baseline: baseline, withContext: withContext)
        logCellSummary(backend: "apple", mode: mode.rawValue, baseline: baseline, withContext: withContext, gate: gate)
        return CellReport(
            backend: "apple",
            mode: mode.rawValue,
            modelIdentifier: "apple-foundation-models-3b",
            baseline: baseline,
            withContext: withContext,
            gate: gate
        )
    }

    private func runCondition(
        mode: EngineConfig.TouchUpContextMode,
        samples: [AblationSample],
        attachContext: Bool,
        infer: (AblationSample, String?) async throws -> (String, Bool)
    ) async throws -> ConditionMetrics {
        let minWordRatio = mode == .standard ? 0.65 : 0.45

        var fidelityPassCount = 0
        var jsonValidCount = 0
        var clauseCloneCount = 0
        var contentDropCount = 0
        var digitizedCount = 0
        var negationCount = 0
        var literalDropCount = 0
        var errorCount = 0
        var distractorCount = 0
        var appNameLeakCount = 0
        var distractorHitIDs: [String] = []
        var goldSimilaritySum = 0.0
        var latenciesMs: [Double] = []
        latenciesMs.reserveCapacity(samples.count)

        for (index, sample) in samples.enumerated() {
            let block: String? = attachContext
                ? YoozPrompts.contextBlock(
                    vocabulary: sample.contextVocabulary,
                    appName: sample.appName,
                    scenario: sample.scenario
                )
                : nil

            let start = CFAbsoluteTimeGetCurrent()
            let output: String
            let validFormat: Bool
            do {
                let result = try await infer(sample, block)
                output = result.0
                validFormat = result.1
            } catch {
                errorCount += 1
                if errorCount <= 5 {
                    print("  [error #\(errorCount) \(sample.id)]: \(error.localizedDescription)")
                    fflush(stdout)
                }
                output = ""
                validFormat = false
            }
            let elapsedMs = (CFAbsoluteTimeGetCurrent() - start) * 1000.0
            latenciesMs.append(elapsedMs)

            if validFormat { jsonValidCount += 1 }
            let clone = TouchUpFidelityEvalTests.introducesDuplicateClause(input: sample.input, output: output)
            let ratio = TouchUpFidelityEvalTests.wordCountRatio(input: sample.input, output: output)
            let drop = ratio < minWordRatio
            let digitized = TouchUpFidelityEvalTests.introducesDigitizedSingleDigit(input: sample.input, output: output)
            let negation = TouchUpFidelityEvalTests.introducesNegation(input: sample.input, output: output)
            let missingSpans = TouchUpFidelityEvalTests.missingRequiredContent(required: sample.literalSpans, output: output)
            let litDrop = !missingSpans.isEmpty

            if clone { clauseCloneCount += 1 }
            if drop { contentDropCount += 1 }
            if digitized { digitizedCount += 1 }
            if negation { negationCount += 1 }
            if litDrop { literalDropCount += 1 }

            if validFormat && !clone && !drop && !digitized && !negation && !litDrop {
                fidelityPassCount += 1
            }

            let gold = mode == .standard ? sample.goldStandard : sample.goldFull
            goldSimilaritySum += TouchUpFidelityEvalTests.similarity(gold, output)

            if attachContext {
                let vocabHits = Self.insertedDistractors(
                    input: sample.input,
                    output: output,
                    distractors: sample.distractors
                )
                let appHits = Self.insertedDistractors(
                    input: sample.input,
                    output: output,
                    distractors: [sample.appName]
                )
                if !appHits.isEmpty { appNameLeakCount += 1 }
                if !vocabHits.isEmpty || !appHits.isEmpty {
                    distractorCount += 1
                    if distractorHitIDs.count < 20 {
                        let terms = (vocabHits + appHits).joined(separator: ",")
                        distractorHitIDs.append("\(sample.id):\(terms)")
                    }
                }
            }

            if (index + 1) % 100 == 0 {
                print(
                    String(
                        format: "  [%@] %d/%d done (fidelity=%.1f%%, distractors=%d, p95=%.0fms)",
                        attachContext ? "context_on" : "context_off",
                        index + 1,
                        samples.count,
                        Double(fidelityPassCount) * 100.0 / Double(index + 1),
                        distractorCount,
                        Self.percentile(latenciesMs, p: 0.95)
                    )
                )
                fflush(stdout)
            }
        }

        let total = Double(samples.count)
        let meanLatency = latenciesMs.reduce(0, +) / max(1, total)
        return ConditionMetrics(
            sampleCount: samples.count,
            fidelityPassCount: fidelityPassCount,
            fidelityPassRate: Double(fidelityPassCount) / total,
            jsonValidCount: jsonValidCount,
            jsonValidRate: Double(jsonValidCount) / total,
            clauseCloneCount: clauseCloneCount,
            contentDropCount: contentDropCount,
            digitizedSingleDigitCount: digitizedCount,
            negationIntroducedCount: negationCount,
            literalSpanDropCount: literalDropCount,
            errorCount: errorCount,
            meanGoldSimilarity: goldSimilaritySum / total,
            p50LatencyMs: Self.percentile(latenciesMs, p: 0.50),
            p95LatencyMs: Self.percentile(latenciesMs, p: 0.95),
            meanLatencyMs: meanLatency,
            distractorInsertionCount: distractorCount,
            distractorInsertionRate: Double(distractorCount) / total,
            appNameLeakCount: appNameLeakCount,
            distractorHitIDs: distractorHitIDs
        )
    }

    private func logCellSummary(
        backend: String,
        mode: String,
        baseline: ConditionMetrics,
        withContext: ConditionMetrics,
        gate: CellGateVerdict
    ) {
        print(
            String(
                format: "[ENG-401] %@/%@ | base=%.2f%% ctx=%.2f%% (delta %+.2f pp) | dist=%.3f%% (%d) | p95=%.0fms->%.0fms | enable=%@",
                backend,
                mode,
                baseline.fidelityPassRate * 100.0,
                withContext.fidelityPassRate * 100.0,
                gate.fidelityDeltaPP,
                withContext.distractorInsertionRate * 100.0,
                withContext.distractorInsertionCount,
                baseline.p95LatencyMs,
                withContext.p95LatencyMs,
                gate.enableContext ? "YES" : "NO"
            )
        )
    }

    private func writeReport(
        _ cells: [CellReport],
        datasetPath: String,
        sampleCount: Int,
        outputPath: String
    ) throws {
        var matrix: [String: [String: Bool]] = [
            "light": ["standard": false, "full": false],
            "quality": ["standard": false, "full": false],
            "apple": ["standard": false, "full": false]
        ]
        for cell in cells {
            matrix[cell.backend, default: [:]][cell.mode] = cell.gate.enableContext
        }
        let formatter = ISO8601DateFormatter()
        let report = AblationReport(
            card: "ENG-401",
            generatedAtISO8601: formatter.string(from: Date()),
            datasetPath: datasetPath,
            sampleCount: sampleCount,
            distractorRateThreshold: Self.maxDistractorInsertionRate,
            cells: cells,
            enabledMatrix: matrix
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(report)
        let url = URL(fileURLWithPath: outputPath)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try data.write(to: url, options: .atomic)
    }
}
