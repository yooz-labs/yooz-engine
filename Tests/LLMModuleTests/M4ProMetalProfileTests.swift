// M4ProMetalProfileTests.swift
// LLMModuleTests
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// Live M4 Pro 64 GB MLX Metal profiling for ENG-603 (Light 0.8B & Quality 4B
// using production MLXLLMBackend cold/hot-KV paths).
// Gated behind YOOZ_ENG603_PROFILE=1; skipped during normal `swift test`.

import Darwin
import EngineCore
import Foundation
import XCTest
@testable import LLMModule

final class M4ProMetalProfileTests: XCTestCase {
    private var shouldRunProfile: Bool {
        ProcessInfo.processInfo.environment["YOOZ_ENG603_PROFILE"] == "1"
    }

    private struct ProfileSummary: Codable {
        let modelId: String
        let scenario: String
        let usedCachedPrefix: Bool
        let trials: Int
        let prefixTokensMedian: Int
        let userTokensMedian: Int
        let ttftP50Ms: Double
        let ttftP95Ms: Double
        let totalP50Ms: Double
        let totalP95Ms: Double
        let residentMemoryMB: Double
    }

    private struct LLMProfileReport: Codable {
        let card: String
        let timestampISO8601: String
        let summaries: [ProfileSummary]
    }

    private static let shortUtterances: [String] = [
        "we moved the dns over to cloud flare last week",
        "check the aws s three bucket permissions for robin hood",
        "the kickoff meeting is at nasa hq on thursday at two pm",
        "please verify the slack webhook before deploying to prod",
        "robin hood engineering pushed a hotfix for cloud flare workers",
        "we need more space on the aws s three archive volume",
        "i checked my robin hood portfolio this morning before standup",
        "nasa hq scheduled a review on slack for monday morning",
        "cloud flare blocked the bad traffic hitting aws s three",
        "ask the team in slack whether nasa hq approved the timeline"
    ]

    private static let longDictationPrompt: String = Array(
        repeating: "we moved the dns over to cloud flare last week and verified the aws s three bucket "
            + "permissions for robin hood engineering before the nasa hq review on slack.",
        count: 14
    ).joined(separator: " ")

    func testProfileLightAndQualityM4ProMetal() async throws {
        try XCTSkipUnless(
            shouldRunProfile,
            "Set YOOZ_ENG603_PROFILE=1 to run the live M4 Pro MLX Metal LLM profiling"
        )

        let contextBlock = YoozPrompts.contextBlock(
            vocabulary: ["Robinhood", "Cloudflare", "AWS S3", "NASA HQ"],
            appName: "Slack",
            scenario: "chat"
        ) ?? ""
        let lightSystemPrompt = YoozPrompts.lightStandard + "\n\n" + contextBlock
        let qualitySystemPrompt = YoozPrompts.qualityStandard + "\n\n" + contextBlock

        var summaries: [ProfileSummary] = []

        for (modelType, systemPrompt) in [
            (LLMModelType.yoozLight, lightSystemPrompt),
            (LLMModelType.yoozQuality, qualitySystemPrompt),
        ] {
            let backend = MLXLLMBackend.create(for: modelType)
            try await backend.load()

            await backend.clearSession()
            _ = try await backend.generate(prompt: Self.shortUtterances[0], systemPrompt: systemPrompt)

            var shortCold: [MLXGenerateMetrics] = []
            for utterance in Self.shortUtterances {
                await backend.clearSession()
                _ = try await backend.generate(prompt: utterance, systemPrompt: systemPrompt)
                if let m = await backend.lastGenerateMetrics {
                    shortCold.append(m)
                }
            }
            summaries.append(makeSummary(modelId: modelType.rawValue, scenario: "short_cold", metrics: shortCold))

            await backend.clearSession()
            _ = try await backend.prewarm(systemPrompt: systemPrompt, workloadClass: .background)
            var shortHot: [MLXGenerateMetrics] = []
            for utterance in Self.shortUtterances {
                await backend.resetForNewSession()
                _ = try await backend.generate(prompt: utterance, systemPrompt: systemPrompt)
                if let m = await backend.lastGenerateMetrics {
                    shortHot.append(m)
                }
            }
            summaries.append(makeSummary(modelId: modelType.rawValue, scenario: "short_hot_kv", metrics: shortHot))

            var longCold: [MLXGenerateMetrics] = []
            for _ in 0..<5 {
                await backend.clearSession()
                _ = try await backend.generate(prompt: Self.longDictationPrompt, systemPrompt: systemPrompt)
                if let m = await backend.lastGenerateMetrics {
                    longCold.append(m)
                }
            }
            summaries.append(makeSummary(modelId: modelType.rawValue, scenario: "long_cold_multichunk", metrics: longCold))

            await backend.unload()
        }

        let report = LLMProfileReport(
            card: "ENG-603",
            timestampISO8601: ISO8601DateFormatter().string(from: Date()),
            summaries: summaries
        )

        let outDir = URL(fileURLWithPath: "/Volumes/S1/yooz/benchmarks/v07-product-ane/ENG-603")
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let reportData = try encoder.encode(report)
        try reportData.write(to: outDir.appendingPathComponent("llm-m4pro-live-summary.json"))
    }

    private func makeSummary(
        modelId: String,
        scenario: String,
        metrics: [MLXGenerateMetrics]
    ) -> ProfileSummary {
        let ttfts = metrics.map(\.ttftMs)
        let totals = metrics.map(\.totalMs)
        return ProfileSummary(
            modelId: modelId,
            scenario: scenario,
            usedCachedPrefix: metrics.allSatisfy(\.usedCachedPrefix),
            trials: metrics.count,
            prefixTokensMedian: Int(percentile(metrics.map { Double($0.prefixTokenCount) }, p: 0.5)),
            userTokensMedian: Int(percentile(metrics.map { Double($0.userTokenCount) }, p: 0.5)),
            ttftP50Ms: round2(percentile(ttfts, p: 0.5)),
            ttftP95Ms: round2(percentile(ttfts, p: 0.95)),
            totalP50Ms: round2(percentile(totals, p: 0.5)),
            totalP95Ms: round2(percentile(totals, p: 0.95)),
            residentMemoryMB: round2(Self.residentMemoryMB())
        )
    }

    private func percentile(_ values: [Double], p: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let rank = p * Double(sorted.count - 1)
        let lower = Int(floor(rank))
        let upper = Int(ceil(rank))
        if lower == upper { return sorted[lower] }
        let frac = rank - Double(lower)
        return sorted[lower] * (1.0 - frac) + sorted[upper] * frac
    }

    private func round2(_ v: Double) -> Double {
        (v * 100.0).rounded() / 100.0
    }

    private static func residentMemoryMB() -> Double {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(
            MemoryLayout<mach_task_basic_info>.size / MemoryLayout<integer_t>.size
        )
        let result = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
            }
        }
        guard result == KERN_SUCCESS else { return -1 }
        return Double(info.resident_size) / 1_048_576.0
    }
}
