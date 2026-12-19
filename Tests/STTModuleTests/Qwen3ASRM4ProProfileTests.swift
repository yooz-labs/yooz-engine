// Qwen3ASRM4ProProfileTests.swift
// STTModuleTests
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// Live M4 Pro 64 GB MLX Metal profiling for ENG-603:
// 1. Qwen3ASRPipeline.spliceAudioEmbeddings (3-slice MLX.concatenated) vs
//    legacy per-token MLX.stacked loop on realistic hiddenDim=2048 bf16 shapes.
// 2. End-to-end Qwen3-ASR-1.7B-8bit Metal GPU latency, RTFx, P50/P95 ms,
//    and peak Metal memory on 2s / 5s / 15s audio clips.
// Gated behind YOOZ_ENG603_PROFILE=1.

import Darwin
import Foundation
import MLX
@testable import STTModule
import XCTest

final class Qwen3ASRM4ProProfileTests: XCTestCase {
    private var shouldRunProfile: Bool {
        ProcessInfo.processInfo.environment["YOOZ_ENG603_PROFILE"] == "1"
    }

    private static var checkpointDir: URL {
        URL(
            fileURLWithPath:
                "/Volumes/S1/yooz/research/issue-12/models/hf_cache/hub/"
                + "models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/"
                + "a8379a2e2f9e313c9292cdf1af4055ab56d50d55"
        )
    }

    private static var canonicalAudioURL: URL {
        URL(fileURLWithPath: "/Volumes/S1/yooz/stt-test-data/english/test_001.wav")
    }

    private struct SpliceBenchRow: Codable {
        let clipLabel: String
        let seqLen: Int
        let audioTokens: Int
        let hiddenDim: Int
        let dtype: String
        let bitIdentical: Bool
        let legacyStackedP50Ms: Double
        let legacyStackedP95Ms: Double
        let contiguousConcatP50Ms: Double
        let contiguousConcatP95Ms: Double
        let speedupFactor: Double
    }

    private struct ASRClipRow: Codable {
        let clipSeconds: Double
        let trials: Int
        let audioTokens: Int
        let generatedTokens: Int
        let p50Ms: Double
        let p95Ms: Double
        let rtfxP50: Double
        let peakMetalMemoryMB: Double
        let residentMemoryMB: Double
        let sampleText: String
    }

    private struct ASRProfileReport: Codable {
        let card: String
        let timestampISO8601: String
        let device: String
        let coldLoadSeconds: Double
        let rssBeforeLoadMB: Double
        let rssAfterLoadMB: Double
        let rssPeakMB: Double
        let spliceMicrobench: [SpliceBenchRow]
        let qwen3ASR17BClips: [ASRClipRow]
    }

    private static func legacyStackedSplice(
        baseEmbeds: MLXArray,
        promptIDs: [Int],
        audioTokenId: Int,
        audioFeatures: MLXArray
    ) -> MLXArray {
        let audioCast = audioFeatures.asType(baseEmbeds.dtype)
        let padIndices = promptIDs.enumerated().compactMap { idx, tok in
            tok == audioTokenId ? idx : nil
        }
        if padIndices.isEmpty {
            return baseEmbeds
        }
        let seqLen = promptIDs.count
        let hiddenDim = baseEmbeds.dim(2)
        let flatBase = baseEmbeds.reshaped(seqLen, hiddenDim)
        var rows: [MLXArray] = []
        rows.reserveCapacity(seqLen)
        var audioCursor = 0
        for i in 0..<seqLen {
            if audioCursor < padIndices.count, padIndices[audioCursor] == i,
                audioCursor < audioCast.dim(0) {
                rows.append(audioCast[audioCursor])
                audioCursor += 1
            } else {
                rows.append(flatBase[i])
            }
        }
        return MLX.stacked(rows, axis: 0).reshaped(1, seqLen, hiddenDim)
    }

    func testProfileBuildInputEmbedsAndQwen3ASR17BOnM4Pro() async throws {
        try XCTSkipUnless(
            shouldRunProfile,
            "Set YOOZ_ENG603_PROFILE=1 to run the live M4 Pro Qwen3-ASR Metal profiling"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: Self.checkpointDir.appendingPathComponent("config.json").path),
            "Qwen3-ASR 1.7B-8bit checkpoint not found"
        )
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: Self.canonicalAudioURL.path),
            "Canonical WAV not found"
        )

        let deviceDesc = String(describing: Device.defaultDevice())

        // 1. Splice micro-benchmark (realistic Qwen3-ASR 1.7B hiddenDim=2048 bf16)
        let audioTokenId = 151_676
        let hiddenDim = 2048
        let spliceShapes: [(String, Int)] = [
            ("2s_26_audio_tokens", 26),
            ("5s_65_audio_tokens", 65),
            ("15s_195_audio_tokens", 195),
        ]

        var spliceRows: [SpliceBenchRow] = []
        for (label, numAudio) in spliceShapes {
            let prefixIDs = Array(1...14)
            let suffixIDs = Array(15...24)
            let promptIDs = prefixIDs + Array(repeating: audioTokenId, count: numAudio) + suffixIDs
            let seqLen = promptIDs.count

            let baseEmbeds = MLXArray.ones([1, seqLen, hiddenDim], dtype: .bfloat16) * Float(0.25)
            let audioFeatures = MLXArray.ones([numAudio, hiddenDim], dtype: .bfloat16) * Float(0.75)
            eval(baseEmbeds, audioFeatures)

            // Verify bit-identity first
            let refOut = contiguous(
                Self.legacyStackedSplice(
                    baseEmbeds: baseEmbeds,
                    promptIDs: promptIDs,
                    audioTokenId: audioTokenId,
                    audioFeatures: audioFeatures
                )
            )
            let optOut = contiguous(
                Qwen3ASRPipeline.spliceAudioEmbeddings(
                    baseEmbeds: baseEmbeds,
                    promptIDs: promptIDs,
                    audioTokenId: audioTokenId,
                    audioFeatures: audioFeatures
                )
            )
            eval(refOut, optOut)
            let bitIdentical = refOut.asData(access: .copy).data == optOut.asData(access: .copy).data
            XCTAssertTrue(bitIdentical, "Splice parity mismatch for \(label)")

            // Warm-up
            for _ in 0..<5 {
                let a = Self.legacyStackedSplice(
                    baseEmbeds: baseEmbeds, promptIDs: promptIDs, audioTokenId: audioTokenId, audioFeatures: audioFeatures
                )
                let b = Qwen3ASRPipeline.spliceAudioEmbeddings(
                    baseEmbeds: baseEmbeds, promptIDs: promptIDs, audioTokenId: audioTokenId, audioFeatures: audioFeatures
                )
                eval(a, b)
            }

            let iterations = 25
            var legacyMs: [Double] = []
            var concatMs: [Double] = []
            for _ in 0..<iterations {
                let t0 = ContinuousClock.now
                let a = Self.legacyStackedSplice(
                    baseEmbeds: baseEmbeds, promptIDs: promptIDs, audioTokenId: audioTokenId, audioFeatures: audioFeatures
                )
                eval(a)
                legacyMs.append(t0.duration(to: .now).millisecondsDouble)

                let t1 = ContinuousClock.now
                let b = Qwen3ASRPipeline.spliceAudioEmbeddings(
                    baseEmbeds: baseEmbeds, promptIDs: promptIDs, audioTokenId: audioTokenId, audioFeatures: audioFeatures
                )
                eval(b)
                concatMs.append(t1.duration(to: .now).millisecondsDouble)
            }

            let legP50 = percentile(legacyMs, p: 0.5)
            let catP50 = percentile(concatMs, p: 0.5)
            spliceRows.append(
                SpliceBenchRow(
                    clipLabel: label,
                    seqLen: seqLen,
                    audioTokens: numAudio,
                    hiddenDim: hiddenDim,
                    dtype: "bfloat16",
                    bitIdentical: bitIdentical,
                    legacyStackedP50Ms: round3(legP50),
                    legacyStackedP95Ms: round3(percentile(legacyMs, p: 0.95)),
                    contiguousConcatP50Ms: round3(catP50),
                    contiguousConcatP95Ms: round3(percentile(concatMs, p: 0.95)),
                    speedupFactor: round2(catP50 > 0 ? legP50 / catP50 : 0)
                )
            )
        }

        // 2. End-to-end Qwen3-ASR 1.7B-8bit Metal GPU profiling
        let basePCM = try Self.loadPCM(Self.canonicalAudioURL)
        func slice(toSeconds seconds: Double) -> [Float] {
            let target = Int(seconds * 16_000)
            if target <= basePCM.count {
                return Array(basePCM[..<target])
            }
            var buf = basePCM
            buf.reserveCapacity(target)
            while buf.count < target {
                buf.append(contentsOf: basePCM)
            }
            return Array(buf[..<target])
        }

        let rssBefore = Self.residentMemoryMB()
        let loadStart = ContinuousClock.now
        let pipeline = try await Qwen3ASRPipeline.load(from: Self.checkpointDir)
        let coldLoadSeconds = loadStart.duration(to: .now).millisecondsDouble / 1000.0
        let rssAfter = Self.residentMemoryMB()

        // Warm-up 1s clip
        _ = try pipeline.transcribe(pcm: slice(toSeconds: 1.0), language: "English", maxNewTokens: 32)

        var clipRows: [ASRClipRow] = []
        for seconds in [2.0, 5.0, 15.0] {
            let pcm = slice(toSeconds: seconds)
            var latenciesMs: [Double] = []
            var lastResult: Qwen3ASRTranscription?
            var peakMB = 0.0
            for _ in 0..<5 {
                Memory.peakMemory = 0
                let t0 = ContinuousClock.now
                let out = try pipeline.transcribe(pcm: pcm, language: "English", maxNewTokens: 256)
                let elapsed = t0.duration(to: .now).millisecondsDouble
                latenciesMs.append(elapsed)
                peakMB = max(peakMB, Double(Memory.peakMemory) / 1_048_576.0)
                lastResult = out
            }
            let p50 = percentile(latenciesMs, p: 0.5)
            let p95 = percentile(latenciesMs, p: 0.95)
            let rtfx = p50 > 0 ? (seconds * 1000.0) / p50 : 0
            clipRows.append(
                ASRClipRow(
                    clipSeconds: seconds,
                    trials: 5,
                    audioTokens: lastResult?.numAudioTokens ?? 0,
                    generatedTokens: lastResult?.generatedTokens.count ?? 0,
                    p50Ms: round2(p50),
                    p95Ms: round2(p95),
                    rtfxP50: round2(rtfx),
                    peakMetalMemoryMB: round2(peakMB),
                    residentMemoryMB: round2(Self.residentMemoryMB()),
                    sampleText: lastResult?.text ?? ""
                )
            )
        }

        let rssPeak = Self.residentMemoryMB()
        let report = ASRProfileReport(
            card: "ENG-603",
            timestampISO8601: ISO8601DateFormatter().string(from: Date()),
            device: deviceDesc,
            coldLoadSeconds: round3(coldLoadSeconds),
            rssBeforeLoadMB: round2(rssBefore),
            rssAfterLoadMB: round2(rssAfter),
            rssPeakMB: round2(rssPeak),
            spliceMicrobench: spliceRows,
            qwen3ASR17BClips: clipRows
        )

        let outDir = URL(fileURLWithPath: "/Volumes/S1/yooz/benchmarks/v07-product-ane/ENG-603")
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(report).write(to: outDir.appendingPathComponent("qwen3asr-m4pro-profile.json"))

        for row in spliceRows {
            print(
                "[ENG-603 Splice] \(row.clipLabel) bitIdentical=\(row.bitIdentical) "
                    + "legacyP50=\(row.legacyStackedP50Ms)ms concatP50=\(row.contiguousConcatP50Ms)ms "
                    + "speedup=\(row.speedupFactor)x"
            )
        }
        for row in clipRows {
            print(
                "[ENG-603 Qwen3-ASR 1.7B] \(row.clipSeconds)s "
                    + "p50=\(row.p50Ms)ms p95=\(row.p95Ms)ms RTFx=\(row.rtfxP50)x "
                    + "peakMetal=\(row.peakMetalMemoryMB)MB rss=\(row.residentMemoryMB)MB"
            )
        }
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

    private func round2(_ v: Double) -> Double { (v * 100.0).rounded() / 100.0 }
    private func round3(_ v: Double) -> Double { (v * 1000.0).rounded() / 1000.0 }

    private static func loadPCM(_ url: URL) throws -> [Float] {
        let data = try Data(contentsOf: url)
        guard data.count > 44 else {
            throw NSError(domain: "test", code: 1, userInfo: [NSLocalizedDescriptionKey: "wav too short"])
        }
        var idx = 12
        while idx + 8 <= data.count {
            let chunkId = data.subdata(in: idx..<(idx + 4))
            let chunkSize = data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> UInt32 in
                raw.baseAddress!.advanced(by: idx + 4).loadUnaligned(as: UInt32.self)
            }
            if chunkId == "data".data(using: .ascii) {
                let payload = data.subdata(in: (idx + 8)..<(idx + 8 + Int(chunkSize)))
                let sampleCount = payload.count / MemoryLayout<Int16>.size
                var samples = [Float](repeating: 0.0, count: sampleCount)
                payload.withUnsafeBytes { raw in
                    let int16Buffer = raw.bindMemory(to: Int16.self)
                    for i in 0..<sampleCount {
                        samples[i] = Float(int16Buffer[i]) / Float(Int16.max)
                    }
                }
                return samples
            }
            idx += 8 + Int(chunkSize)
        }
        throw NSError(domain: "test", code: 1, userInfo: [NSLocalizedDescriptionKey: "no 'data' chunk"])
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

private extension Duration {
    var millisecondsDouble: Double {
        Double(components.seconds) * 1000.0
            + Double(components.attoseconds) / 1_000_000_000_000_000.0
    }
}
