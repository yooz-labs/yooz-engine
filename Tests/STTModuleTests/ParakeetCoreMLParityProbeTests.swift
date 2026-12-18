// ParakeetCoreMLParityProbeTests.swift
// STTModuleTests
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// Headless probe helpers for ENG-601a (Core ML Parakeet FastConformer export):
//   1. `testDumpMLXReferenceTensorsForParity`: gated behind `YOOZ_PARAKEET_PARITY_DUMP_DIR`.
//      Loads yooz-engine's shipped MLX BFloat16 `ParakeetModel` and dumps exact
//      `AudioPreprocessor` mel spectrograms and `ParakeetModel.encodeAudio` encoder
//      outputs for deterministic `<= 15s` clips across the 5s/10s/15s buckets.
//   2. `testVerifyCoreMLComputePlan`: gated behind `YOOZ_PARAKEET_COREML_MODEL`.
//      Loads `MLComputePlan` (macOS 15+, `.cpuAndNeuralEngine`) on the compiled
//      `.mlmodelc` bundle and asserts >= 85% NeuralEngine op coverage and 0 GPU ops.

import CoreML
import Foundation
import MLX
@testable import STTModule
import XCTest

final class ParakeetCoreMLParityProbeTests: XCTestCase {
    private static let buckets: [Int] = [504, 1008, 1512]
    private static let subsamplingFactor: Int = 8
    private static let hopLength: Int = 160

    // MARK: - Always-running structural math test

    func testBucketDimensionsMatchFastConformerSubsampling() {
        let expected: [(mel: Int, enc: Int)] = [
            (504, 63),
            (1008, 126),
            (1512, 189),
        ]
        for pair in expected {
            XCTAssertEqual(pair.mel % Self.subsamplingFactor, 0)
            XCTAssertEqual(Self.subsampledLength(pair.mel), pair.enc)
        }
        XCTAssertEqual(Self.selectBucket(forMelFrames: 388), 504)
        XCTAssertEqual(Self.selectBucket(forMelFrames: 504), 504)
        XCTAssertEqual(Self.selectBucket(forMelFrames: 513), 1008)
        XCTAssertEqual(Self.selectBucket(forMelFrames: 1008), 1008)
        XCTAssertEqual(Self.selectBucket(forMelFrames: 1104), 1512)
        XCTAssertEqual(Self.selectBucket(forMelFrames: 1512), 1512)
        XCTAssertNil(Self.selectBucket(forMelFrames: 1513))
    }

    // MARK: - Env-gated MLX BFloat16 reference tensor dumper

    func testDumpMLXReferenceTensorsForParity() throws {
        let env = ProcessInfo.processInfo.environment
        guard let dumpDir = env["YOOZ_PARAKEET_PARITY_DUMP_DIR"], !dumpDir.isEmpty else {
            throw XCTSkip("Set YOOZ_PARAKEET_PARITY_DUMP_DIR to dump MLX reference tensors")
        }

        let manifestPath = env["YOOZ_PARAKEET_MANIFEST"]
            ?? "/Volumes/S1/yooz/stt-test-data/context-bench-v1/manifest.jsonl"
        let clipCount = Int(env["YOOZ_PARAKEET_CLIPS"] ?? "") ?? 20
        guard let modelDir = env["YOOZ_PARAKEET_MODEL_DIR"] ?? Self.resolveCachedParakeetDir() else {
            XCTFail("Could not locate cached mlx-community/parakeet-tdt-0.6b-v3 snapshot")
            return
        }

        let outURL = URL(fileURLWithPath: dumpDir, isDirectory: true)
        try FileManager.default.createDirectory(at: outURL, withIntermediateDirectories: true)

        let selected = try Self.selectStratifiedClips(manifestPath: manifestPath, count: clipCount)
        XCTAssertEqual(selected.count, clipCount, "Expected \(clipCount) eligible clips <= 15s")

        let model = try ParakeetModel.fromDirectory(URL(fileURLWithPath: modelDir), dtype: .bfloat16)
        // Put MLXNN.BatchNorm into inference mode so it uses the checkpoint's trained
        // running_mean / running_var rather than mutating running stats per utterance.
        // Note: ParakeetModel.fromDirectory currently omits `train(false)` (tracked in #339).
        model.train(false)
        let preprocessor = AudioPreprocessor(config: model.config.preprocessor)

        // Warm up MLX Metal kernels before timing.
        _ = model.encodeAudio([Float](repeating: 0, count: 16_000))

        var clipRecords: [ReferenceClipRecord] = []
        clipRecords.reserveCapacity(selected.count)

        for clip in selected {
            let pcm = try Self.loadWAV16kMono(path: clip.audioPath)
            let mel = preprocessor.logMelSpectrogram(pcm)
            eval(mel)

            let t0 = ContinuousClock.now
            let (features, totalFrames) = model.encodeAudio(pcm)
            let encodeMs = Self.elapsedMs(since: t0)

            let melFrames = mel.dim(1)
            let featIn = mel.dim(2)
            let dModel = features.dim(2)
            XCTAssertEqual(totalFrames, Self.subsampledLength(melFrames))

            let melFloat = mel.asType(.float32).asArray(Float.self)
            let encSlice = features[0, 0..<totalFrames, 0...].asType(.float32)
            eval(encSlice)
            let encFloat = encSlice.asArray(Float.self)

            let safeID = clip.utteranceID.replacingOccurrences(of: "/", with: "_")
            let melFile = "\(safeID).mel.f32"
            let encFile = "\(safeID).enc.f32"

            try Self.writeFloat32Array(melFloat, to: outURL.appendingPathComponent(melFile))
            try Self.writeFloat32Array(encFloat, to: outURL.appendingPathComponent(encFile))

            clipRecords.append(
                ReferenceClipRecord(
                    utterance_id: clip.utteranceID,
                    audio_path: clip.audioPath,
                    language: clip.language,
                    duration_seconds: clip.durationSeconds,
                    sample_count: pcm.count,
                    mel_frames: melFrames,
                    feat_in: featIn,
                    bucket_mel_frames: clip.bucketMelFrames,
                    encoder_frames: totalFrames,
                    d_model: dModel,
                    mlx_encode_ms: encodeMs,
                    mel_file: melFile,
                    enc_file: encFile
                )
            )
        }

        let manifestOut = ReferenceManifest(
            reference_source: "swift_mlx_bfloat16",
            model_dir: modelDir,
            dtype: "bfloat16",
            clip_count: clipRecords.count,
            clips: clipRecords
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(manifestOut)
        try data.write(to: outURL.appendingPathComponent("reference_manifest.json"))
    }

    // MARK: - Env-gated macOS 15 MLComputePlan verifier

    func testVerifyCoreMLComputePlan() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let modelPath = env["YOOZ_PARAKEET_COREML_MODEL"], !modelPath.isEmpty else {
            throw XCTSkip("Set YOOZ_PARAKEET_COREML_MODEL to inspect MLComputePlan")
        }
        guard #available(macOS 15.0, *) else {
            throw XCTSkip("MLComputePlan requires macOS 15.0+")
        }

        let modelURL = URL(fileURLWithPath: modelPath)
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine

        let plan = try await MLComputePlan.load(contentsOf: modelURL, configuration: config)
        guard case .program(let program) = plan.modelStructure else {
            XCTFail("Expected MLProgram model structure for \(modelPath)")
            return
        }
        guard let mainFn = program.functions["main"] else {
            XCTFail("MLProgram missing 'main' function")
            return
        }

        var neuralEngineOps = 0
        var cpuOps = 0
        var gpuOps = 0
        var unknownOps = 0
        var constOps = 0
        var cpuOpBreakdown: [String: Int] = [:]
        var neuralEngineOpBreakdown: [String: Int] = [:]

        for op in mainFn.block.operations {
            let name = op.operatorName
            if name == "const" || name.contains("constexpr_") {
                constOps += 1
                continue
            }
            guard let usage = plan.deviceUsage(for: op) else {
                unknownOps += 1
                continue
            }
            switch usage.preferred {
            case .neuralEngine:
                neuralEngineOps += 1
                neuralEngineOpBreakdown[name, default: 0] += 1
            case .cpu:
                cpuOps += 1
                cpuOpBreakdown[name, default: 0] += 1
            case .gpu:
                gpuOps += 1
            @unknown default:
                unknownOps += 1
            }
        }

        let computeOps = neuralEngineOps + cpuOps + gpuOps + unknownOps
        let neuralEngineFraction = computeOps > 0 ? Double(neuralEngineOps) / Double(computeOps) : 0.0

        if let outPath = env["YOOZ_PARAKEET_COMPUTE_PLAN_OUT"], !outPath.isEmpty {
            let summary = ComputePlanSummary(
                model_path: modelPath,
                compute_units: "cpuAndNeuralEngine",
                total_ops_including_const: computeOps + constOps,
                const_ops: constOps,
                compute_ops: computeOps,
                neural_engine_ops: neuralEngineOps,
                cpu_ops: cpuOps,
                gpu_ops: gpuOps,
                unknown_ops: unknownOps,
                neural_engine_fraction: neuralEngineFraction,
                cpu_op_breakdown: cpuOpBreakdown,
                neural_engine_op_breakdown: neuralEngineOpBreakdown
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let data = try encoder.encode(summary)
            try data.write(to: URL(fileURLWithPath: outPath))
        }

        XCTAssertEqual(gpuOps, 0, "Expected 0 GPU ops under .cpuAndNeuralEngine")
        XCTAssertGreaterThanOrEqual(
            neuralEngineFraction,
            0.85,
            String(
                format: "Expected >= 85%% NeuralEngine ops, got %.2f%% (%d/%d)",
                neuralEngineFraction * 100,
                neuralEngineOps,
                computeOps
            )
        )
    }

    // MARK: - Helpers

    private static func subsampledLength(_ melFrames: Int) -> Int {
        var len = melFrames
        for _ in 0..<3 {
            len = (len - 1) / 2 + 1
        }
        return len
    }

    private static func selectBucket(forMelFrames frames: Int) -> Int? {
        buckets.first { frames <= $0 }
    }

    private static func elapsedMs(since start: ContinuousClock.Instant) -> Double {
        let elapsed = ContinuousClock.now - start
        return Double(elapsed.components.seconds) * 1000.0
            + Double(elapsed.components.attoseconds) / 1e15
    }

    private static func resolveCachedParakeetDir() -> String? {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        let snapshotsRoot = "\(home)/.cache/huggingface/hub/models--mlx-community--parakeet-tdt-0.6b-v3/snapshots"
        guard let entries = try? FileManager.default.contentsOfDirectory(atPath: snapshotsRoot) else {
            return nil
        }
        for entry in entries.sorted().reversed() {
            let candidate = "\(snapshotsRoot)/\(entry)"
            let weights = "\(candidate)/model.safetensors"
            let config = "\(candidate)/config.json"
            if FileManager.default.fileExists(atPath: weights),
               FileManager.default.fileExists(atPath: config) {
                return candidate
            }
        }
        return nil
    }

    private struct ManifestRow: Decodable {
        let utterance_id: String
        let audio_path: String
        let language: String?
        let duration_seconds: Double?
        let is_empty_audio: Bool?
    }

    private struct SelectedClip {
        let utteranceID: String
        let audioPath: String
        let language: String
        let durationSeconds: Double
        let melFrames: Int
        let bucketMelFrames: Int
    }

    private struct ReferenceClipRecord: Encodable {
        let utterance_id: String
        let audio_path: String
        let language: String
        let duration_seconds: Double
        let sample_count: Int
        let mel_frames: Int
        let feat_in: Int
        let bucket_mel_frames: Int
        let encoder_frames: Int
        let d_model: Int
        let mlx_encode_ms: Double
        let mel_file: String
        let enc_file: String
    }

    private struct ReferenceManifest: Encodable {
        let reference_source: String
        let model_dir: String
        let dtype: String
        let clip_count: Int
        let clips: [ReferenceClipRecord]
    }

    private struct ComputePlanSummary: Encodable {
        let model_path: String
        let compute_units: String
        let total_ops_including_const: Int
        let const_ops: Int
        let compute_ops: Int
        let neural_engine_ops: Int
        let cpu_ops: Int
        let gpu_ops: Int
        let unknown_ops: Int
        let neural_engine_fraction: Double
        let cpu_op_breakdown: [String: Int]
        let neural_engine_op_breakdown: [String: Int]
    }

    private static func selectStratifiedClips(manifestPath: String, count: Int) throws -> [SelectedClip] {
        let raw = try String(contentsOfFile: manifestPath, encoding: .utf8)
        let decoder = JSONDecoder()

        var bucket504: [SelectedClip] = []
        var bucket1008: [SelectedClip] = []
        var bucket1512: [SelectedClip] = []

        for line in raw.split(separator: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            guard let data = trimmed.data(using: .utf8),
                  let row = try? decoder.decode(ManifestRow.self, from: data) else {
                continue
            }
            if row.is_empty_audio == true { continue }
            guard FileManager.default.fileExists(atPath: row.audio_path) else { continue }
            guard let sampleCount = try? wavSampleCount(path: row.audio_path) else { continue }
            let melFrames = 1 + sampleCount / hopLength
            guard melFrames >= 16, let bucket = selectBucket(forMelFrames: melFrames) else { continue }

            let clip = SelectedClip(
                utteranceID: row.utterance_id,
                audioPath: row.audio_path,
                language: row.language ?? "en",
                durationSeconds: row.duration_seconds ?? (Double(sampleCount) / 16_000.0),
                melFrames: melFrames,
                bucketMelFrames: bucket
            )
            switch bucket {
            case 504: bucket504.append(clip)
            case 1008: bucket1008.append(clip)
            default: bucket1512.append(clip)
            }
        }

        let q504 = (count + 2) / 3
        let q1008 = (count + 1) / 3
        let q1512 = count - q504 - q1008

        var picked: [SelectedClip] = []
        picked.append(contentsOf: bucket504.prefix(q504))
        picked.append(contentsOf: bucket1008.prefix(q1008))
        picked.append(contentsOf: bucket1512.prefix(q1512))

        if picked.count < count {
            let used = Set(picked.map(\.utteranceID))
            for pool in [bucket504, bucket1008, bucket1512] {
                for clip in pool where !used.contains(clip.utteranceID) && picked.count < count {
                    picked.append(clip)
                }
            }
        }
        return Array(picked.prefix(count))
    }

    private static func wavSampleCount(path: String) throws -> Int {
        let data = try Data(contentsOf: URL(fileURLWithPath: path), options: .mappedIfSafe)
        guard data.count >= 44 else { return 0 }
        var offset = 12
        var bitsPerSample = 16
        var numChannels = 1
        while offset + 8 <= data.count {
            let chunkID = String(data: data[offset..<(offset + 4)], encoding: .ascii) ?? ""
            let chunkSize = Int(readUInt32LE(data, at: offset + 4))
            let bodyStart = offset + 8
            if chunkID == "fmt ", bodyStart + 16 <= data.count {
                numChannels = Int(readUInt16LE(data, at: bodyStart + 2))
                bitsPerSample = Int(readUInt16LE(data, at: bodyStart + 14))
            } else if chunkID == "data" {
                let bytesPerFrame = max(1, (bitsPerSample / 8) * max(1, numChannels))
                return min(chunkSize, data.count - bodyStart) / bytesPerFrame
            }
            offset = bodyStart + chunkSize + (chunkSize % 2)
        }
        return 0
    }

    private static func loadWAV16kMono(path: String) throws -> [Float] {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        guard data.count >= 44 else {
            throw NSError(domain: "ParakeetCoreMLParityProbe", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "WAV file too short: \(path)",
            ])
        }
        var offset = 12
        var audioFormat: UInt16 = 1
        var numChannels: UInt16 = 1
        var bitsPerSample: UInt16 = 16

        while offset + 8 <= data.count {
            let chunkID = String(data: data[offset..<(offset + 4)], encoding: .ascii) ?? ""
            let chunkSize = Int(readUInt32LE(data, at: offset + 4))
            let bodyStart = offset + 8
            if chunkID == "fmt ", bodyStart + 16 <= data.count {
                audioFormat = readUInt16LE(data, at: bodyStart)
                numChannels = readUInt16LE(data, at: bodyStart + 2)
                bitsPerSample = readUInt16LE(data, at: bodyStart + 14)
            } else if chunkID == "data" {
                let payloadEnd = min(data.count, bodyStart + chunkSize)
                let ch = max(1, Int(numChannels))
                if audioFormat == 1, bitsPerSample == 16 {
                    let totalSamples = (payloadEnd - bodyStart) / 2
                    let frames = totalSamples / ch
                    var out = [Float](repeating: 0, count: frames)
                    data.withUnsafeBytes { rawBuf in
                        for f in 0..<frames {
                            let sampleOffset = bodyStart + (f * ch * 2)
                            let raw = rawBuf.loadUnaligned(fromByteOffset: sampleOffset, as: Int16.self)
                            out[f] = Float(Int16(littleEndian: raw)) / 32768.0
                        }
                    }
                    return out
                } else if audioFormat == 3, bitsPerSample == 32 {
                    let totalSamples = (payloadEnd - bodyStart) / 4
                    let frames = totalSamples / ch
                    var out = [Float](repeating: 0, count: frames)
                    data.withUnsafeBytes { rawBuf in
                        for f in 0..<frames {
                            let sampleOffset = bodyStart + (f * ch * 4)
                            let raw = rawBuf.loadUnaligned(fromByteOffset: sampleOffset, as: UInt32.self)
                            out[f] = Float(bitPattern: UInt32(littleEndian: raw))
                        }
                    }
                    return out
                }
            }
            offset = bodyStart + chunkSize + (chunkSize % 2)
        }
        throw NSError(domain: "ParakeetCoreMLParityProbe", code: 2, userInfo: [
            NSLocalizedDescriptionKey: "Unsupported WAV format in \(path)",
        ])
    }

    private static func readUInt16LE(_ data: Data, at offset: Int) -> UInt16 {
        UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8)
    }

    private static func readUInt32LE(_ data: Data, at offset: Int) -> UInt32 {
        UInt32(data[offset])
            | (UInt32(data[offset + 1]) << 8)
            | (UInt32(data[offset + 2]) << 16)
            | (UInt32(data[offset + 3]) << 24)
    }

    private static func writeFloat32Array(_ values: [Float], to url: URL) throws {
        let data = values.withUnsafeBufferPointer { Data(buffer: $0) }
        try data.write(to: url)
    }
}
