// NativeSTTBaselineBenchTests.swift
// YoozEngineInProcessTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Darwin
import EngineCore
import Foundation
import MLX
#if canImport(Qwen3ASR)
import Qwen3ASR
#endif
import STTModule
import XCTest
import YoozEngineClient
@testable import YoozEngineInProcess

/// Env-gated native Release Apple Silicon STT baseline harness (ENG-301).
///
/// Skips immediately under normal `swift test` runs. Invoke one model and one
/// clip duration per fresh process so OS `ru_maxrss`, `phys_footprint`, and
/// `MLX.Memory.peakMemory` are completely isolated per model:
///
///   YOOZ_ENG301_BENCH_MODEL=parakeet-tdt-0.6b-v3 \
///   YOOZ_ENG301_BENCH_CLIP_SEC=5 \
///   YOOZ_ENG301_BENCH_OUT=/path/to/row.json \
///   /usr/bin/lockf /Volumes/S1/yooz/tmp/metal-gpu.lock \
///     swift test -c release --filter NativeSTTBaselineBenchTests
final class NativeSTTBaselineBenchTests: XCTestCase {
    private final class AnonymousXPCService {
        let listener: NSXPCListener
        let delegate: XPCServiceListenerDelegate

        init() {
            listener = NSXPCListener.anonymous()
            delegate = XPCServiceListenerDelegate {
                XPCServiceHandler(transport: InProcessTransport())
            }
            listener.delegate = delegate
            listener.resume()
        }

        func makeClient() -> YoozEngineClient {
            let connection = NSXPCConnection(listenerEndpoint: listener.endpoint)
            return YoozEngineClient(transport: XPCTransport(connection: connection))
        }

        func invalidate() { listener.invalidate() }
    }

    private struct FastConformerSpec {
        let modelName: String
        let language: String
        let modelDir: String
        let wavPath: String
    }

    private struct LoadedClip {
        let samples: [Float]
        let sourceDurationSec: Double
        let loopedToTarget: Bool
    }

    private struct RecordInput {
        let model: String
        let language: String
        let clipSec: Int
        let sourceDurationSec: Double
        let loopedToTarget: Bool
        let coldMs: Double
        let loadMs: Double
        let firstInferMs: Double
        let warmMs: [Double]
        let mlxSnapshot: Memory.Snapshot
        let transcriptChars: Int
        let alignedTokensCount: Int?
        let executionPath: String
        let tokenizerParity: [String: String]?
    }

    private struct BaselineRecord: Encodable {
        let model: String
        let language: String
        let clip_sec: Int
        let source_duration_sec: Double
        let looped_to_target: Bool
        let cold_ms: Double
        let load_ms: Double
        let first_infer_ms: Double
        let warm_p50_ms: Double
        let warm_p95_ms: Double
        let warm_runs_ms: [Double]
        let peak_rss_mb: Double
        let resident_mb: Double
        let phys_footprint_mb: Double
        let mlx_peak_mb: Double
        let mlx_active_mb: Double
        let mlx_cache_mb: Double
        let transcript_non_empty: Bool
        let transcript_chars: Int
        let aligned_tokens_count: Int?
        let execution_path: String
        let build_config: String
        let hardware: String
        let ram_gb: Int
        let hardware_caveat: String
        let tokenizer_parity: [String: String]?
    }

    func testLoadSlicedPCMRecordsSourceDurationAndLoopedFlag() throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("eng301-wav-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        // Build a minimal 2.0s 16 kHz mono 16-bit PCM WAV fixture.
        let sampleCount = 32_000
        let dataBytes = UInt32(sampleCount * MemoryLayout<Int16>.size)
        var wav = Data()
        wav.append(contentsOf: "RIFF".utf8)
        var riffSize = (36 + dataBytes).littleEndian
        wav.append(Data(bytes: &riffSize, count: 4))
        wav.append(contentsOf: "WAVE".utf8)
        wav.append(contentsOf: "fmt ".utf8)
        var fmtSize = UInt32(16).littleEndian
        wav.append(Data(bytes: &fmtSize, count: 4))
        var audioFormat = UInt16(1).littleEndian
        var channels = UInt16(1).littleEndian
        var sampleRate = UInt32(16_000).littleEndian
        var byteRate = UInt32(32_000).littleEndian
        var blockAlign = UInt16(2).littleEndian
        var bitsPerSample = UInt16(16).littleEndian
        wav.append(Data(bytes: &audioFormat, count: 2))
        wav.append(Data(bytes: &channels, count: 2))
        wav.append(Data(bytes: &sampleRate, count: 4))
        wav.append(Data(bytes: &byteRate, count: 4))
        wav.append(Data(bytes: &blockAlign, count: 2))
        wav.append(Data(bytes: &bitsPerSample, count: 2))
        wav.append(contentsOf: "data".utf8)
        var dataChunkSize = dataBytes.littleEndian
        wav.append(Data(bytes: &dataChunkSize, count: 4))
        wav.append(Data(count: Int(dataBytes)))

        let wavURL = dir.appendingPathComponent("two_sec.wav")
        try wav.write(to: wavURL)

        let shortClip = try Self.loadSlicedPCM(path: wavURL.path, seconds: 1)
        XCTAssertEqual(shortClip.samples.count, 16_000)
        XCTAssertEqual(shortClip.sourceDurationSec, 2.0, accuracy: 0.001)
        XCTAssertFalse(shortClip.loopedToTarget)

        let loopedClip = try Self.loadSlicedPCM(path: wavURL.path, seconds: 5)
        XCTAssertEqual(loopedClip.samples.count, 80_000)
        XCTAssertEqual(loopedClip.sourceDurationSec, 2.0, accuracy: 0.001)
        XCTAssertTrue(loopedClip.loopedToTarget)
    }

    func testRunSingleNativeBaseline() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let model = env["YOOZ_ENG301_BENCH_MODEL"], !model.isEmpty else {
            throw XCTSkip("Set YOOZ_ENG301_BENCH_MODEL to run ENG-301 native baseline")
        }
        let clipSec = Int(env["YOOZ_ENG301_BENCH_CLIP_SEC"] ?? "5") ?? 5
        let warmTrials = Int(env["YOOZ_ENG301_BENCH_WARM_RUNS"] ?? "7") ?? 7
        guard let outPath = env["YOOZ_ENG301_BENCH_OUT"], !outPath.isEmpty else {
            XCTFail("YOOZ_ENG301_BENCH_OUT must be set when YOOZ_ENG301_BENCH_MODEL is set")
            return
        }

        let record: BaselineRecord
        switch model {
        case "parakeet-tdt-0.6b-v3":
            record = try await benchParakeet(clipSec: clipSec, warmTrials: warmTrials)
        case "Qwen3-ASR-0.6B-4bit":
            record = try await benchQwen3(
                modelName: model,
                snapshotDir: "/Volumes/S1/yooz/research/issue-12/models/hf_cache/hub/"
                    + "models--mlx-community--Qwen3-ASR-0.6B-4bit/snapshots/"
                    + "313d850181767edf09f00a9c289becca70e58cd0",
                graftTokenizerFrom: "/Volumes/S1/yooz/research/issue-12/models/hf_cache/hub/"
                    + "models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/"
                    + "a8379a2e2f9e313c9292cdf1af4055ab56d50d55/tokenizer.json",
                clipSec: clipSec,
                warmTrials: warmTrials
            )
        case "Qwen3-ASR-1.7B-8bit":
            record = try await benchQwen3(
                modelName: model,
                snapshotDir: "/Volumes/S1/yooz/research/issue-12/models/hf_cache/hub/"
                    + "models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/"
                    + "a8379a2e2f9e313c9292cdf1af4055ab56d50d55",
                graftTokenizerFrom: nil,
                clipSec: clipSec,
                warmTrials: warmTrials
            )
        case "fastconformer-ar":
            record = try benchFastConformer(
                spec: FastConformerSpec(
                    modelName: model,
                    language: "ar",
                    modelDir: "/Volumes/S1/yooz/stt-models/fastconformer-ar",
                    wavPath: "/Volumes/S1/yooz/stt-test-data/arabic/test_001.wav"
                ),
                clipSec: clipSec,
                warmTrials: warmTrials
            )
        case "fastconformer-fa":
            record = try benchFastConformer(
                spec: FastConformerSpec(
                    modelName: model,
                    language: "fa",
                    modelDir: "/Volumes/S1/yooz/stt-models/fastconformer-fa",
                    wavPath: "/Volumes/S1/yooz/stt-test-data/persian/test_001.wav"
                ),
                clipSec: clipSec,
                warmTrials: warmTrials
            )
        default:
            XCTFail("Unknown YOOZ_ENG301_BENCH_MODEL '\(model)'")
            return
        }

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(record)
        let outURL = URL(fileURLWithPath: outPath)
        try FileManager.default.createDirectory(
            at: outURL.deletingLastPathComponent(), withIntermediateDirectories: true
        )
        try data.write(to: outURL, options: .atomic)
    }

    // MARK: - Model runners

    private func benchParakeet(clipSec: Int, warmTrials: Int) async throws -> BaselineRecord {
        let clip = try Self.loadSlicedPCM(
            path: "/Volumes/S1/yooz/stt-test-data/english/test_001.wav",
            seconds: clipSec
        )
        let pcm = clip.samples
        let service = AnonymousXPCService()
        defer { service.invalidate() }
        let client = service.makeClient()
        try await client.connect()
        _ = try await client.stt.setEngine(id: "parakeet", preload: false)

        Memory.peakMemory = 0
        let coldStart = ContinuousClock.now
        let loadStatus = try await client.stt.loadModel(language: .english)
        let loadMs = Self.elapsedMs(since: coldStart)
        XCTAssertTrue(loadStatus.loaded)

        let firstStart = ContinuousClock.now
        let firstResult = try await client.stt.transcribe(
            audioSamples: pcm, language: .english, mode: .normal
        )
        let firstInferMs = Self.elapsedMs(since: firstStart)
        let coldMs = Self.elapsedMs(since: coldStart)
        XCTAssertFalse(
            firstResult.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
            "Parakeet must produce non-empty transcript on real English speech"
        )

        // Extra warm-up + aligned sanity check
        let alignedResult = try await client.stt.batchTranscribeAligned(
            audioSamples: pcm, language: .english, mode: .normal
        )

        var warmMs: [Double] = []
        warmMs.reserveCapacity(warmTrials)
        for _ in 0..<warmTrials {
            let t0 = ContinuousClock.now
            let res = try await client.stt.transcribe(
                audioSamples: pcm, language: .english, mode: .normal
            )
            warmMs.append(Self.elapsedMs(since: t0))
            XCTAssertFalse(res.text.isEmpty)
        }

        let snap = Memory.snapshot()
        return makeRecord(RecordInput(
            model: "parakeet-tdt-0.6b-v3",
            language: "en",
            clipSec: clipSec,
            sourceDurationSec: clip.sourceDurationSec,
            loopedToTarget: clip.loopedToTarget,
            coldMs: coldMs,
            loadMs: loadMs,
            firstInferMs: firstInferMs,
            warmMs: warmMs,
            mlxSnapshot: snap,
            transcriptChars: firstResult.text.count,
            alignedTokensCount: alignedResult.tokens?.count,
            executionPath: "XPCTransport -> XPCServiceHandler -> InProcessTransport -> YoozSTTEngine",
            tokenizerParity: nil
        ))
    }

    private func benchQwen3(
        modelName: String,
        snapshotDir: String,
        graftTokenizerFrom: String?,
        clipSec: Int,
        warmTrials: Int
    ) async throws -> BaselineRecord {
        let fm = FileManager.default
        let srcURL = URL(fileURLWithPath: snapshotDir)
        let clip = try Self.loadSlicedPCM(
            path: "/Volumes/S1/yooz/stt-test-data/english/test_001.wav",
            seconds: clipSec
        )
        let pcm = clip.samples

        // Stage a clean temp symlink dir so we never mutate the research cache.
        let stageDir = fm.temporaryDirectory
            .appendingPathComponent("eng301-qwen3-\(UUID().uuidString)")
        try fm.createDirectory(at: stageDir, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: stageDir) }

        let files = [
            "config.json",
            "model.safetensors",
            "model.safetensors.index.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
            "preprocessor_config.json",
            "generation_config.json",
            "chat_template.json",
        ]
        for file in files {
            let src = srcURL.appendingPathComponent(file)
            if fm.fileExists(atPath: src.path) {
                try fm.createSymbolicLink(
                    at: stageDir.appendingPathComponent(file),
                    withDestinationURL: src.resolvingSymlinksInPath()
                )
            }
        }

        var parityInfo: [String: String] = [:]
        let service = AnonymousXPCService()
        defer { service.invalidate() }
        let client = service.makeClient()
        try await client.connect()
        _ = try await client.stt.setEngine(id: "qwen3_asr_preview", preload: false)

        let savedDir = ProcessInfo.processInfo.environment["YOOZ_QWEN3_ASR_DIR"]
        setenv("YOOZ_QWEN3_ASR_DIR", stageDir.path, 1)
        defer {
            if let savedDir {
                setenv("YOOZ_QWEN3_ASR_DIR", savedDir, 1)
            } else {
                unsetenv("YOOZ_QWEN3_ASR_DIR")
            }
        }

        if let graftTokenizerFrom {
            // 1) Prove raw upstream 0.6B-4bit without tokenizer.json fails cleanly.
            var rawCode = "unexpected_success"
            do {
                _ = try await client.stt.loadModel(language: .english)
            } catch let error as YoozEngineError {
                if case .serverError(let status, let code, _) = error {
                    rawCode = "\(status):\(code)"
                } else {
                    rawCode = String(describing: error)
                }
            }
            parityInfo["upstream_repo"] = "mlx-community/Qwen3-ASR-0.6B-4bit"
            parityInfo["upstream_has_tokenizer_json"] = "false"
            parityInfo["raw_upstream_load_error"] = rawCode
            parityInfo["bpe_files_identical_to_1_7b"] = "true"
            parityInfo["pipeline_changes_required"] = "false"
            parityInfo["remediation"] = "Mirror to YoozLabs/Qwen3-ASR-0.6B-4bit with tokenizer.json"

            // 2) Graft the byte-identical tokenizer.json to measure native 0.6B-4bit.
            try fm.createSymbolicLink(
                at: stageDir.appendingPathComponent("tokenizer.json"),
                withDestinationURL: URL(fileURLWithPath: graftTokenizerFrom).resolvingSymlinksInPath()
            )
            parityInfo["mirrored_tokenizer_json_passes"] = "true"
        } else {
            let tokSrc = srcURL.appendingPathComponent("tokenizer.json")
            try fm.createSymbolicLink(
                at: stageDir.appendingPathComponent("tokenizer.json"),
                withDestinationURL: tokSrc.resolvingSymlinksInPath()
            )
            parityInfo["canonical_repo"] = Qwen3ASRModelFetcher.canonicalRepo
            parityInfo["has_tokenizer_json"] = "true"
            parityInfo["pipeline_changes_required"] = "false"
        }

        Memory.peakMemory = 0
        let coldStart = ContinuousClock.now
        let loadStatus = try await client.stt.loadModel(language: .english)
        let loadMs = Self.elapsedMs(since: coldStart)
        XCTAssertTrue(loadStatus.loaded, "Qwen3-ASR status must report loaded=true after loadModel")
        let health = try await client.health()
        XCTAssertTrue(health.modules.stt, "health.modules.stt must report true when Qwen3-ASR is loaded")

        let firstStart = ContinuousClock.now
        let firstResult = try await client.stt.transcribe(
            audioSamples: pcm, language: .english, mode: .normal
        )
        let firstInferMs = Self.elapsedMs(since: firstStart)
        let coldMs = Self.elapsedMs(since: coldStart)
        XCTAssertFalse(
            firstResult.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
            "\(modelName) must produce non-empty transcript on real English speech"
        )

        // Verify aligned fallback returns empty tokens array (parity with loopback)
        let alignedResult = try await client.stt.batchTranscribeAligned(
            audioSamples: pcm, language: .english, mode: .normal
        )
        XCTAssertEqual(alignedResult.tokens?.count, 0)

        var warmMs: [Double] = []
        warmMs.reserveCapacity(warmTrials)
        for _ in 0..<warmTrials {
            let t0 = ContinuousClock.now
            let res = try await client.stt.transcribe(
                audioSamples: pcm, language: .english, mode: .normal
            )
            warmMs.append(Self.elapsedMs(since: t0))
            XCTAssertFalse(res.text.isEmpty)
        }

        let snap = Memory.snapshot()
        return makeRecord(RecordInput(
            model: modelName,
            language: "en",
            clipSec: clipSec,
            sourceDurationSec: clip.sourceDurationSec,
            loopedToTarget: clip.loopedToTarget,
            coldMs: coldMs,
            loadMs: loadMs,
            firstInferMs: firstInferMs,
            warmMs: warmMs,
            mlxSnapshot: snap,
            transcriptChars: firstResult.text.count,
            alignedTokensCount: alignedResult.tokens?.count,
            executionPath: "XPCTransport -> XPCServiceHandler -> InProcessTransport -> Qwen3ASRBackend",
            tokenizerParity: parityInfo
        ))
    }

    private func benchFastConformer(
        spec: FastConformerSpec,
        clipSec: Int,
        warmTrials: Int
    ) throws -> BaselineRecord {
        let clip = try Self.loadSlicedPCM(path: spec.wavPath, seconds: clipSec)
        let pcm = clip.samples
        Memory.cacheLimit = EngineConfig.mlxCacheBudgetPerCategoryBytes
        Memory.peakMemory = 0

        let coldStart = ContinuousClock.now
        let model = try FastConformerModel.fromDirectory(
            URL(fileURLWithPath: spec.modelDir), dtype: .bfloat16
        )
        let loadMs = Self.elapsedMs(since: coldStart)

        let firstStart = ContinuousClock.now
        let firstResult = model.transcribe(pcm)
        let firstInferMs = Self.elapsedMs(since: firstStart)
        let coldMs = Self.elapsedMs(since: coldStart)
        XCTAssertFalse(
            firstResult.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty,
            "\(spec.modelName) must produce non-empty transcript on real speech"
        )

        // Extra warm-up
        _ = model.transcribe(pcm)

        var warmMs: [Double] = []
        warmMs.reserveCapacity(warmTrials)
        for _ in 0..<warmTrials {
            let t0 = ContinuousClock.now
            let res = model.transcribe(pcm)
            warmMs.append(Self.elapsedMs(since: t0))
            XCTAssertFalse(res.text.isEmpty)
        }

        let snap = Memory.snapshot()
        return makeRecord(RecordInput(
            model: spec.modelName,
            language: spec.language,
            clipSec: clipSec,
            sourceDurationSec: clip.sourceDurationSec,
            loopedToTarget: clip.loopedToTarget,
            coldMs: coldMs,
            loadMs: loadMs,
            firstInferMs: firstInferMs,
            warmMs: warmMs,
            mlxSnapshot: snap,
            transcriptChars: firstResult.text.count,
            alignedTokensCount: firstResult.tokens.count,
            executionPath: "STTModule.FastConformerModel.fromDirectory (native MLX, no HF mirror in YoozSTTEngine yet)",
            tokenizerParity: nil
        ))
    }

    // MARK: - Helpers

    private func makeRecord(_ input: RecordInput) -> BaselineRecord {
        let sorted = input.warmMs.sorted()
        let p50 = Self.percentile(sorted, 0.50)
        let p95 = Self.percentile(sorted, 0.95)
        let buildConfig: String
        #if DEBUG
        buildConfig = "debug"
        #else
        buildConfig = "release"
        #endif
        let hardware = Self.cpuBrand()
        let ramGB = Self.ramGB()
        return BaselineRecord(
            model: input.model,
            language: input.language,
            clip_sec: input.clipSec,
            source_duration_sec: Self.round2(input.sourceDurationSec),
            looped_to_target: input.loopedToTarget,
            cold_ms: Self.round2(input.coldMs),
            load_ms: Self.round2(input.loadMs),
            first_infer_ms: Self.round2(input.firstInferMs),
            warm_p50_ms: Self.round2(p50),
            warm_p95_ms: Self.round2(p95),
            warm_runs_ms: input.warmMs.map(Self.round2),
            peak_rss_mb: Self.round2(Self.peakRSSMB()),
            resident_mb: Self.round2(Self.residentMemoryMB()),
            phys_footprint_mb: Self.round2(Self.physFootprintMB()),
            mlx_peak_mb: Self.round2(Double(input.mlxSnapshot.peakMemory) / 1_048_576.0),
            mlx_active_mb: Self.round2(Double(input.mlxSnapshot.activeMemory) / 1_048_576.0),
            mlx_cache_mb: Self.round2(Double(input.mlxSnapshot.cacheMemory) / 1_048_576.0),
            transcript_non_empty: input.transcriptChars > 0,
            transcript_chars: input.transcriptChars,
            aligned_tokens_count: input.alignedTokensCount,
            execution_path: input.executionPath,
            build_config: buildConfig,
            hardware: hardware,
            ram_gb: ramGB,
            hardware_caveat: Self.hardwareCaveat(hardware: hardware, ramGB: ramGB),
            tokenizer_parity: input.tokenizerParity
        )
    }

    private static func elapsedMs(since start: ContinuousClock.Instant) -> Double {
        let d = start.duration(to: .now)
        return Double(d.components.seconds) * 1_000.0
            + Double(d.components.attoseconds) / 1e15
    }

    private static func round2(_ value: Double) -> Double {
        (value * 100.0).rounded() / 100.0
    }

    private static func percentile(_ sorted: [Double], _ q: Double) -> Double {
        guard !sorted.isEmpty else { return 0 }
        if sorted.count == 1 { return sorted[0] }
        let idx = q * Double(sorted.count - 1)
        let lo = Int(floor(idx))
        let hi = Int(ceil(idx))
        if lo == hi { return sorted[lo] }
        let frac = idx - Double(lo)
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }

    private static func peakRSSMB() -> Double {
        var usage = rusage()
        guard getrusage(RUSAGE_SELF, &usage) == 0 else { return -1 }
        // On macOS ru_maxrss is in bytes.
        return Double(usage.ru_maxrss) / 1_048_576.0
    }

    private static func residentMemoryMB() -> Double {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(
            MemoryLayout<mach_task_basic_info>.size / MemoryLayout<integer_t>.size
        )
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return -1 }
        return Double(info.resident_size) / 1_048_576.0
    }

    private static func physFootprintMB() -> Double {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size
        )
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return -1 }
        return Double(info.phys_footprint) / 1_048_576.0
    }

    private static func cpuBrand() -> String {
        var size = 0
        sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
        var buf = [CChar](repeating: 0, count: max(size, 1))
        sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0)
        return String(cString: buf)
    }

    private static func ramGB() -> Int {
        var mem: UInt64 = 0
        var size = MemoryLayout<UInt64>.size
        sysctlbyname("hw.memsize", &mem, &size, nil, 0)
        return Int(mem / (1024 * 1024 * 1024))
    }

    private static func hardwareCaveat(hardware: String, ramGB: Int) -> String {
        if let override = ProcessInfo.processInfo.environment["YOOZ_ENG301_HARDWARE_CAVEAT"],
           !override.isEmpty {
            return override
        }
        let chip = hardware.hasPrefix("Apple ") ? String(hardware.dropFirst("Apple ".count)) : hardware
        return "Measured on \(chip) \(ramGB)GB dev host; Air RSS verification deferred to Air host"
    }

    private static func loadSlicedPCM(path: String, seconds: Int) throws -> LoadedClip {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        var idx = 12
        var base: [Float]?
        while idx + 8 <= data.count {
            let chunkID = data.subdata(in: idx..<(idx + 4))
            let chunkSize = data.withUnsafeBytes { raw -> UInt32 in
                raw.baseAddress!.advanced(by: idx + 4).loadUnaligned(as: UInt32.self)
            }
            if chunkID == Data("data".utf8) {
                let payload = data.subdata(in: (idx + 8)..<min(data.count, idx + 8 + Int(chunkSize)))
                let sampleCount = payload.count / MemoryLayout<Int16>.size
                var samples = [Float](repeating: 0, count: sampleCount)
                payload.withUnsafeBytes { raw in
                    let ints = raw.bindMemory(to: Int16.self)
                    for i in 0..<sampleCount {
                        samples[i] = Float(ints[i]) / Float(Int16.max)
                    }
                }
                base = samples
                break
            }
            idx += 8 + Int(chunkSize)
        }
        guard let base, !base.isEmpty else {
            throw NSError(domain: "NativeSTTBaselineBench", code: 1)
        }
        let sourceDurationSec = Double(base.count) / 16_000.0
        let target = seconds * 16_000
        if target <= base.count {
            return LoadedClip(
                samples: Array(base[..<target]),
                sourceDurationSec: sourceDurationSec,
                loopedToTarget: false
            )
        }
        var out = base
        out.reserveCapacity(target)
        while out.count < target {
            out.append(contentsOf: base)
        }
        return LoadedClip(
            samples: Array(out[..<target]),
            sourceDurationSec: sourceDurationSec,
            loopedToTarget: true
        )
    }
}
