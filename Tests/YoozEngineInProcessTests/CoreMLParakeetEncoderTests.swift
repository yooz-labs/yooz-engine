// CoreMLParakeetEncoderTests.swift
// YoozEngineInProcessTests
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// Unit tests for ENG-601b & Bug #339:
// - Bug #339 regression: `ParakeetModel.fromDirectory` sets every `MLXNN.BatchNorm`
//   to eval mode (`training == false`) and does not mutate `runningMean`/`runningVar`.
// - Clean `"mlx_gpu"` fallback when `ParakeetEncoder.mlmodelc` is absent under `.auto`
//   (and error under `.coreml`, bypass under `.mlx`).
// - `504` / `1008` / `1512` bucket selection, zero-padding fill, and Float32/Float16 slicing.
// - `> 1512` mel-frame fallback to MLX `Conformer` without truncation.
// - `STTStatus.encoderBackend` via `InProcessTransport` (`"coreml_ane"` vs `"mlx_gpu"`).
// - Pure-CPU `CPUMelSpectrogram` parity vs `AudioPreprocessor.logMelSpectrogram`.
// - Pure-CPU `tdtDecodeCPU` and C2.2 `tdtDecodeBiasedCPU` parity vs MLX CPU execution.

import CoreML
import Darwin
@testable import EngineCore
import Foundation
import MLX
import MLXNN
@testable import STTModule
import XCTest
@testable import YoozEngineClient
@testable import YoozEngineInProcess

final class CoreMLParakeetEncoderTests: XCTestCase {
    private static let miniVocab: [String] = [
        "\u{2581}hello",
        "\u{2581}world",
        "\u{2581}NEM",
        "AR",
        "\u{2581}Yooz",
        "\u{2581}test",
        "\u{2581}audio",
        "\u{2581}stream",
    ]

    override func tearDown() {
        YoozSTTEngine.shared.installModelForTesting(nil)
        super.tearDown()
    }

    // MARK: - Helpers

    private static func makeSyntheticConfig(
        featIn: Int = 16,
        dModel: Int = 16,
        subsamplingFactor: Int = 8
    ) -> ParakeetTDTConfig {
        let pre = PreprocessConfig(
            sampleRate: 16_000,
            normalize: "per_feature",
            windowSize: 0.025,
            windowStride: 0.01,
            window: "hann",
            features: featIn,
            nFft: 512,
            dither: 0,
            padTo: 0,
            padValue: 0,
            preemph: 0.97
        )
        let enc = ConformerConfig(
            featIn: featIn,
            nLayers: 1,
            dModel: dModel,
            nHeads: 2,
            ffExpansionFactor: 2,
            subsamplingFactor: subsamplingFactor,
            selfAttentionModel: "rel_pos",
            subsampling: "dw_striding",
            convKernelSize: 3,
            subsamplingConvChannels: 8,
            posEmbMaxLen: 5000,
            causalDownsampling: false,
            useBias: true,
            xscaling: false,
            subsamplingConvChunkingFactor: 1
        )
        let pred = PredictConfig(
            vocabSize: miniVocab.count,
            predHidden: 16,
            rnnHiddenSize: 16,
            predRnnLayers: 2,
            blankAsLastToken: true
        )
        let joint = JointConfig(
            encoderHidden: dModel,
            predHidden: 16,
            jointHidden: 16,
            numClasses: miniVocab.count,
            numExtraOutputs: 5,
            activation: "relu",
            vocabulary: miniVocab
        )
        let decoding = TDTDecodingConfig(
            modelType: "tdt",
            durations: [0, 1, 2, 3, 4],
            maxSymbols: 5
        )
        return ParakeetTDTConfig(
            preprocessor: pre,
            encoder: enc,
            decoder: pred,
            joint: joint,
            decoding: decoding
        )
    }

    private static func makeSyntheticModel(
        featIn: Int = 16,
        dModel: Int = 16
    ) -> ParakeetModel {
        Device.withDefaultDevice(.cpu) {
            let model = ParakeetModel(config: makeSyntheticConfig(featIn: featIn, dModel: dModel))
            model.train(false)
            eval(model)
            return model
        }
    }

    /// Minimal recording stub for `ParakeetCoreMLEncoding` so unit tests can
    /// verify bucket routing and `> 1512` mel-frame MLX fallback without a 1.2 GB bundle.
    private final class RecordingStubCoreMLEncoder: ParakeetCoreMLEncoding, @unchecked Sendable {
        let featureDimension: Int
        let dModel: Int
        private let lock = NSLock()
        private(set) var recordedMelFrames: [Int] = []
        private(set) var recordedBuckets: [Int] = []
        private(set) var warmupCount: Int = 0

        init(featureDimension: Int, dModel: Int) {
            self.featureDimension = featureDimension
            self.dModel = dModel
        }

        func encode(mel: [Float], melFrames: Int, featIn: Int) throws -> CoreMLEncoderOutput {
            guard let bucket = CoreMLParakeetEncoder.selectBucket(forMelFrames: melFrames) else {
                throw CoreMLParakeetEncoderError.unsupportedMelLength(
                    melFrames: melFrames,
                    maxMelFrames: CoreMLParakeetEncoder.maxMelFrames
                )
            }
            lock.withLock {
                recordedMelFrames.append(melFrames)
                recordedBuckets.append(bucket)
            }
            let validEncFrames = CoreMLParakeetEncoder.expectedEncoderFrames(melFrames: melFrames)
            // Deterministic non-zero features so TDT executes real steps
            let features = [Float](repeating: 0.05, count: validEncFrames * dModel)
            return CoreMLEncoderOutput(
                features: features,
                validFrames: validEncFrames,
                dModel: dModel,
                bucketFrames: bucket
            )
        }

        @discardableResult
        func warmup() throws -> CoreMLEncoderOutput {
            lock.withLock { warmupCount += 1 }
            let bucket = CoreMLParakeetEncoder.buckets[0]
            let validEncFrames = CoreMLParakeetEncoder.expectedEncoderFrames(melFrames: bucket)
            return CoreMLEncoderOutput(
                features: [Float](repeating: 0, count: validEncFrames * dModel),
                validFrames: validEncFrames,
                dModel: dModel,
                bucketFrames: bucket
            )
        }
    }

    /// Stub encoder that throws a simulated Core ML prediction error on `encode(...)`
    /// while tracking how many times `encode(...)` was invoked.
    private final class FailingStubCoreMLEncoder: ParakeetCoreMLEncoding, @unchecked Sendable {
        enum StubError: Error, LocalizedError {
            case simulatedPredictionFailure
            var errorDescription: String? { "Simulated Core ML ANE prediction failure" }
        }

        let featureDimension: Int
        let dModel: Int
        private let lock = NSLock()
        private(set) var encodeCallCount: Int = 0

        init(featureDimension: Int, dModel: Int) {
            self.featureDimension = featureDimension
            self.dModel = dModel
        }

        func encode(mel: [Float], melFrames: Int, featIn: Int) throws -> CoreMLEncoderOutput {
            lock.withLock { encodeCallCount += 1 }
            throw StubError.simulatedPredictionFailure
        }

        @discardableResult
        func warmup() throws -> CoreMLEncoderOutput {
            let bucket = CoreMLParakeetEncoder.buckets[0]
            let validEncFrames = CoreMLParakeetEncoder.expectedEncoderFrames(melFrames: bucket)
            return CoreMLEncoderOutput(
                features: [Float](repeating: 0, count: validEncFrames * dModel),
                validFrames: validEncFrames,
                dModel: dModel,
                bucketFrames: bucket
            )
        }
    }

    // MARK: - 1. Bug #339 Regression: ParakeetModel.fromDirectory BatchNorm Eval Mode

    func testFromDirectorySetsBatchNormEvalModeAndPreservesRunningStats() throws {
        try Device.withDefaultDevice(.cpu) {
            let tempDir = FileManager.default.temporaryDirectory
                .appendingPathComponent("parakeet-bn-eval-\(UUID().uuidString)", isDirectory: true)
            try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: tempDir) }

            let cfg = Self.makeSyntheticConfig(featIn: 16, dModel: 16, subsamplingFactor: 8)
            let sourceModel = ParakeetModel(config: cfg)
            eval(sourceModel)

            // Seed distinctive non-default running stats in BatchNorm so we can prove
            // fromDirectory preserves them and does NOT mutate them during inference.
            let targetRunningMean = MLXArray(Array(0..<16).map { Float($0) * 0.25 + 1.0 })
            let targetRunningVar = MLXArray(Array(0..<16).map { Float($0) * 0.1 + 2.0 })
            eval(targetRunningMean, targetRunningVar)

            var flatWeights: [String: MLXArray] = [:]
            for (key, value) in sourceModel.parameters().flattened() {
                if key.hasSuffix("batch_norm.running_mean") {
                    flatWeights[key] = targetRunningMean
                } else if key.hasSuffix("batch_norm.running_var") {
                    flatWeights[key] = targetRunningVar
                } else {
                    flatWeights[key] = value
                }
            }

            // Write NeMo-style config.json + model.safetensors
            let configJSON: [String: Any] = [
                "preprocessor": [
                    "sample_rate": 16_000,
                    "normalize": "per_feature",
                    "window_size": 0.025,
                    "window_stride": 0.01,
                    "window": "hann",
                    "features": 16,
                    "n_fft": 512,
                    "dither": 0.0,
                    "pad_to": 0,
                    "pad_value": 0.0,
                    "preemph": 0.97,
                ],
                "encoder": [
                    "feat_in": 16,
                    "n_layers": 1,
                    "d_model": 16,
                    "n_heads": 2,
                    "ff_expansion_factor": 2,
                    "subsampling_factor": 8,
                    "self_attention_model": "rel_pos",
                    "subsampling": "dw_striding",
                    "conv_kernel_size": 3,
                    "subsampling_conv_channels": 8,
                    "pos_emb_max_len": 5000,
                    "causal_downsampling": false,
                    "use_bias": true,
                    "xscaling": false,
                    "subsampling_conv_chunking_factor": 1,
                ],
                "decoder": [
                    "vocab_size": Self.miniVocab.count,
                    "blank_as_pad": true,
                    "prednet": [
                        "pred_hidden": 16,
                        "rnn_hidden_size": 16,
                        "pred_rnn_layers": 2,
                    ],
                ],
                "joint": [
                    "num_classes": Self.miniVocab.count,
                    "num_extra_outputs": 5,
                    "vocabulary": Self.miniVocab,
                    "jointnet": [
                        "encoder_hidden": 16,
                        "pred_hidden": 16,
                        "joint_hidden": 16,
                        "activation": "relu",
                    ],
                ],
                "model_defaults": [
                    "tdt_durations": [0, 1, 2, 3, 4],
                ],
                "decoding": [
                    "greedy": [
                        "max_symbols_per_step": 5,
                    ],
                ],
            ]
            // Remap Swift conv indices back to Python NeMo indices so sanitizeWeights exercises full path
            var pythonWeights: [String: MLXArray] = [:]
            let swiftToPython = [0: 0, 1: 2, 2: 3, 3: 5, 4: 6]
            for (k, v) in flatWeights {
                var mapped = k
                if mapped.contains("pre_encode.conv.") {
                    for (sIdx, pIdx) in swiftToPython {
                        let sPat = "pre_encode.conv.\(sIdx)."
                        if mapped.contains(sPat) {
                            mapped = mapped.replacingOccurrences(of: sPat, with: "pre_encode.conv.\(pIdx).")
                            break
                        }
                    }
                }
                pythonWeights[mapped] = v
            }

            let configData = try JSONSerialization.data(withJSONObject: configJSON, options: [.prettyPrinted])
            try configData.write(to: tempDir.appendingPathComponent("config.json"))
            try MLX.save(arrays: pythonWeights, url: tempDir.appendingPathComponent("model.safetensors"))

            // Load via ParakeetModel.fromDirectory (Bug #339 fix under test)
            let loaded = try ParakeetModel.fromDirectory(tempDir, dtype: .float32)

            // Assert every BatchNorm module is in eval mode (`training == false`)
            var batchNormCount = 0
            for (_, mod) in loaded.leafModules().flattened() {
                if let bn = mod as? BatchNorm {
                    batchNormCount += 1
                    XCTAssertFalse(
                        bn.training,
                        "ParakeetModel.fromDirectory must set MLXNN.BatchNorm to eval mode (bug #339)"
                    )
                }
            }
            XCTAssertGreaterThan(batchNormCount, 0, "Synthetic model must contain at least one BatchNorm layer")

            // Run two forward passes with very different scales and verify running stats do NOT mutate
            let inputA = MLXArray.ones([1, 32, 16], dtype: .float32) * 5.0
            let inputB = MLXArray.ones([1, 32, 16], dtype: .float32) * -12.0
            let (outA1, _) = loaded.encoder(inputA)
            let (outB, _) = loaded.encoder(inputB)
            let (outA2, _) = loaded.encoder(inputA)
            eval(outA1, outB, outA2)

            // Outputs for identical input before and after a wildly different utterance must match exactly
            let maxDiff = MLX.max(MLX.abs(outA1 - outA2)).item(Float.self)
            XCTAssertEqual(maxDiff, 0, accuracy: 1e-6, "Eval-mode BatchNorm must be deterministic across calls")

            // Verify running_mean and running_var stayed untouched
            let expectedMean = targetRunningMean.asArray(Float.self)
            let expectedVar = targetRunningVar.asArray(Float.self)
            for (key, value) in loaded.parameters().flattened() {
                if key.hasSuffix("batch_norm.running_mean") {
                    eval(value)
                    let actual = value.asArray(Float.self)
                    for (a, e) in zip(actual, expectedMean) {
                        XCTAssertEqual(a, e, accuracy: 1e-5, "running_mean mutated during inference!")
                    }
                } else if key.hasSuffix("batch_norm.running_var") {
                    eval(value)
                    let actual = value.asArray(Float.self)
                    for (a, e) in zip(actual, expectedVar) {
                        XCTAssertEqual(a, e, accuracy: 1e-5, "running_var mutated during inference!")
                    }
                }
            }
        }
    }

    // MARK: - 2. Artifact Resolution & Clean "mlx_gpu" Fallback When Absent

    func testAbsentCoreMLArtifactFallsBackCleanlyUnderAutoAndThrowsUnderCoreML() throws {
        let emptyDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("parakeet-empty-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: emptyDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: emptyDir) }

        // .auto -> returns nil cleanly (zero error)
        let autoLoaded = try CoreMLParakeetEncoder.loadIfAvailable(
            modelDirectory: emptyDir,
            backend: .auto,
            environment: [:]
        )
        XCTAssertNil(autoLoaded)

        // .mlx -> bypasses probe cleanly
        let mlxResolution = CoreMLParakeetEncoder.resolveArtifact(
            modelDirectory: emptyDir,
            backend: .mlx,
            environment: [:]
        )
        XCTAssertEqual(mlxResolution, .useMLX(reason: "backend_mlx"))

        // .coreml -> throws modelNotFound
        XCTAssertThrowsError(
            try CoreMLParakeetEncoder.loadIfAvailable(
                modelDirectory: emptyDir,
                backend: .coreml,
                environment: [:]
            )
        ) { error in
            guard case CoreMLParakeetEncoderError.modelNotFound = error else {
                XCTFail("Expected CoreMLParakeetEncoderError.modelNotFound, got \(error)")
                return
            }
        }
    }

    func testArtifactResolutionHonorsEnvOverridePrecedenceAndPackageDetection() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("parakeet-res-\(UUID().uuidString)", isDirectory: true)
        let modelDir = root.appendingPathComponent("snapshot", isDirectory: true)
        let overrideDir = root.appendingPathComponent("override", isDirectory: true)
        let pkgURL = modelDir.appendingPathComponent("ParakeetEncoder.mlpackage", isDirectory: true)
        let compiledOverride = overrideDir.appendingPathComponent("ParakeetEncoder.mlmodelc", isDirectory: true)

        try FileManager.default.createDirectory(at: pkgURL, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: compiledOverride, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        // Without env override, finds .mlpackage in modelDir and targets <modelDir>/ParakeetEncoder.mlmodelc
        let pkgRes = CoreMLParakeetEncoder.resolveArtifact(
            modelDirectory: modelDir,
            backend: .auto,
            environment: [:]
        )
        XCTAssertEqual(
            pkgRes,
            .package(
                source: pkgURL,
                compiledDestination: modelDir.appendingPathComponent("ParakeetEncoder.mlmodelc", isDirectory: true)
            )
        )

        // With env override, YOOZ_PARAKEET_COREML_PATH takes precedence over modelDir
        let envRes = CoreMLParakeetEncoder.resolveArtifact(
            modelDirectory: modelDir,
            backend: .auto,
            environment: ["YOOZ_PARAKEET_COREML_PATH": compiledOverride.path]
        )
        XCTAssertEqual(envRes, .compiled(compiledOverride))
    }

    // MARK: - 3. 504 / 1008 / 1512 Bucket Selection, Padding & Output Slicing

    func testBucketSelectionAndExpectedEncoderFrames() {
        XCTAssertNil(CoreMLParakeetEncoder.selectBucket(forMelFrames: 0))
        XCTAssertEqual(CoreMLParakeetEncoder.selectBucket(forMelFrames: 1), 504)
        XCTAssertEqual(CoreMLParakeetEncoder.selectBucket(forMelFrames: 504), 504)
        XCTAssertEqual(CoreMLParakeetEncoder.selectBucket(forMelFrames: 505), 1008)
        XCTAssertEqual(CoreMLParakeetEncoder.selectBucket(forMelFrames: 1008), 1008)
        XCTAssertEqual(CoreMLParakeetEncoder.selectBucket(forMelFrames: 1009), 1512)
        XCTAssertEqual(CoreMLParakeetEncoder.selectBucket(forMelFrames: 1512), 1512)
        XCTAssertNil(CoreMLParakeetEncoder.selectBucket(forMelFrames: 1513))

        // Match DwStridingSubsampling formula on every bucket and unaligned length
        XCTAssertEqual(CoreMLParakeetEncoder.expectedEncoderFrames(melFrames: 504), 63)
        XCTAssertEqual(CoreMLParakeetEncoder.expectedEncoderFrames(melFrames: 1008), 126)
        XCTAssertEqual(CoreMLParakeetEncoder.expectedEncoderFrames(melFrames: 1512), 189)
        XCTAssertEqual(CoreMLParakeetEncoder.expectedEncoderFrames(melFrames: 388), 49)
        XCTAssertEqual(CoreMLParakeetEncoder.expectedEncoderFrames(melFrames: 392), 49)
        XCTAssertEqual(CoreMLParakeetEncoder.expectedEncoderFrames(melFrames: 1104), 138)
    }

    func testBucketBufferZeroPaddingAndFloat32Float16Slicing() throws {
        // Test all 3 buckets (504, 1008, 1512) for buffer fill + zero tail
        let featIn = 8
        for (melFrames, bucket) in [(400, 504), (600, 1008), (1200, 1512)] {
            let arr = try MLMultiArray(
                shape: [1, NSNumber(value: bucket), NSNumber(value: featIn)],
                dataType: .float32
            )
            // Pre-dirty buffer to prove zero-padding actually clears stale data
            let ptr = arr.dataPointer.assumingMemoryBound(to: Float.self)
            for i in 0..<(bucket * featIn) { ptr[i] = 99.0 }

            let src = (0..<(melFrames * featIn)).map { Float($0 % 17) + 1.0 }
            try CoreMLParakeetEncoder.fillBucketBuffer(
                arr,
                source: src,
                melFrames: melFrames,
                bucketFrames: bucket,
                featIn: featIn
            )

            // Verify copied prefix and zeroed tail
            XCTAssertEqual(arr[[0, 0, 0]].floatValue, src[0], accuracy: 1e-6)
            XCTAssertEqual(
                arr[[0, NSNumber(value: melFrames - 1), NSNumber(value: featIn - 1)]].floatValue,
                src[melFrames * featIn - 1],
                accuracy: 1e-6
            )
            XCTAssertEqual(arr[[0, NSNumber(value: melFrames), 0]].floatValue, 0.0, accuracy: 1e-6)
            XCTAssertEqual(arr[[0, NSNumber(value: bucket - 1), NSNumber(value: featIn - 1)]].floatValue, 0.0, accuracy: 1e-6)
        }

        // Test slicing for Float32 and Float16 outputs across all 3 encoder buckets (63, 126, 189)
        let dModel = 16
        for (bucketMel, bucketEnc, validEnc) in [(504, 63, 49), (1008, 126, 82), (1512, 189, 138)] {
            for dtype in [MLMultiArrayDataType.float32, MLMultiArrayDataType.float16] {
                let encArr = try MLMultiArray(
                    shape: [1, NSNumber(value: bucketEnc), NSNumber(value: dModel)],
                    dataType: dtype
                )
                for t in 0..<bucketEnc {
                    for d in 0..<dModel {
                        let val: Float = t < validEnc ? Float(t * dModel + d) * 0.01 : -777.0
                        encArr[[0, NSNumber(value: t), NSNumber(value: d)]] = NSNumber(value: val)
                    }
                }
                let sliced = try CoreMLParakeetEncoder.sliceEncoderOutput(
                    encArr,
                    validFrames: validEnc,
                    bucketFrames: bucketMel
                )
                XCTAssertEqual(sliced.validFrames, validEnc)
                XCTAssertEqual(sliced.dModel, dModel)
                XCTAssertEqual(sliced.bucketFrames, bucketMel)
                XCTAssertEqual(sliced.features.count, validEnc * dModel)
                // Last valid element matches and no sentinel (-777) leaks into sliced output
                let lastExpected = Float((validEnc - 1) * dModel + (dModel - 1)) * 0.01
                XCTAssertEqual(sliced.features.last ?? 0, lastExpected, accuracy: 1e-2)
                XCTAssertFalse(sliced.features.contains { $0 < -100.0 })
            }
        }
    }

    // MARK: - 4. > 1512 Mel-Frame Fallback to MLX Without Truncation & STTStatus.encoderBackend

    func testShortAudioUsesCoreMLAndOver15sFallsBackToMLXWithoutTruncation() async throws {
        try await Device.withDefaultDevice(.cpu) {
            let model = Self.makeSyntheticModel(featIn: 16, dModel: 16)
            model.prepareCPUDecoder()
            let stub = RecordingStubCoreMLEncoder(featureDimension: 16, dModel: 16)

            let engine = YoozSTTEngine.shared
            await engine.setBackend(.parakeet)

            // 1. Without Core ML encoder -> status reports "mlx_gpu"
            engine.installModelForTesting(model, language: .english, coreMLEncoder: nil, encoderBackendPolicy: .auto)
            XCTAssertEqual(engine.activeEncoderBackendLabel, "mlx_gpu")

            let client = YoozEngineClient(transport: InProcessTransport())
            let mlxStatus = try await client.stt.status()
            XCTAssertEqual(mlxStatus.encoderBackend, "mlx_gpu")

            // 2. With Core ML encoder attached -> status reports "coreml_ane"
            engine.installModelForTesting(model, language: .english, coreMLEncoder: stub, encoderBackendPolicy: .auto)
            XCTAssertEqual(engine.activeEncoderBackendLabel, "coreml_ane")

            let aneStatus = try await client.stt.status()
            XCTAssertEqual(aneStatus.encoderBackend, "coreml_ane")

            // 3. <= 15s clips hit the 504 / 1008 / 1512 buckets on Core ML stub
            let clip3s = [Float](repeating: 0.01, count: 3 * 16_000)
            let clip8s = [Float](repeating: 0.01, count: 8 * 16_000)
            let clip13s = [Float](repeating: 0.01, count: 13 * 16_000)
            _ = try await engine.batchTranscribeText(samples: clip3s, mode: .normal, language: .english)
            _ = try await engine.batchTranscribeText(samples: clip8s, mode: .normal, language: .english)
            _ = try await engine.batchTranscribeText(samples: clip13s, mode: .normal, language: .english)
            XCTAssertEqual(stub.recordedBuckets, [504, 1008, 1512])

            // 4. > 15s clip (16s -> >1512 mel frames) bypasses Core ML stub and runs MLX Conformer without truncation
            let clip16s = [Float](repeating: 0.01, count: 16 * 16_000)
            let overflowResult = try await engine.batchTranscribeAligned(
                samples: clip16s,
                mode: .normal,
                language: .english
            )
            XCTAssertEqual(
                stub.recordedBuckets.count,
                3,
                "Audio > 1512 mel frames must fall back to MLX Conformer instead of calling Core ML or truncating"
            )
            // Compare against direct MLX execution on the exact same 16s buffer
            engine.installModelForTesting(model, language: .english, coreMLEncoder: nil, encoderBackendPolicy: .mlx)
            let directMLX = try await engine.batchTranscribeAligned(
                samples: clip16s,
                mode: .normal,
                language: .english
            )
            XCTAssertEqual(overflowResult.tokens.map(\.id), directMLX.tokens.map(\.id))
        }
    }

    // MARK: - 5. Pure-CPU Accelerate Mel Parity vs MLX AudioPreprocessor

    func testCPUMelSpectrogramMatchesMLXAudioPreprocessor() {
        Device.withDefaultDevice(.cpu) {
            // Deterministic synthetic 2s multi-tone audio
            let sampleRate = 16_000
            let count = sampleRate * 2
            var audio = [Float](repeating: 0, count: count)
            for i in 0..<count {
                let t = Float(i) / Float(sampleRate)
                audio[i] = 0.4 * sin(2 * .pi * 440 * t) + 0.25 * cos(2 * .pi * 1_230 * t)
            }

            for mode in [STTModule.AudioMode.normal, STTModule.AudioMode.whispered] {
                var cfg = PreprocessConfig(
                    sampleRate: sampleRate,
                    normalize: "per_feature",
                    windowSize: 0.025,
                    windowStride: 0.01,
                    window: "hann",
                    features: 128,
                    nFft: 512,
                    dither: 0,
                    padTo: 0,
                    padValue: 0,
                    preemph: 0.97
                )
                cfg.audioMode = mode

                let mlxPre = AudioPreprocessor(config: cfg)
                let mlxMel = mlxPre.logMelSpectrogram(MLXArray(audio)).asType(.float32)
                eval(mlxMel)
                let mlxFrames = mlxMel.dim(1)
                let mlxFlat = mlxMel.asArray(Float.self)

                let cpuPre = CPUMelSpectrogram(config: cfg)
                let expectedAligned = CPUMelSpectrogram.expectedAlignedFrames(
                    forSampleCount: audio.count,
                    config: cfg,
                    subsamplingFactor: 8
                )
                let cpuRes = cpuPre.compute(samples: audio, subsamplingFactor: 8)
                XCTAssertEqual(expectedAligned, cpuRes.alignedFrames)
                XCTAssertEqual(cpuRes.unalignedFrames, mlxFrames)
                XCTAssertEqual(cpuRes.alignedFrames, CoreMLParakeetEncoder.alignedMelFrames(for: mlxFrames))
                XCTAssertEqual(cpuRes.featIn, 128)

                var maxDiff: Float = 0
                for i in 0..<(mlxFrames * 128) {
                    maxDiff = max(maxDiff, abs(cpuRes.mel[i] - mlxFlat[i]))
                }
                XCTAssertLessThan(
                    maxDiff,
                    1e-3,
                    "CPUMelSpectrogram (\(mode.rawValue)) diverged from AudioPreprocessor by \(maxDiff)"
                )
                // Verify aligned padding tail is exact zeros
                for i in (mlxFrames * 128)..<(cpuRes.alignedFrames * 128) {
                    XCTAssertEqual(cpuRes.mel[i], 0.0, accuracy: 1e-7)
                }
            }
        }
    }

    // MARK: - 6. C2.2 tdtDecodeBiased & Unbiased tdtDecode Pure-CPU Execution Parity

    func testTDTDecodeAndC22BiasedDecodeMatchBetweenCPUAccelerateAndMLX() throws {
        try Device.withDefaultDevice(.cpu) {
            let model = Self.makeSyntheticModel(featIn: 16, dModel: 16)
            // Bias joint output logits so deterministic non-blank tokens with non-zero
            // durations are guaranteed to emit, making timestamp assertions non-vacuous.
            let numClasses = Self.miniVocab.count
            let numDurations = 5
            var jointBias = [Float](repeating: -2.0, count: numClasses + 1 + numDurations)
            jointBias[0] = 3.5 // "\u{2581}hello"
            jointBias[numClasses + 1 + 1] = 3.0 // duration index 1 (step = 1 frame)
            try model.update(
                parameters: ModuleParameters.unflattened([
                    "joint.out.bias": MLXArray(jointBias),
                ]),
                verify: .noUnusedKeys
            )
            eval(model)
            model.prepareCPUDecoder()

            let frames = 8
            let dModel = 16
            let featuresFlat = (0..<(frames * dModel)).map { sin(Float($0) * 0.37) * 0.5 }
            let featuresMLX = MLXArray(featuresFlat, [1, frames, dModel])
            eval(featuresMLX)

            // 1. Unbiased greedy decode parity (id, text, start, duration)
            let mlxUnbiased = model.tdtDecode(features: featuresMLX, length: frames)
            let cpuUnbiased = try model.tdtDecodeCPU(features: featuresFlat, frames: frames, dModel: dModel)
            XCTAssertFalse(mlxUnbiased.isEmpty, "Synthetic model should emit tokens so start/duration checks run")
            XCTAssertEqual(cpuUnbiased.count, mlxUnbiased.count)
            for (cpuTok, mlxTok) in zip(cpuUnbiased, mlxUnbiased) {
                XCTAssertEqual(cpuTok.id, mlxTok.id)
                XCTAssertEqual(cpuTok.text, mlxTok.text)
                XCTAssertEqual(cpuTok.start, mlxTok.start, accuracy: 1e-5)
                XCTAssertEqual(cpuTok.duration, mlxTok.duration, accuracy: 1e-5)
            }

            // 2. Frozen C2.2 completion-reward beam decode parity on CPU (id, text, start, duration)
            let ctx = ParakeetBiasingContext(hotwords: ["NEMAR", "Yooz"], audioRMS: 0.05)
            let c22Config = ParakeetBiasingConfig.frozenProductionC22
            let mlxC22 = model.tdtDecodeBiased(
                features: featuresMLX,
                length: frames,
                context: ctx,
                config: c22Config
            )
            let cpuC22 = try model.tdtDecodeBiasedCPU(
                features: featuresFlat,
                frames: frames,
                dModel: dModel,
                context: ctx,
                config: c22Config
            )
            XCTAssertEqual(cpuC22.tokens.count, mlxC22.tokens.count)
            for (cpuTok, mlxTok) in zip(cpuC22.tokens, mlxC22.tokens) {
                XCTAssertEqual(cpuTok.id, mlxTok.id)
                XCTAssertEqual(cpuTok.text, mlxTok.text)
                XCTAssertEqual(cpuTok.start, mlxTok.start, accuracy: 1e-5)
                XCTAssertEqual(cpuTok.duration, mlxTok.duration, accuracy: 1e-5)
            }
            XCTAssertEqual(cpuC22.biasingActive, mlxC22.biasingActive)
            XCTAssertEqual(cpuC22.usedUnbiasedFallback, mlxC22.usedUnbiasedFallback)
            XCTAssertEqual(cpuC22.winningLogProb, mlxC22.winningLogProb, accuracy: 1e-3)
            XCTAssertEqual(cpuC22.unbiasedLogProb, mlxC22.unbiasedLogProb, accuracy: 1e-3)

            // 3. Silence suppression parity on CPU
            let silentCtx = ParakeetBiasingContext(hotwords: ["NEMAR"], audioRMS: 0.0)
            let cpuSilent = try model.tdtDecodeBiasedCPU(
                features: featuresFlat,
                frames: frames,
                dModel: dModel,
                context: silentCtx,
                config: c22Config
            )
            XCTAssertTrue(cpuSilent.suppressedForSilence)
            XCTAssertTrue(cpuSilent.usedUnbiasedFallback)
            XCTAssertEqual(cpuSilent.tokens.map(\.id), cpuUnbiased.map(\.id))

            // 4. Out-of-range queriedTokenIDs agree (-inf) between MLX and CPU evaluators
            let weights = model.cpuTDTWeights()
            let timeToSeconds = Float(model.config.encoder.subsamplingFactor)
                / Float(model.config.preprocessor.sampleRate)
                * Float(model.config.preprocessor.hopLength)
            let cpuEval = try AccelerateTDTStepEvaluator(
                features: featuresFlat,
                maxLength: frames,
                dModel: dModel,
                weights: weights,
                blankToken: numClasses,
                durations: model.config.decoding.durations,
                maxSymbols: 5,
                timeToSeconds: timeToSeconds
            )
            let mlxEval = MLXTDTStepEvaluator(
                features: featuresMLX,
                maxLength: frames,
                blankToken: numClasses,
                durations: model.config.decoding.durations,
                maxSymbols: 5,
                timeToSeconds: timeToSeconds,
                decoder: model.decoder,
                joint: model.joint
            )
            let queried = [-1, 0, numClasses, 999]
            let cpuSparse = cpuEval.evaluateJointSparse(
                frame: 0,
                states: [cpuEval.initialPredictorState()],
                queriedTokenIDs: queried,
                topK: 4
            )
            let mlxSparse = mlxEval.evaluateJointSparse(
                frame: 0,
                states: [mlxEval.initialPredictorState()],
                queriedTokenIDs: queried,
                topK: 4
            )
            XCTAssertEqual(cpuSparse[0].queriedTokenLogProbs[0], -.infinity)
            XCTAssertEqual(mlxSparse[0].queriedTokenLogProbs[0], -.infinity)
            XCTAssertEqual(cpuSparse[0].queriedTokenLogProbs[1], mlxSparse[0].queriedTokenLogProbs[1], accuracy: 1e-4)
            XCTAssertEqual(cpuSparse[0].queriedTokenLogProbs[2], -.infinity)
            XCTAssertEqual(mlxSparse[0].queriedTokenLogProbs[2], -.infinity)
            XCTAssertEqual(cpuSparse[0].queriedTokenLogProbs[3], -.infinity)
            XCTAssertEqual(mlxSparse[0].queriedTokenLogProbs[3], -.infinity)
        }
    }

    // MARK: - 7. B1: dModel Mismatch Throws Cleanly (Never Traps)

    func testDModelMismatchThrowsInsteadOfTrapping() async throws {
        try await Device.withDefaultDevice(.cpu) {
            let model = Self.makeSyntheticModel(featIn: 16, dModel: 16)
            model.prepareCPUDecoder()
            let wrongDModel = 32
            let badFeatures = [Float](repeating: 0.1, count: 4 * wrongDModel)

            // 1. AccelerateTDTStepEvaluator.init throws encoderDimensionMismatch
            XCTAssertThrowsError(
                try AccelerateTDTStepEvaluator(
                    features: badFeatures,
                    maxLength: 4,
                    dModel: wrongDModel,
                    weights: model.cpuTDTWeights(),
                    blankToken: Self.miniVocab.count,
                    durations: model.config.decoding.durations,
                    maxSymbols: 5,
                    timeToSeconds: 0.08
                )
            ) { error in
                XCTAssertEqual(
                    error as? CoreMLParakeetEncoderError,
                    .encoderDimensionMismatch(expected: 16, got: wrongDModel)
                )
            }

            // 2. tdtDecodeCPU and tdtDecodeBiasedCPU propagate encoderDimensionMismatch
            XCTAssertThrowsError(
                try model.tdtDecodeCPU(features: badFeatures, frames: 4, dModel: wrongDModel)
            ) { error in
                XCTAssertEqual(
                    error as? CoreMLParakeetEncoderError,
                    .encoderDimensionMismatch(expected: 16, got: wrongDModel)
                )
            }
            XCTAssertThrowsError(
                try model.tdtDecodeBiasedCPU(
                    features: badFeatures,
                    frames: 4,
                    dModel: wrongDModel,
                    context: ParakeetBiasingContext(hotwords: ["NEMAR"], audioRMS: 0.05),
                    config: .frozenProductionC22
                )
            ) { error in
                XCTAssertEqual(
                    error as? CoreMLParakeetEncoderError,
                    .encoderDimensionMismatch(expected: 16, got: wrongDModel)
                )
            }

            // 3. Warmup validation (.coreml start() check) throws encoderDimensionMismatch
            let mismatchedStub = RecordingStubCoreMLEncoder(featureDimension: 16, dModel: wrongDModel)
            XCTAssertThrowsError(
                try YoozSTTEngine.warmupAndValidateCoreMLEncoder(mismatchedStub, expectedDModel: 16)
            ) { error in
                XCTAssertEqual(
                    error as? CoreMLParakeetEncoderError,
                    .encoderDimensionMismatch(expected: 16, got: wrongDModel)
                )
            }

            // 4. Background warmup under .auto rejects mismatched dModel and stays on "mlx_gpu"
            let engine = YoozSTTEngine.shared
            await engine.setBackend(.parakeet)
            let snapshotID = try XCTUnwrap(
                engine.installModelForTesting(model, language: .english, coreMLEncoder: nil, encoderBackendPolicy: .auto)
            )
            let warmupTask = engine.startBackgroundCoreMLWarmup(
                forModelID: snapshotID,
                model: model
            ) {
                mismatchedStub
            }
            await warmupTask.value
            XCTAssertEqual(engine.activeEncoderBackendLabel, "mlx_gpu")
        }
    }

    // MARK: - 8. B2: Runtime ANE Failure Under .auto Detaches Encoder & Flips Status

    func testRuntimeCoreMLFailureUnderAutoDetachesEncoderAndFlipsToMLXGPU() async throws {
        try await Device.withDefaultDevice(.cpu) {
            let model = Self.makeSyntheticModel(featIn: 16, dModel: 16)
            model.prepareCPUDecoder()
            let failingStub = FailingStubCoreMLEncoder(featureDimension: 16, dModel: 16)

            let engine = YoozSTTEngine.shared
            await engine.setBackend(.parakeet)
            engine.installModelForTesting(
                model,
                language: .english,
                coreMLEncoder: failingStub,
                encoderBackendPolicy: .auto
            )

            let client = YoozEngineClient(transport: InProcessTransport())
            let initialStatus = try await client.stt.status()
            XCTAssertEqual(initialStatus.encoderBackend, "coreml_ane")
            XCTAssertEqual(engine.activeEncoderBackendLabel, "coreml_ane")

            let clip1s = [Float](repeating: 0.01, count: 16_000)

            // First request hits failing stub, detaches it, and succeeds via MLX fallback.
            _ = try await engine.batchTranscribeText(samples: clip1s, mode: .normal, language: .english)
            XCTAssertEqual(failingStub.encodeCallCount, 1)
            XCTAssertEqual(engine.activeEncoderBackendLabel, "mlx_gpu")
            let afterFailureStatus = try await client.stt.status()
            XCTAssertEqual(afterFailureStatus.encoderBackend, "mlx_gpu")

            // Second request goes straight to MLX without calling the broken stub again.
            _ = try await engine.batchTranscribeText(samples: clip1s, mode: .normal, language: .english)
            XCTAssertEqual(
                failingStub.encodeCallCount,
                1,
                "Detached Core ML encoder must not be called again on subsequent requests"
            )

            // Explicit .coreml policy must still throw rather than silently falling back.
            let strictStub = FailingStubCoreMLEncoder(featureDimension: 16, dModel: 16)
            engine.installModelForTesting(
                model,
                language: .english,
                coreMLEncoder: strictStub,
                encoderBackendPolicy: .coreml
            )
            do {
                _ = try await engine.batchTranscribeText(samples: clip1s, mode: .normal, language: .english)
                XCTFail("Expected .coreml policy to rethrow runtime Core ML prediction error")
            } catch is FailingStubCoreMLEncoder.StubError {
                XCTAssertEqual(strictStub.encodeCallCount, 1)
            }
        }
    }

    // MARK: - 9. Background Warmup Attach & Stale-ID Guard

    func testBackgroundCoreMLWarmupAttachesForMatchingIDAndIgnoresStaleID() async throws {
        try await Device.withDefaultDevice(.cpu) {
            let model = Self.makeSyntheticModel(featIn: 16, dModel: 16)
            let engine = YoozSTTEngine.shared
            await engine.setBackend(.parakeet)

            // 1. Matching snapshot ID -> warmup runs and attaches encoder ("coreml_ane")
            let id1 = try XCTUnwrap(
                engine.installModelForTesting(model, language: .english, coreMLEncoder: nil, encoderBackendPolicy: .auto)
            )
            XCTAssertEqual(engine.activeEncoderBackendLabel, "mlx_gpu")

            let stub1 = RecordingStubCoreMLEncoder(featureDimension: 16, dModel: 16)
            let attachTask = engine.startBackgroundCoreMLWarmup(
                forModelID: id1,
                model: model
            ) {
                stub1
            }
            await attachTask.value
            XCTAssertEqual(stub1.warmupCount, 1)
            XCTAssertEqual(engine.activeEncoderBackendLabel, "coreml_ane")

            // 2. Stale snapshot ID -> warmup finishes but MUST NOT attach to newer loaded model
            let id2 = try XCTUnwrap(
                engine.installModelForTesting(model, language: .english, coreMLEncoder: nil, encoderBackendPolicy: .auto)
            )
            XCTAssertNotEqual(id1, id2)
            XCTAssertEqual(engine.activeEncoderBackendLabel, "mlx_gpu")

            let stub2 = RecordingStubCoreMLEncoder(featureDimension: 16, dModel: 16)
            let staleTask = engine.startBackgroundCoreMLWarmup(
                forModelID: id1,
                model: model
            ) {
                stub2
            }
            await staleTask.value
            XCTAssertEqual(stub2.warmupCount, 1)
            XCTAssertEqual(
                engine.activeEncoderBackendLabel,
                "mlx_gpu",
                "Background warmup for a superseded snapshot ID must not attach to the newer model"
            )
        }
    }

    // MARK: - 10. HuggingFace Repo ID, Snapshot Globs & Symlinked .mlmodelc Loading

    func testParakeetRepoIDAndModelGlobsMatchAllNestedCoreMLBundleFiles() throws {
        XCTAssertEqual(STTLanguage.english.huggingFaceID, "YoozLabs/parakeet-tdt-0.6b-v3")
        let repo = try XCTUnwrap(STTModelHFDownloader.repoID(for: .english))
        XCTAssertEqual(repo.namespace, "YoozLabs")
        XCTAssertEqual(repo.name, "parakeet-tdt-0.6b-v3")

        func matches(_ path: String) -> Bool {
            STTModelHFDownloader.modelGlobs.contains { glob in
                fnmatch(glob, path, 0) == 0
            }
        }

        let requiredFiles = [
            "config.json",
            "model.safetensors",
            "tokenizer.model",
            "tokenizer.vocab",
            "vocab.txt",
            "ParakeetEncoder.mlmodelc/coremldata.bin",
            "ParakeetEncoder.mlmodelc/metadata.json",
            "ParakeetEncoder.mlmodelc/model.mil",
            "ParakeetEncoder.mlmodelc/weights/weight.bin",
            "ParakeetEncoder.mlmodelc/analytics/coremldata.bin",
        ]
        for path in requiredFiles {
            XCTAssertTrue(matches(path), "modelGlobs must match \(path)")
        }

        // `HubClient.downloadSnapshot` passes directory entries from `/tree/main?recursive=true`
        // directly to `fnmatch(..., 0)`. Matching them would trigger a 404 GET on the directory.
        let excludedEntries = [
            "ParakeetEncoder.mlmodelc",
            "ParakeetEncoder.mlmodelc/analytics",
            "ParakeetEncoder.mlmodelc/weights",
            ".gitattributes",
            "README.md",
        ]
        for path in excludedEntries {
            XCTAssertFalse(matches(path), "modelGlobs must not match \(path)")
        }
    }

    func testCoreMLParakeetEncoderLoadsFromHuggingFaceSymlinkedSnapshot() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.resolvingSymlinksInPath()
            .appendingPathComponent("parakeet-hf-symlink-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }

        // Compile a minimal valid `.mlmodel` so `MLModel(contentsOf:)` exercises real
        // Core ML bundle parsing on `.cpuAndNeuralEngine` without needing a 1.2 GB weight file.
        let sourceModelURL = root.appendingPathComponent("TinyEncoder.mlmodel")
        try Self.minimalCoreMLModelData().write(to: sourceModelURL)
        let compiledSourceURL = try MLModel.compileModel(at: sourceModelURL).resolvingSymlinksInPath()

        let blobsDir = root.appendingPathComponent("models--YoozLabs--parakeet-tdt-0.6b-v3/blobs", isDirectory: true)
        let snapshotDir = root.appendingPathComponent(
            "models--YoozLabs--parakeet-tdt-0.6b-v3/snapshots/713fee0361d2abb07d039f6896fbe9e74663768f",
            isDirectory: true
        )
        let bundleDir = snapshotDir.appendingPathComponent(
            CoreMLParakeetEncoder.compiledModelFilename,
            isDirectory: true
        )
        try fm.createDirectory(at: blobsDir, withIntermediateDirectories: true)
        try fm.createDirectory(at: bundleDir, withIntermediateDirectories: true)

        guard let enumerator = fm.enumerator(at: compiledSourceURL, includingPropertiesForKeys: [.isRegularFileKey]) else {
            XCTFail("Failed to enumerate compiled model directory")
            return
        }

        var blobCount = 0
        for case let fileURL as URL in enumerator {
            let values = try fileURL.resourceValues(forKeys: [.isRegularFileKey])
            guard values.isRegularFile == true else { continue }
            blobCount += 1
            let resolvedFile = fileURL.resolvingSymlinksInPath()
            let relPath = String(resolvedFile.path.dropFirst(compiledSourceURL.path.count + 1))
            let blobName = "etag-\(blobCount)"
            let blobURL = blobsDir.appendingPathComponent(blobName)
            try fm.copyItem(at: resolvedFile, to: blobURL)

            let symlinkURL = bundleDir.appendingPathComponent(relPath)
            try fm.createDirectory(at: symlinkURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            let depthFromSnapshots = 2 + relPath.split(separator: "/").count
            let relativeTarget = String(repeating: "../", count: depthFromSnapshots) + "blobs/\(blobName)"
            try fm.createSymbolicLink(atPath: symlinkURL.path, withDestinationPath: relativeTarget)
        }
        XCTAssertGreaterThan(blobCount, 0)

        let resolution = CoreMLParakeetEncoder.resolveArtifact(
            modelDirectory: snapshotDir,
            backend: .auto,
            environment: [:]
        )
        XCTAssertEqual(resolution, .compiled(bundleDir))

        let encoder = try CoreMLParakeetEncoder.loadIfAvailable(
            modelDirectory: snapshotDir,
            backend: .auto,
            environment: [:]
        )
        let loaded = try XCTUnwrap(encoder)
        XCTAssertEqual(loaded.modelURL.standardizedFileURL, bundleDir.standardizedFileURL)
    }

    private static func minimalCoreMLModelData() -> Data {
        func encodeVarint(_ value: UInt64) -> [UInt8] {
            var remaining = value
            var bytes: [UInt8] = []
            repeat {
                var byte = UInt8(remaining & 0x7f)
                remaining >>= 7
                if remaining != 0 { byte |= 0x80 }
                bytes.append(byte)
            } while remaining != 0
            return bytes
        }
        func fieldBytes(_ number: UInt64, _ payload: [UInt8]) -> [UInt8] {
            encodeVarint((number << 3) | 2) + encodeVarint(UInt64(payload.count)) + payload
        }
        func fieldString(_ number: UInt64, _ text: String) -> [UInt8] {
            fieldBytes(number, Array(text.utf8))
        }
        func fieldVarint(_ number: UInt64, _ value: UInt64) -> [UInt8] {
            encodeVarint((number << 3) | 0) + encodeVarint(value)
        }

        // Core ML NeuralNetwork v1 protobuf: input x (FLOAT32[1]) -> ReLU -> output y (FLOAT32[1])
        let arrayType = fieldVarint(1, 1) + fieldVarint(2, 65_568)
        let featureType = fieldBytes(5, arrayType)
        let inputDesc = fieldString(1, "x") + fieldBytes(3, featureType)
        let outputDesc = fieldString(1, "y") + fieldBytes(3, featureType)
        let description = fieldBytes(1, inputDesc) + fieldBytes(10, outputDesc)
        let activationParams = fieldBytes(10, [])
        let layer = fieldString(1, "relu") + fieldString(2, "x") + fieldString(3, "y") + fieldBytes(175, activationParams)
        let neuralNetwork = fieldBytes(1, layer)
        return Data(fieldVarint(1, 1) + fieldBytes(2, description) + fieldBytes(500, neuralNetwork))
    }
}
