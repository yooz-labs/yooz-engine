// Qwen3ASRC1OptInRouteTests.swift
// YoozEngineTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import MLX
import MLXNN
@testable import STTModule
import Tokenizers
import XCTest
@testable import YoozEngine
import YoozEngineWire

/// ENG-501 loopback `APIServer` `/v1/stt/batch` route tests for Qwen3-ASR C1
/// explicit opt-in (`biasingIntent = "qwen_batch_context"`), kill-switches,
/// digital-silence suppression, and zero cross-request state mutation.
final class Qwen3ASRC1OptInRouteTests: XCTestCase {
    @MainActor private var activeServer: APIServer?

    override func tearDown() async throws {
        let server = await MainActor.run {
            let current = activeServer
            activeServer = nil
            return current
        }
        if let server {
            await server.stop()
        }
        await Qwen3ASRBackend.shared.installPipelineForTesting(nil)
        await Qwen3ASRBackend.shared.setContextPromptConfig(Qwen3ASRContextPromptConfig())
        await YoozSTTEngine.shared.setBackend(.parakeet)
        try await super.tearDown()
    }
    private static var checkpoint17BDir: URL {
        URL(
            fileURLWithPath:
                "/Volumes/S1/yooz/research/issue-12/models/hf_cache/hub/"
                + "models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/"
                + "a8379a2e2f9e313c9292cdf1af4055ab56d50d55"
        )
    }

    private struct ObservedPromptCall: Sendable {
        let language: String?
        let effectiveConfig: Qwen3ASRContextPromptConfig
        let promptResult: Qwen3ASRContextPromptResult
    }

    private final class ObservationCollector: @unchecked Sendable {
        private let lock = NSLock()
        private var entries: [ObservedPromptCall] = []

        func append(_ entry: ObservedPromptCall) {
            lock.withLock { entries.append(entry) }
        }

        func snapshot() -> [ObservedPromptCall] {
            lock.withLock { entries }
        }
    }

    private static func makeEOSFastPipeline(
        tokenizer: any Tokenizers.Tokenizer,
        modelConfig: Qwen3ASRFullConfig
    ) throws -> Qwen3ASRPipeline {
        let vocabSize = 151_936
        let hiddenSize = 16
        let smallConfig = Qwen3ASRFullConfig(
            audio: Qwen3ASRConfig(
                numMelBins: 128,
                encoderLayers: 1,
                encoderAttentionHeads: 2,
                encoderFFNDim: 32,
                dModel: 16,
                downsampleHiddenSize: 16,
                outputDim: hiddenSize,
                maxSourcePositions: 64,
                nWindow: 25,
                nWindowInfer: 200,
                convChunkSize: 50
            ),
            text: Qwen3ASRTextConfig(
                vocabSize: vocabSize,
                hiddenSize: hiddenSize,
                intermediateSize: 32,
                numHiddenLayers: 1,
                numAttentionHeads: 2,
                numKeyValueHeads: 1,
                headDim: 8,
                maxPositionEmbeddings: 512,
                rmsNormEps: 1e-6,
                ropeTheta: 10_000.0,
                tieWordEmbeddings: true,
                attentionBias: false
            ),
            audioTokenId: modelConfig.audioTokenId,
            audioStartTokenId: modelConfig.audioStartTokenId,
            audioEndTokenId: modelConfig.audioEndTokenId,
            supportLanguages: modelConfig.supportLanguages,
            quantBits: nil,
            quantGroupSize: nil
        )
        let pipeline = Qwen3ASRPipeline(
            config: smallConfig,
            modelDirectory: FileManager.default.temporaryDirectory,
            melFrontend: MelFrontend(config: .qwen3ASR),
            tokenizer: tokenizer,
            contextPromptConfig: Qwen3ASRContextPromptConfig()
        )
        let eosID = 151_645
        var embedRows = [Float](repeating: 1.0, count: vocabSize * hiddenSize)
        let eosOffset = eosID * hiddenSize
        for col in 0..<hiddenSize {
            embedRows[eosOffset + col] = 10.0
        }
        let embedWeight = MLXArray(embedRows).reshaped(vocabSize, hiddenSize)
        let params = ModuleParameters.unflattened([
            "model.embed_tokens.weight": embedWeight,
            "model.norm.weight": MLXArray.ones([hiddenSize], dtype: .float32),
            "model.layers.0.self_attn.o_proj.weight": MLXArray.zeros([hiddenSize, hiddenSize], dtype: .float32),
            "model.layers.0.mlp.down_proj.weight": MLXArray.zeros([hiddenSize, 32], dtype: .float32),
        ])
        try pipeline.updateDecoderParametersForTesting(params)
        return pipeline
    }

    @MainActor
    func testLoopbackBatchRouteForwardsQwenBatchContextAndEnforcesGates() async throws {
        try Qwen3ASRTestEnvironment.skipUnlessSafeForTCC()
        let tokFile = Self.checkpoint17BDir.appendingPathComponent("tokenizer.json")
        let cfgFile = Self.checkpoint17BDir.appendingPathComponent("config.json")
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: tokFile.path)
                && FileManager.default.fileExists(atPath: cfgFile.path),
            "Qwen3-ASR tokenizer/config not available at \(Self.checkpoint17BDir.path)"
        )

        let tokenizer = try await AutoTokenizer.from(modelFolder: Self.checkpoint17BDir)
        let modelConfig = try Qwen3ASRFullConfig.load(from: cfgFile)
        let pipeline = try Device.withDefaultDevice(.cpu) {
            try Self.makeEOSFastPipeline(tokenizer: tokenizer, modelConfig: modelConfig)
        }
        let collector = ObservationCollector()
        pipeline.promptObservationHook = { language, effectiveConfig, promptResult, _ in
            collector.append(
                ObservedPromptCall(
                    language: language,
                    effectiveConfig: effectiveConfig,
                    promptResult: promptResult
                )
            )
        }

        let modelDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen3-c1-route-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        // Resolve HF cache relative symlinks before copying so config.json exists in temp modelDir.
        try FileManager.default.copyItem(
            at: cfgFile.resolvingSymlinksInPath(),
            to: modelDir.appendingPathComponent("config.json")
        )
        defer { try? FileManager.default.removeItem(at: modelDir) }

        let savedDir = ProcessInfo.processInfo.environment["YOOZ_QWEN3_ASR_DIR"]
        let savedQwen = ProcessInfo.processInfo.environment["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED"]
        let savedGlobal = ProcessInfo.processInfo.environment["YOOZ_ASR_BIASING_ENABLED"]
        setenv("YOOZ_QWEN3_ASR_DIR", modelDir.path, 1)
        unsetenv("YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED")
        unsetenv("YOOZ_ASR_BIASING_ENABLED")
        defer {
            if let savedDir {
                setenv("YOOZ_QWEN3_ASR_DIR", savedDir, 1)
            } else {
                unsetenv("YOOZ_QWEN3_ASR_DIR")
            }
            if let savedQwen {
                setenv("YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED", savedQwen, 1)
            } else {
                unsetenv("YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED")
            }
            if let savedGlobal {
                setenv("YOOZ_ASR_BIASING_ENABLED", savedGlobal, 1)
            } else {
                unsetenv("YOOZ_ASR_BIASING_ENABLED")
            }
        }

        await YoozSTTEngine.shared.setBackend(.qwen3ASRPreview)
        await Qwen3ASRBackend.shared.setContextPromptConfig(Qwen3ASRContextPromptConfig())
        await Qwen3ASRBackend.shared.installPipelineForTesting(pipeline, modelDirectory: modelDir)

        UniqueEnginePort.assignFreshPort()
        let server = APIServer()
        activeServer = server
        try await server.start()

        let baseURL = URL(string: "http://\(EngineConfig.host):\(EngineConfig.port)")!

        func postBatch(_ payload: BatchSTTRequest) async throws -> (HTTPURLResponse, String) {
            var req = URLRequest(url: baseURL.appendingPathComponent("/v1/stt/batch"))
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try JSONEncoder().encode(payload)
            let (data, resp) = try await URLSession.shared.data(for: req)
            let http = try XCTUnwrap(resp as? HTTPURLResponse)
            let body = String(data: data, encoding: .utf8) ?? "<non-utf8>"
            return (http, body)
        }

        let speechPCM = (0..<4_800).map { i in 0.1 * sin(Float(i) * 0.1) }
        let silencePCM = [Float](repeating: 0.0, count: 4_800)
        let ctx = STTContext(hotwords: ["NEMAR", "نيمار", "ClickHouse"], domainHint: "tech", sessionGeneration: 1)

        // Both aligned: false and aligned: true routes forward qwen_batch_context across EN, AR, FA.
        for (lang, aligned) in [("en", false), ("ar", true), ("fa", false)] {
            let (http, body) = try await postBatch(BatchSTTRequest(
                samples: speechPCM,
                language: lang,
                mode: "normal",
                aligned: aligned ? true : nil,
                context: ctx,
                biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
            ))
            XCTAssertEqual(http.statusCode, 200, "lang=\(lang) aligned=\(aligned) body=\(body)")
        }

        // Negative cases: missing intent, en_ptt_final, silence, and kill-switches.
        let (missingIntentResp, missingIntentBody) = try await postBatch(BatchSTTRequest(
            samples: speechPCM, language: "en", mode: "normal", aligned: nil, context: ctx, biasingIntent: nil
        ))
        XCTAssertEqual(missingIntentResp.statusCode, 200, "missingIntent body=\(missingIntentBody)")

        let (parakeetIntentResp, parakeetIntentBody) = try await postBatch(BatchSTTRequest(
            samples: speechPCM, language: "en", mode: "normal", aligned: true,
            context: ctx, biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
        ))
        XCTAssertEqual(parakeetIntentResp.statusCode, 200, "parakeetIntent body=\(parakeetIntentBody)")

        let (silenceResp, silenceBody) = try await postBatch(BatchSTTRequest(
            samples: silencePCM, language: "en", mode: "normal", aligned: nil,
            context: ctx, biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
        ))
        XCTAssertEqual(silenceResp.statusCode, 200, "silence body=\(silenceBody)")

        setenv("YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED", "0", 1)
        let (qwenOffResp, qwenOffBody) = try await postBatch(BatchSTTRequest(
            samples: speechPCM, language: "en", mode: "normal", aligned: nil,
            context: ctx, biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
        ))
        XCTAssertEqual(qwenOffResp.statusCode, 200, "qwenOff body=\(qwenOffBody)")
        unsetenv("YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED")

        setenv("YOOZ_ASR_BIASING_ENABLED", "0", 1)
        let (globalOffResp, globalOffBody) = try await postBatch(BatchSTTRequest(
            samples: speechPCM, language: "en", mode: "normal", aligned: nil,
            context: ctx, biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
        ))
        XCTAssertEqual(globalOffResp.statusCode, 200, "globalOff body=\(globalOffBody)")
        unsetenv("YOOZ_ASR_BIASING_ENABLED")

        let observed = collector.snapshot()
        XCTAssertEqual(observed.count, 8)
        guard observed.count == 8 else { return }
        for idx in 0..<3 {
            XCTAssertTrue(observed[idx].effectiveConfig.enabled)
            XCTAssertEqual(observed[idx].effectiveConfig.style, .terseVocab)
            XCTAssertEqual(observed[idx].effectiveConfig.maxHotwords, 20)
            XCTAssertEqual(observed[idx].effectiveConfig.maxPromptTokens, 128)
            XCTAssertTrue(observed[idx].effectiveConfig.enableEchoVerificationGuard)
            XCTAssertFalse(observed[idx].promptResult.systemContent.isEmpty)
        }
        for idx in 3..<8 {
            XCTAssertFalse(observed[idx].effectiveConfig.enabled)
            XCTAssertEqual(observed[idx].promptResult.systemContent, "")
        }

        let sharedCfg = await Qwen3ASRBackend.shared.currentContextPromptConfig
        XCTAssertFalse(sharedCfg.enabled)
    }
}
