// Qwen3C1OptInTests.swift
// YoozEngineInProcessTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import MLX
import MLXNN
@testable import Qwen3ASR
import Qwen3ASRMelFrontend
@testable import STTModule
import Tokenizers
import XCTest
@testable import YoozEngineClient
@testable import YoozEngineInProcess

/// ENG-501: Qwen3-ASR 1.7B Track C1 contextual prompting explicit opt-in
/// across wire, STTBackendID gate, YoozSTTEngine request-local resolver,
/// Qwen3ASRBackend, Qwen3ASRPipeline, InProcessTransport, and XPCTransport.
final class Qwen3C1OptInTests: XCTestCase {
    private static var checkpoint17BDir: URL {
        URL(
            fileURLWithPath:
                "/Volumes/S1/yooz/research/issue-12/models/hf_cache/hub/"
                + "models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/"
                + "a8379a2e2f9e313c9292cdf1af4055ab56d50d55"
        )
    }

    private final class AnonymousXPCService {
        let listener: NSXPCListener
        let delegate: XPCServiceListenerDelegate

        init(transport: InProcessTransport) {
            listener = NSXPCListener.anonymous()
            delegate = XPCServiceListenerDelegate {
                XPCServiceHandler(transport: transport)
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

    private final class LogCollector: @unchecked Sendable {
        private let lock = NSLock()
        private var lines: [String] = []

        func append(_ line: String) {
            lock.withLock { lines.append(line) }
        }

        func snapshot() -> [String] {
            lock.withLock { lines }
        }
    }

    private actor BatchObserver {
        private(set) var calls: [BatchSTTCallArguments] = []
        func record(_ args: BatchSTTCallArguments) {
            calls.append(args)
        }
    }

    private struct ObservedPromptCall: Sendable {
        let language: String?
        let effectiveConfig: Qwen3ASRContextPromptConfig
        let promptResult: Qwen3ASRContextPromptResult
        let echoFallbackUsed: Bool
    }

    private final class PromptObservationCollector: @unchecked Sendable {
        private let lock = NSLock()
        private var entries: [ObservedPromptCall] = []

        func append(_ entry: ObservedPromptCall) {
            lock.withLock { entries.append(entry) }
        }

        func snapshot() -> [ObservedPromptCall] {
            lock.withLock { entries }
        }
    }

    override func tearDown() async throws {
        await Qwen3ASRBackend.shared.installPipelineForTesting(nil)
        await Qwen3ASRBackend.shared.setContextPromptConfig(Qwen3ASRContextPromptConfig())
        await YoozSTTEngine.shared.setBackend(.parakeet)
        YoozSTTEngine.shared.stop()
        try await super.tearDown()
    }

    private func withEnvVars(
        _ overrides: [String: String?],
        _ body: () async throws -> Void
    ) async rethrows {
        let priors = overrides.keys.reduce(into: [String: String?]()) { acc, key in
            acc[key] = ProcessInfo.processInfo.environment[key]
        }
        defer {
            for (key, prior) in priors {
                if let prior {
                    setenv(key, prior, 1)
                } else {
                    unsetenv(key)
                }
            }
        }
        for (key, value) in overrides {
            if let value {
                setenv(key, value, 1)
            } else {
                unsetenv(key)
            }
        }
        try await body()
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
        // Pin embedTokens so EOS (<|im_end|> = 151645) strictly dominates dot
        // products on step 0 while residual projections stay zero, keeping
        // full encode+decode deterministic and sub-10ms on CPU.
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

    // MARK: - 1. EngineConfig & STTBackendID gate matrix

    func testQwenContextPromptingKillSwitchAndBackendGate() {
        XCTAssertFalse(EngineConfig.qwenContextPromptingEnabled(environment: [:]))
        XCTAssertFalse(
            EngineConfig.qwenContextPromptingEnabled(environment: ["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED": "1"])
        )

        for offValue in ["0", "false", "no", "off", " 0 ", " OFF "] {
            XCTAssertTrue(
                EngineConfig.isQwenContextPromptingVetoed(
                    environment: ["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED": offValue]
                ),
                "Expected veto for '\(offValue)'"
            )
            XCTAssertTrue(
                EngineConfig.isQwenContextPromptingVetoed(
                    environment: ["YOOZ_ASR_BIASING_ENABLED": offValue]
                ),
                "Expected global veto for '\(offValue)'"
            )
        }
        for nonVetoValue in [nil, "", "1", "true", "yes", "on"] {
            let env = nonVetoValue.map {
                [
                    "YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED": $0,
                    "YOOZ_ASR_BIASING_ENABLED": $0,
                ]
            } ?? [:]
            XCTAssertFalse(EngineConfig.isQwenContextPromptingVetoed(environment: env))
        }

        let ctx = STTContext(hotwords: ["NEMAR", "نيمار", "ClickHouse"], domainHint: "tech", sessionGeneration: 4)
        let speechPCM = [Float](repeating: 0.05, count: 4_800)
        let silencePCM = [Float](repeating: 0.0, count: 4_800)

        // Authorized languages: EN, AR, FA with explicit qwen_batch_context intent.
        for lang in [STTModule.STTLanguage.english, .arabic, .persian] {
            XCTAssertTrue(
                STTBackendID.qwen3ASRPreview.asrBiasingEnabled(
                    language: lang,
                    context: ctx,
                    biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent,
                    environment: [:]
                )
            )
            let resolved = YoozSTTEngine.resolveQwenBatchPromptConditioning(
                backend: .qwen3ASRPreview,
                language: lang,
                samples: speechPCM,
                context: ctx,
                biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent,
                environment: [:]
            )
            XCTAssertEqual(
                resolved?.promptConfig,
                Qwen3ASRContextPromptConfig(
                    enabled: true,
                    style: .terseVocab,
                    maxHotwords: 20,
                    maxPromptTokens: 128,
                    silenceRMSThreshold: 1e-4,
                    enableEchoVerificationGuard: true
                )
            )
        }

        // Unsupported Qwen language -> false/nil.
        XCTAssertFalse(
            STTBackendID.qwen3ASRPreview.asrBiasingEnabled(
                language: .french,
                context: ctx,
                biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent,
                environment: [:]
            )
        )
        XCTAssertNil(
            YoozSTTEngine.resolveQwenBatchPromptConditioning(
                backend: .qwen3ASRPreview,
                language: .french,
                samples: speechPCM,
                context: ctx,
                biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent,
                environment: [:]
            )
        )

        // Missing, unknown, or en_ptt_final intent on Qwen -> false/nil (even when env=1).
        let envOn = ["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED": "1", "YOOZ_ASR_BIASING_ENABLED": "1"]
        for intent in [nil, "unknown_intent", BatchSTTRequest.enPTTFinalBiasingIntent] {
            XCTAssertFalse(
                STTBackendID.qwen3ASRPreview.asrBiasingEnabled(
                    language: .english,
                    context: ctx,
                    biasingIntent: intent,
                    environment: envOn
                )
            )
            XCTAssertNil(
                YoozSTTEngine.resolveQwenBatchPromptConditioning(
                    backend: .qwen3ASRPreview,
                    language: .english,
                    samples: speechPCM,
                    context: ctx,
                    biasingIntent: intent,
                    environment: envOn
                )
            )
        }

        // qwen_batch_context on Parakeet, FastConformer, Apple STT -> false/nil.
        for otherBackend in [STTModule.STTBackendID.parakeet, .fastConformer, .appleSTT] {
            XCTAssertFalse(
                otherBackend.asrBiasingEnabled(
                    language: .english,
                    context: ctx,
                    biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent,
                    environment: [:]
                )
            )
            XCTAssertNil(
                YoozSTTEngine.resolveQwenBatchPromptConditioning(
                    backend: otherBackend,
                    language: .english,
                    samples: speechPCM,
                    context: ctx,
                    biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent,
                    environment: [:]
                )
            )
        }

        // Kill-switches veto qwen_batch_context.
        for vetoEnv in [
            ["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED": "0"],
            ["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED": "false"],
            ["YOOZ_ASR_BIASING_ENABLED": "0"],
            ["YOOZ_ASR_BIASING_ENABLED": "off"],
        ] {
            XCTAssertFalse(
                STTBackendID.qwen3ASRPreview.asrBiasingEnabled(
                    language: .english,
                    context: ctx,
                    biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent,
                    environment: vetoEnv
                )
            )
            XCTAssertNil(
                YoozSTTEngine.resolveQwenBatchPromptConditioning(
                    backend: .qwen3ASRPreview,
                    language: .english,
                    samples: speechPCM,
                    context: ctx,
                    biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent,
                    environment: vetoEnv
                )
            )
        }

        // Empty hotwords, empty audio, and digital silence (RMS < 1e-4) -> nil.
        XCTAssertFalse(
            STTBackendID.qwen3ASRPreview.asrBiasingEnabled(
                language: .english,
                context: STTContext(hotwords: ["  ", "\n"]),
                biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent,
                environment: [:]
            )
        )
        XCTAssertNil(
            YoozSTTEngine.resolveQwenBatchPromptConditioning(
                backend: .qwen3ASRPreview,
                language: .english,
                samples: [],
                context: ctx,
                biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent,
                environment: [:]
            )
        )
        XCTAssertNil(
            YoozSTTEngine.resolveQwenBatchPromptConditioning(
                backend: .qwen3ASRPreview,
                language: .english,
                samples: silencePCM,
                context: ctx,
                biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent,
                environment: [:]
            )
        )
    }

    // MARK: - 2. InProcessTransport + XPCTransport forwarding & zero-log redaction

    func testInProcessAndXPCForwardQwenBatchContextWithoutLeakingVocabulary() async throws {
        let observer = BatchObserver()
        let logs = LogCollector()
        let transport = InProcessTransport(
            batchContextObserver: { args in await observer.record(args) },
            batchRunner: { args in
                SDKTranscriptionResult(
                    text: "ok-\(args.languageCode)",
                    finalized: "ok-\(args.languageCode)",
                    draft: "",
                    language: args.languageCode,
                    tokens: nil
                )
            },
            logSink: { logs.append($0) }
        )

        let service = AnonymousXPCService(transport: transport)
        defer { service.invalidate() }
        let client = service.makeClient()

        let secretEN = "CANARY_QWEN_EN_NEMAR"
        let secretAR = "نيمار_عربي_سري"
        let secretFA = "فست_ای_پی_آی_سري"
        let secretDomain = "CANARY_QWEN_DOMAIN_SECRET"

        let enResult = try await client.stt.transcribe(
            audioSamples: [0.05, -0.05, 0.05],
            language: .english,
            mode: .normal,
            context: STTContext(hotwords: [secretEN], domainHint: secretDomain, sessionGeneration: 9),
            biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
        )
        XCTAssertEqual(enResult.text, "ok-en")

        let arResult = try await client.stt.transcribe(
            audioSamples: [0.05, -0.05, 0.05],
            language: .arabic,
            mode: .normal,
            context: STTContext(hotwords: [secretAR], domainHint: secretDomain, sessionGeneration: 9),
            biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
        )
        XCTAssertEqual(arResult.text, "ok-ar")

        let faResult = try await client.stt.transcribe(
            audioSamples: [0.05, -0.05, 0.05],
            language: .persian,
            mode: .normal,
            context: STTContext(hotwords: [secretFA], domainHint: secretDomain, sessionGeneration: 9),
            biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
        )
        XCTAssertEqual(faResult.text, "ok-fa")

        let calls = await observer.calls
        XCTAssertEqual(calls.count, 3)
        for call in calls {
            XCTAssertEqual(call.biasingIntent, BatchSTTRequest.qwenBatchContextBiasingIntent)
            XCTAssertEqual(call.context?.domainHint, secretDomain)
        }

        let capturedLogs = logs.snapshot()
        XCTAssertTrue(
            capturedLogs.contains {
                $0.contains("stt.batch.enter") && $0.contains("intent=qwen_batch_context")
            },
            "Expected redacted intent=qwen_batch_context log, got: \(capturedLogs)"
        )
        for line in capturedLogs {
            for secret in [secretEN, secretAR, secretFA, secretDomain] {
                XCTAssertFalse(line.contains(secret), "Log leaked secret '\(secret)': \(line)")
            }
        }
    }

    // MARK: - 3. End-to-end InProcessTransport -> YoozSTTEngine -> Qwen3ASRBackend -> Qwen3ASRPipeline

    func testInProcessQwen3C1OptInConditioningGatingSilenceKillSwitchAndZeroStateMutation() async throws {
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

        let observations = PromptObservationCollector()
        pipeline.promptObservationHook = { language, effectiveConfig, promptResult, echoFallbackUsed in
            observations.append(
                ObservedPromptCall(
                    language: language,
                    effectiveConfig: effectiveConfig,
                    promptResult: promptResult,
                    echoFallbackUsed: echoFallbackUsed
                )
            )
        }

        let dummyModelDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("qwen3-c1-inproc-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dummyModelDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dummyModelDir) }

        try await withEnvVars([
            "YOOZ_QWEN3_ASR_DIR": dummyModelDir.path,
            "YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED": nil,
            "YOOZ_ASR_BIASING_ENABLED": nil,
        ]) {
            await YoozSTTEngine.shared.setBackend(.qwen3ASRPreview)
            await Qwen3ASRBackend.shared.setContextPromptConfig(Qwen3ASRContextPromptConfig())
            await Qwen3ASRBackend.shared.installPipelineForTesting(pipeline, modelDirectory: dummyModelDir)

            let client = YoozEngineClient.inProcess()
            try await client.connect()

            let speechPCM = (0..<4_800).map { i in 0.1 * sin(Float(i) * 0.1) }
            let silencePCM = [Float](repeating: 0.0, count: 4_800)
            let manyHotwords = (1...25).map { "Hotword\($0)" }
            let enContext = STTContext(hotwords: manyHotwords, domainHint: "engineering", sessionGeneration: 1)
            let arContext = STTContext(hotwords: ["نيمار", "كليكهاوس"], domainHint: "tech", sessionGeneration: 2)
            let faContext = STTContext(
                hotwords: ["فست\u{200C}ای\u{200C}پی\u{200C}آی", "نيمار"],
                domainHint: "tech",
                sessionGeneration: 3
            )

            // (a) Authorized EN, AR, FA with qwen_batch_context -> terse_vocab, K<=20, <=128 tokens, echo-guard ON.
            try await Device.withDefaultDevice(.cpu) {
                let enResult = try await client.stt.transcribe(
                    audioSamples: speechPCM,
                    language: .english,
                    mode: .normal,
                    context: enContext,
                    biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
                )
                XCTAssertEqual(enResult.language, "en")

                let arResult = try await client.stt.transcribe(
                    audioSamples: speechPCM,
                    language: .arabic,
                    mode: .normal,
                    context: arContext,
                    biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
                )
                XCTAssertEqual(arResult.language, "ar")

                let faResult = try await client.stt.transcribe(
                    audioSamples: speechPCM,
                    language: .persian,
                    mode: .normal,
                    context: faContext,
                    biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
                )
                XCTAssertEqual(faResult.language, "fa")
            }

            // Shared backend config must NEVER be mutated by request-local opt-in.
            let sharedCfgAfterOptIn = await Qwen3ASRBackend.shared.currentContextPromptConfig
            XCTAssertFalse(sharedCfgAfterOptIn.enabled)
            let sharedEnabledAfterOptIn = await Qwen3ASRBackend.shared.qwenContextPromptingEnabled
            XCTAssertFalse(sharedEnabledAfterOptIn)

            // (b) Missing intent, unknown intent, en_ptt_final intent, digital silence, and kill-switches -> K=0.
            try await Device.withDefaultDevice(.cpu) {
                _ = try await client.stt.transcribe(
                    audioSamples: speechPCM,
                    language: .english,
                    mode: .normal,
                    context: enContext,
                    biasingIntent: nil
                )
                _ = try await client.stt.transcribe(
                    audioSamples: speechPCM,
                    language: .english,
                    mode: .normal,
                    context: enContext,
                    biasingIntent: "unknown_intent"
                )
                _ = try await client.stt.transcribe(
                    audioSamples: speechPCM,
                    language: .english,
                    mode: .normal,
                    context: enContext,
                    biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
                )
                let silRes = try await client.stt.transcribe(
                    audioSamples: silencePCM,
                    language: .english,
                    mode: .normal,
                    context: enContext,
                    biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
                )
                XCTAssertEqual(silRes.text, "")
            }

            await withEnvVars(["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED": "0"]) {
                _ = try? await Device.withDefaultDevice(.cpu) {
                    try await client.stt.transcribe(
                        audioSamples: speechPCM,
                        language: .english,
                        mode: .normal,
                        context: enContext,
                        biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
                    )
                }
            }
            await withEnvVars(["YOOZ_ASR_BIASING_ENABLED": "0"]) {
                _ = try? await Device.withDefaultDevice(.cpu) {
                    try await client.stt.transcribe(
                        audioSamples: speechPCM,
                        language: .english,
                        mode: .normal,
                        context: enContext,
                        biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
                    )
                }
            }
            // Env=1 alone must NEVER authorize a request lacking qwen_batch_context.
            await withEnvVars(["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED": "1", "YOOZ_ASR_BIASING_ENABLED": "1"]) {
                _ = try? await Device.withDefaultDevice(.cpu) {
                    try await client.stt.transcribe(
                        audioSamples: speechPCM,
                        language: .english,
                        mode: .normal,
                        context: enContext,
                        biasingIntent: nil
                    )
                }
            }

            let recorded = observations.snapshot()
            XCTAssertEqual(recorded.count, 10)

            // First 3: EN, AR, FA opted in.
            for (idx, expectedLang) in ["English", "Arabic", "Persian"].enumerated() {
                let obs = recorded[idx]
                XCTAssertEqual(obs.language, expectedLang)
                XCTAssertTrue(obs.effectiveConfig.enabled)
                XCTAssertEqual(obs.effectiveConfig.style, .terseVocab)
                XCTAssertEqual(obs.effectiveConfig.maxHotwords, 20)
                XCTAssertEqual(obs.effectiveConfig.maxPromptTokens, 128)
                XCTAssertTrue(obs.effectiveConfig.enableEchoVerificationGuard)
                XCTAssertFalse(obs.promptResult.systemContent.isEmpty)
                XCTAssertGreaterThan(obs.promptResult.includedTerms.count, 0)
                XCTAssertLessThanOrEqual(obs.promptResult.includedTerms.count, 20)
                XCTAssertLessThanOrEqual(obs.promptResult.tokenCount, 128)
            }

            // Remaining 7: nil, unknown, en_ptt_final, silence, QWEN=0, GLOBAL=0, ENV=1-no-intent -> exact K=0.
            for idx in 3..<10 {
                let obs = recorded[idx]
                XCTAssertFalse(obs.effectiveConfig.enabled, "Call \(idx) must stay unconditioned")
                XCTAssertEqual(obs.promptResult.systemContent, "", "Call \(idx) must produce K=0 empty systemContent")
                XCTAssertTrue(obs.promptResult.includedTerms.isEmpty)
                XCTAssertEqual(obs.promptResult.tokenCount, 0)
                XCTAssertFalse(obs.echoFallbackUsed)
            }
        }
    }
}
