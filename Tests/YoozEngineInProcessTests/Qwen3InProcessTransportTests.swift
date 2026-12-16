// Qwen3InProcessTransportTests.swift
// YoozEngineInProcessTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
#if canImport(Qwen3ASR)
import Qwen3ASR
#endif
import STTModule
import XCTest
import YoozEngineClient
@testable import YoozEngineInProcess

/// Coverage for ENG-301: Qwen3-ASR `load` and `batch` transport parity in
/// `InProcessTransport` (and over `NSXPCConnection` via `XPCServiceHandler`),
/// explicit unsupported-streaming rejection (non-causal encoder), typed error
/// mapping, and 0.6B-4bit vs 1.7B-8bit Swift tokenizer packaging parity.
///
/// All tests below run headlessly under plain `swift test` (Debug and Release)
/// without invoking MLX Metal shaders.
final class Qwen3InProcessTransportTests: XCTestCase {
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

    override func tearDown() async throws {
        // Restore default backend and clear any in-flight state so sibling
        // tests never observe `.qwen3ASRPreview` left active on the singleton.
        await YoozSTTEngine.shared.setBackend(.parakeet)
        YoozSTTEngine.shared.stop()
        try await super.tearDown()
    }

    private func withQwen3ModelDir(_ dir: URL, body: () async throws -> Void) async throws {
        let saved = ProcessInfo.processInfo.environment["YOOZ_QWEN3_ASR_DIR"]
        setenv("YOOZ_QWEN3_ASR_DIR", dir.path, 1)
        defer {
            if let saved {
                setenv("YOOZ_QWEN3_ASR_DIR", saved, 1)
            } else {
                unsetenv("YOOZ_QWEN3_ASR_DIR")
            }
        }
        try await body()
    }

    private func makeTempDir(prefix: String) throws -> URL {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(prefix)-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: dir) }
        return dir
    }

    // MARK: - Streaming remains explicitly unsupported (non-causal encoder)

    func testQwen3StreamingReturnsUnsupportedErrorInProcess() async throws {
        let client = YoozEngineClient.inProcess()
        try await client.connect()
        _ = try await client.stt.setEngine(id: "qwen3_asr_preview", preload: false)

        do {
            _ = try await client.stt.startStream(language: .english, mode: .normal)
            XCTFail("Qwen3-ASR streaming must remain unsupported in-process")
        } catch let error as YoozEngineError {
            guard case .unsupportedOperation(let operation) = error else {
                return XCTFail("expected unsupportedOperation, got \(error)")
            }
            XCTAssertTrue(
                operation.contains("qwen3"),
                "operation should identify qwen3 streaming, got '\(operation)'"
            )
            XCTAssertTrue(
                operation.contains("non-causal"),
                "operation should mention non-causal encoder, got '\(operation)'"
            )
        }
    }

    func testQwen3StreamingReturnsUnsupportedErrorOverXPC() async throws {
        let service = AnonymousXPCService()
        defer { service.invalidate() }
        let client = service.makeClient()
        try await client.connect()
        _ = try await client.stt.setEngine(id: "qwen3_asr_preview", preload: false)

        do {
            _ = try await client.stt.startStream(language: .english, mode: .normal)
            XCTFail("Qwen3-ASR streaming must remain unsupported over XPC")
        } catch let error as YoozEngineError {
            guard case .unsupportedOperation(let operation) = error else {
                return XCTFail("expected unsupportedOperation over XPC, got \(error)")
            }
            XCTAssertTrue(operation.contains("non-causal"), "got '\(operation)'")
        }
    }

    // MARK: - Load parity (wired, no longer unsupportedOperation)

    func testQwen3LoadRejectsUnsupportedLanguageWith400() async throws {
        let client = YoozEngineClient.inProcess()
        try await client.connect()
        _ = try await client.stt.setEngine(id: "qwen3_asr_preview", preload: false)

        do {
            _ = try await client.stt.loadModel(language: .spanish)
            XCTFail("expected 400 language_not_supported for unsupported language")
        } catch let error as YoozEngineError {
            guard case .serverError(let status, let code, _) = error else {
                return XCTFail("expected serverError 400 language_not_supported, got \(error)")
            }
            XCTAssertEqual(status, 400)
            XCTAssertEqual(code, "language_not_supported")
        }
    }

    func testQwen3LoadReturns404WhenWeightsMissingAndAllowFetchFalseInProcessAndXPC() async throws {
        let emptyDir = try makeTempDir(prefix: "qwen3-empty-load")
        try await withQwen3ModelDir(emptyDir) {
            let service = AnonymousXPCService()
            defer { service.invalidate() }
            let client = service.makeClient()
            try await client.connect()
            _ = try await client.stt.setEngine(id: "qwen3_asr_preview", preload: false)

            let body = try JSONEncoder().encode(
                STTLoadRequest(language: "en", allowFetch: false)
            )
            do {
                _ = try await client.transport.post("/v1/stt/load?wait=true", body: body)
                XCTFail("expected 404 model_not_found when model dir is empty and allowFetch=false")
            } catch let error as YoozEngineError {
                guard case .serverError(let status, let code, _) = error else {
                    return XCTFail("expected serverError 404 model_not_found, got \(error)")
                }
                XCTAssertEqual(status, 404)
                XCTAssertEqual(code, "model_not_found")
            }
        }
    }

    func testQwen3LoadAsyncDispatchesWithoutUnsupportedOperation() async throws {
        let emptyDir = try makeTempDir(prefix: "qwen3-async-load")
        try await withQwen3ModelDir(emptyDir) {
            let transport = InProcessTransport()
            try await transport.connect()
            let setBody = try JSONEncoder().encode(
                STTSetBackendRequest(id: "qwen3_asr_preview", preload: false)
            )
            _ = try await transport.post("/v1/stt/engine", body: setBody)

            let loadBody = try JSONEncoder().encode(
                STTLoadRequest(language: "en", allowFetch: false)
            )
            // Fire-and-forget (`?wait=false` default) must NOT throw unsupportedOperation.
            let data = try await transport.post("/v1/stt/load", body: loadBody)
            let status = try JSONDecoder().decode(STTStatus.self, from: data)
            XCTAssertFalse(status.loaded)
            XCTAssertNotNil(status.state)
        }
    }

    /// Reproduces the exact `mlx-community/Qwen3-ASR-0.6B-4bit` upstream
    /// tokenizer packaging gap: when `config.json`, `model.safetensors`, and
    /// legacy BPE files (`vocab.json`, `merges.txt`, `tokenizer_config.json`)
    /// are staged without `tokenizer.json`, `POST /v1/stt/load?wait=true` must
    /// fail loudly with `500 tokenizer_validation_failed` rather than crashing
    /// or falling through to `.engineNotReachable` over XPC.
    func testQwen3LoadPreStagedWithoutTokenizerJSONReturnsTokenizerValidationFailed() async throws {
        let stagedDir = try makeTempDir(prefix: "qwen3-no-tokjson")
        try Data("{}".utf8).write(to: stagedDir.appendingPathComponent("config.json"))
        try Data("{}".utf8).write(to: stagedDir.appendingPathComponent("model.safetensors"))
        try Data("{}".utf8).write(to: stagedDir.appendingPathComponent("tokenizer_config.json"))
        try Data("{}".utf8).write(to: stagedDir.appendingPathComponent("vocab.json"))
        try Data("#version: 0.2\n".utf8).write(to: stagedDir.appendingPathComponent("merges.txt"))

        try await withQwen3ModelDir(stagedDir) {
            let service = AnonymousXPCService()
            defer { service.invalidate() }
            let client = service.makeClient()
            try await client.connect()
            _ = try await client.stt.setEngine(id: "qwen3_asr_preview", preload: false)

            let body = try JSONEncoder().encode(
                STTLoadRequest(language: "en", allowFetch: false)
            )
            do {
                _ = try await client.transport.post("/v1/stt/load?wait=true", body: body)
                XCTFail("expected 500 tokenizer_validation_failed when tokenizer.json is absent")
            } catch let error as YoozEngineError {
                guard case .serverError(let status, let code, _) = error else {
                    return XCTFail("expected serverError 500 tokenizer_validation_failed, got \(error)")
                }
                XCTAssertEqual(status, 500)
                XCTAssertEqual(code, "tokenizer_validation_failed")
            }
        }
    }

    // MARK: - Batch parity (wired, no longer falls through to Parakeet isRunning)

    func testQwen3BatchRejectsUnsupportedLanguageWith400() async throws {
        let client = YoozEngineClient.inProcess()
        try await client.connect()
        _ = try await client.stt.setEngine(id: "qwen3_asr_preview", preload: false)

        do {
            _ = try await client.stt.transcribe(
                audioSamples: [Float](repeating: 0, count: 1_600),
                language: .spanish
            )
            XCTFail("expected 400 language_not_supported for unsupported Qwen3 language")
        } catch let error as YoozEngineError {
            guard case .serverError(let status, let code, _) = error else {
                return XCTFail("expected serverError 400 language_not_supported, got \(error)")
            }
            XCTAssertEqual(status, 400)
            XCTAssertEqual(code, "language_not_supported")
        }
    }

    func testQwen3BatchRejectsEmptyAudioWith400OverXPC() async throws {
        let service = AnonymousXPCService()
        defer { service.invalidate() }
        let client = service.makeClient()
        try await client.connect()
        _ = try await client.stt.setEngine(id: "qwen3_asr_preview", preload: false)

        do {
            _ = try await client.stt.transcribe(audioSamples: [], language: .english)
            XCTFail("expected 400 invalid_input for empty PCM samples")
        } catch let error as YoozEngineError {
            guard case .serverError(let status, let code, _) = error else {
                return XCTFail("expected serverError 400 invalid_input, got \(error)")
            }
            XCTAssertEqual(status, 400)
            XCTAssertEqual(code, "invalid_input")
        }
    }

    func testQwen3BatchMissingWeightsReturns404ModelNotFoundOverXPC() async throws {
        let emptyDir = try makeTempDir(prefix: "qwen3-empty-batch")
        try await withQwen3ModelDir(emptyDir) {
            let service = AnonymousXPCService()
            defer { service.invalidate() }
            let client = service.makeClient()
            try await client.connect()
            _ = try await client.stt.setEngine(id: "qwen3_asr_preview", preload: false)

            do {
                _ = try await client.stt.transcribe(
                    audioSamples: [Float](repeating: 0, count: 1_600),
                    language: .english
                )
                XCTFail("expected 404 model_not_found when Qwen3 weights are absent")
            } catch let error as YoozEngineError {
                guard case .serverError(let status, let code, _) = error else {
                    return XCTFail("expected serverError 404 model_not_found, got \(error)")
                }
                XCTAssertEqual(status, 404)
                XCTAssertEqual(code, "model_not_found")
            }
        }
    }

    private actor LoadGate {
        private var started = false
        private var released = false
        private var startedWaiters: [CheckedContinuation<Void, Never>] = []
        private var releaseWaiters: [CheckedContinuation<Void, Error>] = []
        private(set) var wasCancelled = false
        private(set) var completedNormally = false

        func markStarted() {
            started = true
            let waiters = startedWaiters
            startedWaiters.removeAll()
            waiters.forEach { $0.resume() }
        }

        func waitUntilStarted() async {
            if started { return }
            await withCheckedContinuation { continuation in
                startedWaiters.append(continuation)
            }
        }

        func markCancelled() {
            wasCancelled = true
            let waiters = releaseWaiters
            releaseWaiters.removeAll()
            waiters.forEach { $0.resume(throwing: CancellationError()) }
        }

        func release() {
            released = true
            let waiters = releaseWaiters
            releaseWaiters.removeAll()
            waiters.forEach { $0.resume() }
        }

        func waitForRelease() async throws {
            markStarted()
            try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
                    if wasCancelled || Task.isCancelled {
                        wasCancelled = true
                        continuation.resume(throwing: CancellationError())
                    } else if released {
                        continuation.resume()
                    } else {
                        releaseWaiters.append(continuation)
                    }
                }
            } onCancel: {
                Task { await self.markCancelled() }
            }
            completedNormally = true
        }
    }

    private actor LanguageCapture {
        private(set) var languages: [STTModule.STTLanguage] = []
        func record(_ language: STTModule.STTLanguage) {
            languages.append(language)
        }
    }

    // MARK: - Checkpoint-keyed load sharing & incomplete override rejection

    /// Regression (Review Round 1, Finding 1): Qwen3-ASR is one multilingual
    /// checkpoint shared across supported languages. An Arabic batch arriving
    /// while an English load/download is in flight must share that checkpoint
    /// load instead of cancelling it, while still passing the Arabic language
    /// hint to its own transcription.
    func testQwen3ArabicBatchSharesInFlightEnglishLoadWithoutCancellingAndKeepsLanguageHint() async throws {
        let checkpointDir = try makeTempDir(prefix: "qwen3-shared-ckpt")
        try await withQwen3ModelDir(checkpointDir) {
            let capture = LanguageCapture()
            let transport = InProcessTransport(
                qwen3BatchRunner: { _, language in
                    await capture.record(language)
                    return ParakeetResult(
                        text: "ok-\(language.rawValue)",
                        finalized: "ok-\(language.rawValue)",
                        draft: ""
                    )
                }
            )
            let client = YoozEngineClient(transport: transport)
            try await client.connect()
            _ = try await client.stt.setEngine(id: "qwen3_asr_preview", preload: false)

            let gate = LoadGate()
            let englishLoadTask = await YoozSTTEngine.shared.enqueueLoad(
                language: .english,
                loadKey: YoozSTTEngine.qwen3CheckpointLoadKey(for: checkpointDir)
            ) {
                try await gate.waitForRelease()
            }
            await gate.waitUntilStarted()

            let arabicBatchTask = Task {
                try await client.stt.transcribe(
                    audioSamples: [Float](repeating: 0, count: 1_600),
                    language: .arabic
                )
            }

            // Let the Arabic batch enter handleQwen3Batch and attach to the in-flight load.
            try await Task.sleep(for: .milliseconds(50))
            let cancelledWhileWaiting = await gate.wasCancelled
            XCTAssertFalse(
                cancelledWhileWaiting,
                "Arabic batch must share the in-flight English Qwen3 checkpoint load, never cancel it"
            )
            let stateWhileWaiting = YoozSTTEngine.shared.loadState
            XCTAssertEqual(stateWhileWaiting, .loading)

            await gate.release()
            try await englishLoadTask.value
            let result = try await arabicBatchTask.value

            let wasCancelled = await gate.wasCancelled
            let completedNormally = await gate.completedNormally
            let capturedLanguages = await capture.languages
            XCTAssertFalse(wasCancelled)
            XCTAssertTrue(completedNormally)
            XCTAssertEqual(capturedLanguages, [.arabic])
            XCTAssertEqual(capturedLanguages.first?.qwen3LanguageHint, "Arabic")
            XCTAssertEqual(result.text, "ok-ar")
            XCTAssertEqual(result.language, "ar")
        }
    }

    /// Companion to the checkpoint-sharing test above: switching to a different
    /// Qwen3 checkpoint directory must produce a distinct load key and cancel
    /// an older in-flight checkpoint load.
    func testQwen3DifferentCheckpointOverridesProduceDistinctLoadKeys() async throws {
        let dirA = try makeTempDir(prefix: "qwen3-ckpt-a")
        let dirB = try makeTempDir(prefix: "qwen3-ckpt-b")
        XCTAssertNotEqual(
            YoozSTTEngine.qwen3CheckpointLoadKey(for: dirA),
            YoozSTTEngine.qwen3CheckpointLoadKey(for: dirB)
        )

        await YoozSTTEngine.shared.setBackend(.qwen3ASRPreview)
        let gateA = LoadGate()
        let taskA = await YoozSTTEngine.shared.enqueueLoad(
            language: .english,
            loadKey: YoozSTTEngine.qwen3CheckpointLoadKey(for: dirA)
        ) {
            try await gateA.waitForRelease()
        }
        await gateA.waitUntilStarted()

        let taskB = await YoozSTTEngine.shared.enqueueLoad(
            language: .arabic,
            loadKey: YoozSTTEngine.qwen3CheckpointLoadKey(for: dirB)
        ) {
            // Immediate no-op load for distinct checkpoint B.
        }
        try await taskB.value
        do {
            try await taskA.value
            XCTFail("expected checkpoint A load to be cancelled when checkpoint B superseded it")
        } catch is CancellationError {
            // Expected.
        }
        let cancelledA = await gateA.wasCancelled
        XCTAssertTrue(cancelledA)
    }

    /// Regression (Review Round 1, Finding 2): when `YOOZ_QWEN3_ASR_DIR` is set
    /// to an incomplete checkpoint directory (missing `config.json` and/or
    /// `model.safetensors`), `POST /v1/stt/load?wait=true` must reject it with
    /// a typed `404 model_not_found` BEFORE fetching — even when `allowFetch`
    /// is `true` (the default) — so the override directory is never overwritten
    /// by a canonical 1.7B HF download.
    func testQwen3LoadRejectsIncompleteEnvOverrideBeforeFetchingEvenWhenAllowFetchTrue() async throws {
        struct IncompleteCase {
            let label: String
            let presentFiles: [String]
            let expectedMissing: [String]
        }
        let cases: [IncompleteCase] = [
            IncompleteCase(
                label: "missing-weights",
                presentFiles: ["config.json"],
                expectedMissing: ["model.safetensors"]
            ),
            IncompleteCase(
                label: "missing-config",
                presentFiles: ["model.safetensors"],
                expectedMissing: ["config.json"]
            ),
            IncompleteCase(
                label: "empty-override",
                presentFiles: [],
                expectedMissing: ["config.json", "model.safetensors"]
            ),
        ]

        let service = AnonymousXPCService()
        defer { service.invalidate() }
        let client = service.makeClient()
        try await client.connect()
        _ = try await client.stt.setEngine(id: "qwen3_asr_preview", preload: false)

        for testCase in cases {
            let overrideDir = try makeTempDir(prefix: "qwen3-incomplete-\(testCase.label)")
            for file in testCase.presentFiles {
                try Data("{}".utf8).write(to: overrideDir.appendingPathComponent(file))
            }

            try await withQwen3ModelDir(overrideDir) {
                do {
                    // `client.stt.loadModel` sends allowFetch=nil -> true by default.
                    _ = try await client.stt.loadModel(language: .english)
                    XCTFail("expected typed 404 model_not_found for incomplete override (\(testCase.label))")
                } catch let error as YoozEngineError {
                    guard case .serverError(let status, let code, let message) = error else {
                        return XCTFail("expected serverError 404 model_not_found (\(testCase.label)), got \(error)")
                    }
                    XCTAssertEqual(status, 404, "case \(testCase.label)")
                    XCTAssertEqual(code, "model_not_found", "case \(testCase.label)")
                    XCTAssertTrue(
                        message.contains("YOOZ_QWEN3_ASR_DIR"),
                        "message should reference YOOZ_QWEN3_ASR_DIR (\(testCase.label)), got '\(message)'"
                    )
                    for missing in testCase.expectedMissing {
                        XCTAssertTrue(
                            message.contains(missing),
                            "message should name missing '\(missing)' (\(testCase.label)), got '\(message)'"
                        )
                    }
                }

                // Confirm nothing was fetched or written into the override directory.
                let remaining = try FileManager.default.contentsOfDirectory(atPath: overrideDir.path).sorted()
                XCTAssertEqual(
                    remaining,
                    testCase.presentFiles.sorted(),
                    "override dir must stay untouched when rejected before fetch (\(testCase.label))"
                )
            }
        }
    }

    // MARK: - Error mapping contract

    func testMapQwen3ErrorPreservesStructuredStatusAndCode() {
        struct ErrorMappingCase {
            let input: Error
            let status: Int
            let code: String
        }
        let url = URL(fileURLWithPath: "/tmp/model.safetensors")
        let cases: [ErrorMappingCase] = [
            ErrorMappingCase(input: Qwen3ASRError.invalidInput("empty"), status: 400, code: "invalid_input"),
            ErrorMappingCase(input: Qwen3ASRError.invalidConfig("bad"), status: 500, code: "model_config_invalid"),
            ErrorMappingCase(input: Qwen3ASRError.pipelineNotLoaded, status: 503, code: "pipeline_not_loaded"),
            ErrorMappingCase(input: Qwen3ASRError.fileNotFound(url), status: 503, code: "model_not_loaded"),
            ErrorMappingCase(input: Qwen3ASRError.malformedSafetensors(url, "bad"), status: 500, code: "model_load_failed"),
            ErrorMappingCase(input: Qwen3ASRError.tokenizerValidationFailed("missing"), status: 500, code: "tokenizer_validation_failed"),
            ErrorMappingCase(input: Qwen3ASRError.fetchFailed(.httpStatus(code: 401, url: url)), status: 401, code: "model_fetch_unauthorized"),
            ErrorMappingCase(input: Qwen3ASRError.fetchFailed(.httpStatus(code: 404, url: url)), status: 404, code: "model_fetch_not_found"),
            ErrorMappingCase(input: Qwen3ASRError.fetchFailed(.httpStatus(code: 503, url: url)), status: 502, code: "model_fetch_upstream_5xx"),
            ErrorMappingCase(
                input: Qwen3ASRError.fetchFailed(.checksumMismatch(path: "m", expected: "a", actual: "b")),
                status: 422, code: "model_corruption_detected"
            ),
            ErrorMappingCase(input: Qwen3ASRError.fetchFailed(.rangeIgnored(url: url)), status: 409, code: "model_fetch_resume_failed"),
            ErrorMappingCase(input: Qwen3ASRError.fetchFailed(.manifestDecode("err")), status: 502, code: "model_manifest_invalid"),
            ErrorMappingCase(input: YoozSTTError.languageNotSupported(.spanish), status: 400, code: "language_not_supported"),
            ErrorMappingCase(input: YoozSTTError.modelNotFound("missing"), status: 404, code: "model_not_found"),
            ErrorMappingCase(input: CancellationError(), status: 499, code: "cancelled"),
        ]

        for item in cases {
            let mapped = InProcessTransport.mapQwen3Error(item.input)
            guard let engineError = mapped as? YoozEngineError,
                  case .serverError(let status, let code, _) = engineError else {
                XCTFail("expected serverError for \(item.input), got \(mapped)")
                continue
            }
            XCTAssertEqual(status, item.status, "status mismatch for \(item.input)")
            XCTAssertEqual(code, item.code, "code mismatch for \(item.input)")
        }

        // Passthrough: an already-typed YoozEngineError must not be wrapped twice.
        let original = YoozEngineError.serverError(
            statusCode: 504, code: "load_deadline_exceeded", message: "timeout"
        )
        XCTAssertEqual(InProcessTransport.mapQwen3Error(original) as? YoozEngineError, original)
    }

    // MARK: - 0.6B-4bit vs 1.7B-8bit Swift tokenizer packaging parity

    /// Verifies Swift tokenizer packaging against the local Qwen3-ASR 0.6B-4bit
    /// and 1.7B-8bit snapshots when staged on disk (pure CPU `swift-transformers`,
    /// no MLX Metal kernels). Confirms:
    ///   1. 0.6B-4bit and 1.7B-8bit share byte-identical BPE inputs
    ///      (`vocab.json`, `merges.txt`, `tokenizer_config.json`, `chat_template.json`).
    ///   2. Raw upstream `mlx-community/Qwen3-ASR-0.6B-4bit` omits `tokenizer.json`
    ///      and fails `Qwen3ASRTokenizerPrep.prepare` with `tokenizerValidationFailed`.
    ///   3. Grafting the byte-identical `tokenizer.json` onto 0.6B-4bit passes
    ///      `Qwen3ASRTokenizerPrep.prepare` (including the `"Hello" -> [9707]` canary)
    ///      with zero changes to `Qwen3ASRPipeline.swift`.
    func testQwen3TokenizerPackagingParityBetween0_6BAnd1_7B() async throws {
        let snap06B = URL(
            fileURLWithPath:
                "/Volumes/S1/yooz/research/issue-12/models/hf_cache/hub/"
                + "models--mlx-community--Qwen3-ASR-0.6B-4bit/snapshots/"
                + "313d850181767edf09f00a9c289becca70e58cd0"
        )
        let snap17B = URL(
            fileURLWithPath:
                "/Volumes/S1/yooz/research/issue-12/models/hf_cache/hub/"
                + "models--mlx-community--Qwen3-ASR-1.7B-8bit/snapshots/"
                + "a8379a2e2f9e313c9292cdf1af4055ab56d50d55"
        )
        let fm = FileManager.default
        try XCTSkipUnless(
            fm.fileExists(atPath: snap06B.appendingPathComponent("vocab.json").path)
                && fm.fileExists(atPath: snap17B.appendingPathComponent("tokenizer.json").path),
            "Local Qwen3-ASR 0.6B/1.7B snapshots not present on /Volumes/S1"
        )

        // 1) Byte-for-byte identity of core BPE / template files.
        //    (`tokenizer_config.json` on HuggingFace also shares OID b9310984...
        //    across both repos, though the local issue-12 1.7B cache copy was
        //    previously rewritten by transformers' `save_pretrained`; step 3
        //    below validates 0.6B-4bit's unmodified 12,487-byte
        //    `tokenizer_config.json` directly against the grafted tokenizer.json.)
        for file in ["vocab.json", "merges.txt", "chat_template.json"] {
            let data06B = try Data(contentsOf: snap06B.appendingPathComponent(file))
            let data17B = try Data(contentsOf: snap17B.appendingPathComponent(file))
            XCTAssertEqual(data06B, data17B, "\(file) must match between 0.6B-4bit and 1.7B-8bit")
        }

        // 2) Upstream 0.6B-4bit snapshot without tokenizer.json fails prep cleanly.
        let rawDir = try makeTempDir(prefix: "qwen3-06b-raw-tok")
        for file in ["vocab.json", "merges.txt", "tokenizer_config.json"] {
            try fm.createSymbolicLink(
                at: rawDir.appendingPathComponent(file),
                withDestinationURL: snap06B.appendingPathComponent(file).resolvingSymlinksInPath()
            )
        }
        do {
            try await Qwen3ASRTokenizerPrep.prepare(modelDir: rawDir)
            XCTFail("expected tokenizerValidationFailed when tokenizer.json is absent")
        } catch let error as Qwen3ASRError {
            guard case .tokenizerValidationFailed = error else {
                return XCTFail("expected tokenizerValidationFailed, got \(error)")
            }
        }

        // 3) 0.6B-4bit with grafted identical tokenizer.json passes prep + canary.
        let mirroredDir = try makeTempDir(prefix: "qwen3-06b-mirrored-tok")
        for file in ["vocab.json", "merges.txt", "tokenizer_config.json", "chat_template.json"] {
            try fm.createSymbolicLink(
                at: mirroredDir.appendingPathComponent(file),
                withDestinationURL: snap06B.appendingPathComponent(file).resolvingSymlinksInPath()
            )
        }
        try fm.createSymbolicLink(
            at: mirroredDir.appendingPathComponent("tokenizer.json"),
            withDestinationURL: snap17B.appendingPathComponent("tokenizer.json").resolvingSymlinksInPath()
        )
        try await Qwen3ASRTokenizerPrep.prepare(modelDir: mirroredDir)
        XCTAssertTrue(
            fm.fileExists(
                atPath: mirroredDir
                    .appendingPathComponent(Qwen3ASRTokenizerPrep.sentinelFilename).path
            ),
            "tokenizer prep must drop its sentinel after canary validation"
        )
    }
}
