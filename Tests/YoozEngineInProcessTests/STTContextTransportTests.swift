// STTContextTransportTests.swift
// YoozEngineInProcessTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import STTModule
import XCTest
@testable import YoozEngineClient
@testable import YoozEngineInProcess

/// End-to-end ENG-202 verification across `YoozEngineClient`,
/// `InProcessTransport`, `InProcessSTTStreamSession`, and `XPCTransport` /
/// `XPCServiceHandler` over real `NSXPCConnection`:
///
/// 1. Batch STT (`transcribe` + `batchTranscribeAligned`) `STTContext`
///    forwarding, cap validation, and legacy nil-omission.
/// 2. Prewarmed-stream binding (`open(context: nil)` -> `resetSession(gen: 1)`
///    -> `resetSession(gen: 2)` -> `resetSession(nil)`) with zero cross-session
///    context bleed and stale-partial flush.
/// 3. Multi-session isolation across concurrent streams and stale/duplicate
///    `sessionGeneration` rejection (409 `stale_session_generation`).
/// 4. Zero-log hotword & `domainHint` redaction across `InProcessTransport`,
///    `InProcessSTTStreamSession`, and `XPCServiceHandler`.
final class STTContextTransportTests: XCTestCase {

    override func tearDown() async throws {
        await YoozSTTEngine.shared.setBackend(.parakeet)
        YoozSTTEngine.shared.stop()
        try await super.tearDown()
    }

    private final class LogCollector: @unchecked Sendable {
        private let lock = NSLock()
        private var lines: [String] = []

        func append(_ line: String) {
            lock.lock()
            lines.append(line)
            lock.unlock()
        }

        func snapshot() -> [String] {
            lock.lock()
            defer { lock.unlock() }
            return lines
        }
    }

    private actor BatchObserver {
        private(set) var calls: [BatchSTTCallArguments] = []
        func record(_ args: BatchSTTCallArguments) {
            calls.append(args)
        }
    }

    private final class StreamBackendProbe: @unchecked Sendable {
        private let lock = NSLock()
        private(set) var audioContexts: [STTContext?] = []
        private(set) var resetContexts: [STTContext?] = []
        private(set) var finalizeContext: STTContext?
        private var sampleCountSinceReset = 0

        func makeBackend() -> InProcessSTTStreamSession.Backend {
            .custom(
                onAudio: { [self] samples, context in
                    lock.lock()
                    audioContexts.append(context)
                    sampleCountSinceReset += samples.count
                    let totalSamples = sampleCountSinceReset
                    lock.unlock()
                    let tag = Self.tag(context)
                    let text = "partial:\(tag):samples=\(totalSamples)"
                    return StreamingSTTResult(type: "partial", text: text, finalized: "", draft: text)
                },
                onReset: { [self] context in
                    lock.lock()
                    resetContexts.append(context)
                    sampleCountSinceReset = 0
                    lock.unlock()
                },
                onFinalize: { [self] context in
                    let totalSamples = lock.withLock {
                        finalizeContext = context
                        return sampleCountSinceReset
                    }
                    let tag = Self.tag(context)
                    let text = "final:\(tag):samples=\(totalSamples)"
                    return StreamingSTTResult(type: "final", text: text, finalized: text, draft: "")
                }
            )
        }

        private static func tag(_ context: STTContext?) -> String {
            guard let context else { return "none" }
            let gen = context.sessionGeneration.map(String.init) ?? "nil"
            let words = (context.hotwords ?? []).joined(separator: ",")
            let domain = context.domainHint ?? "nil"
            return "gen=\(gen)|words=\(words)|domain=\(domain)"
        }
    }

    // MARK: - Batch STT context resolution, sanitization, and XPC round-trip

    func testResolvedBatchSTTCallArgumentsForwardsAndSanitizesContext() throws {
        let overlong = String(repeating: "x", count: 60)
        let manyTerms = ["  ", "\n", "  \(overlong)  "] + (1 ... 60).map { "Term\($0)" }
        let raw = STTContext(
            hotwords: manyTerms,
            domainHint: "code_editor",
            sessionGeneration: 17
        )
        let request = BatchSTTRequest(
            samples: [0.1, -0.2, 0.3],
            language: "en",
            mode: "whispered",
            aligned: true,
            context: raw
        )
        let data = try JSONEncoder().encode(request)
        let resolved = try InProcessTransport.resolvedBatchSTTCallArguments(from: data)

        XCTAssertEqual(resolved.samples, [0.1, -0.2, 0.3])
        XCTAssertEqual(resolved.language, .english)
        XCTAssertEqual(resolved.mode, .whispered)
        XCTAssertTrue(resolved.aligned)
        XCTAssertEqual(resolved.context?.domainHint, "code_editor")
        XCTAssertEqual(resolved.context?.sessionGeneration, 17)
        XCTAssertEqual(resolved.context?.hotwords?.count, STTContext.maxHotwords)
        XCTAssertEqual(resolved.context?.hotwords?.first, String(repeating: "x", count: 40))
    }

    func testResolvedBatchSTTCallArgumentsOmittedContextForwardsAsNil() throws {
        let legacyJSON = #"{"samples":[0.25],"language":"en","mode":"normal"}"#
        let resolved = try InProcessTransport.resolvedBatchSTTCallArguments(from: Data(legacyJSON.utf8))
        XCTAssertNil(resolved.context)
        XCTAssertFalse(resolved.aligned)
    }

    func testBatchSTTContextEndToEndOverInProcessAndXPCWithZeroLogRedaction() async throws {
        let observer = BatchObserver()
        let logs = LogCollector()
        let transport = InProcessTransport(
            batchContextObserver: { args in
                await observer.record(args)
            },
            batchRunner: { args in
                SDKTranscriptionResult(
                    text: "ok-\(args.languageCode)",
                    finalized: "ok-\(args.languageCode)",
                    draft: "",
                    language: args.languageCode,
                    tokens: args.aligned ? [] : nil
                )
            },
            logSink: { line in
                logs.append(line)
            }
        )

        let listener = NSXPCListener.anonymous()
        let delegate = XPCServiceListenerDelegate {
            XPCServiceHandler(
                transport: transport,
                logSink: { line in logs.append(line) }
            )
        }
        listener.delegate = delegate
        listener.resume()
        defer { listener.invalidate() }

        let xpcClient = YoozEngineClient(
            transport: XPCTransport(
                connection: NSXPCConnection(listenerEndpoint: listener.endpoint)
            )
        )

        let secretWordA = "CANARY_BATCH_HOTWORD_ALPHA_771"
        let secretWordB = "CANARY_BATCH_HOTWORD_BETA_882"
        let secretDomain = "CANARY_BATCH_DOMAIN_993"
        let ctx1 = STTContext(
            hotwords: ["  \(secretWordA)  ", secretWordB],
            domainHint: secretDomain,
            sessionGeneration: 11
        )

        let batchResult = try await xpcClient.stt.transcribe(
            audioSamples: [0.1, 0.2, 0.3],
            language: .english,
            mode: .normal,
            context: ctx1,
            biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
        )
        XCTAssertEqual(batchResult.text, "ok-en")
        XCTAssertNil(batchResult.tokens)

        let alignedResult = try await xpcClient.stt.batchTranscribeAligned(
            audioSamples: [0.4, 0.5],
            language: .english,
            mode: .whispered,
            context: nil
        )
        XCTAssertEqual(alignedResult.text, "ok-en")
        XCTAssertEqual(alignedResult.tokens, [])

        let unknownIntentSecret = "SECRET_UNKNOWN_INTENT_4421"
        let thirdResult = try await xpcClient.stt.batchTranscribeAligned(
            audioSamples: [0.6],
            language: .french,
            mode: .normal,
            context: ctx1,
            biasingIntent: unknownIntentSecret
        )
        XCTAssertEqual(thirdResult.text, "ok-fr")

        let observed = await observer.calls
        XCTAssertEqual(observed.count, 3)
        XCTAssertEqual(observed[0].context?.hotwords, [secretWordA, secretWordB])
        XCTAssertEqual(observed[0].context?.domainHint, secretDomain)
        XCTAssertEqual(observed[0].context?.sessionGeneration, 11)
        XCTAssertEqual(observed[0].biasingIntent, "en_ptt_final")
        XCTAssertFalse(observed[0].aligned)
        XCTAssertNil(observed[1].context, "Second batch with nil context must not inherit first batch context")
        XCTAssertNil(observed[1].biasingIntent, "Second batch with nil intent must not inherit first batch intent")
        XCTAssertTrue(observed[1].aligned)
        XCTAssertEqual(observed[2].language, .french)
        XCTAssertEqual(observed[2].biasingIntent, unknownIntentSecret)

        // Verify zero-log redaction across both XPCServiceHandler and InProcessTransport.
        let capturedLogs = logs.snapshot()
        XCTAssertTrue(
            capturedLogs.contains {
                $0.contains("stt.batch.enter")
                    && $0.contains("intent=en_ptt_final")
                    && $0.contains("STTContext(hotwords: 2, gen: 11)")
            },
            "Expected redacted batch enter log with intent + hotword count + generation, got: \(capturedLogs)"
        )
        XCTAssertTrue(
            capturedLogs.contains { $0.contains("stt.batch.enter") && $0.contains("intent=other") },
            "Expected unknown intent to log as bounded tag 'other', got: \(capturedLogs)"
        )
        for line in capturedLogs {
            XCTAssertFalse(line.contains(secretWordA), "Log leaked hotword A: \(line)")
            XCTAssertFalse(line.contains(secretWordB), "Log leaked hotword B: \(line)")
            XCTAssertFalse(line.contains(secretDomain), "Log leaked domainHint: \(line)")
            XCTAssertFalse(line.contains(unknownIntentSecret), "Log leaked unknown biasingIntent: \(line)")
        }
    }

    func testBatchSTTBinaryWireAndExpectedBackendMatchOr409Mismatch() async throws {
        await YoozSTTEngine.shared.setBackend(.parakeet)
        let observer = BatchObserver()
        let runnerInvocations = LogCollector()
        let transport = InProcessTransport(
            batchContextObserver: { args in
                await observer.record(args)
            },
            batchRunner: { args in
                runnerInvocations.append("ran:\(args.samples.count)")
                return SDKTranscriptionResult(
                    text: "bin-\(args.samples.count)",
                    finalized: "bin-\(args.samples.count)",
                    draft: "",
                    language: args.languageCode,
                    tokens: nil
                )
            }
        )
        let client = YoozEngineClient(transport: transport)
        let samples: [Float] = [0.1, -0.2, 0.3, -0.4]

        // 1. Matching expectedBackend over YPCM binary wire succeeds.
        let matched = try await client.stt.transcribeBinary(
            audioSamples: samples,
            language: .english,
            mode: .normal,
            context: STTContext(hotwords: ["Parakeet"], sessionGeneration: 3),
            biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent,
            expectedBackend: "parakeet"
        )
        XCTAssertEqual(matched.text, "bin-4")
        XCTAssertEqual(runnerInvocations.snapshot(), ["ran:4"])

        // 2. Mismatched expectedBackend fails fast with 409 backend_mismatch
        //    and never invokes batchRunner.
        do {
            _ = try await client.stt.transcribeBinary(
                audioSamples: samples,
                language: .english,
                mode: .normal,
                expectedBackend: "apple_stt"
            )
            XCTFail("Expected 409 backend_mismatch")
        } catch let error as YoozEngineError {
            guard case .serverError(let status, let code, _) = error else {
                return XCTFail("Expected serverError 409, got \(error)")
            }
            XCTAssertEqual(status, 409)
            XCTAssertEqual(code, "backend_mismatch")
        }
        XCTAssertEqual(
            runnerInvocations.snapshot(),
            ["ran:4"],
            "backend_mismatch must fail fast before running transcription"
        )

        let observed = await observer.calls
        XCTAssertEqual(observed.count, 2)
        XCTAssertEqual(observed[0].samples, samples)
        XCTAssertEqual(observed[0].expectedBackend, "parakeet")
        XCTAssertEqual(observed[1].expectedBackend, "apple_stt")
    }

    // MARK: - Prewarmed-stream binding & multi-session isolation (InProcess)

    func testPrewarmedStreamResetBindsFreshContextFlushesStalePartialsAndZeroBleeds() async throws {
        let probe = StreamBackendProbe()
        let logs = LogCollector()
        let transport = InProcessTransport(
            streamBackendFactory: { _, _, _ in probe.makeBackend() },
            logSink: { logs.append($0) }
        )
        let client = YoozEngineClient(transport: transport)
        try await client.connect()

        // 1. Prewarmed stream opens with nil context (no recording started yet).
        let stream = try await client.stt.startStream(language: .english, mode: .normal)
        try await stream.sendAudio([0.1, 0.2])
        let prewarmResult = try await stream.receive()
        XCTAssertEqual(prewarmResult?.text, "partial:none:samples=2")

        // 2. Recording 1 binds fresh context (gen 1) and resets accumulated samples.
        let secret1 = "CANARY_STREAM_REC1_KUBERNETES"
        let domain1 = "CANARY_DOMAIN_IDE_1"
        try await stream.resetSession(
            context: STTContext(hotwords: [secret1], domainHint: domain1, sessionGeneration: 1)
        )
        // Produce two partials; consume only one so the second sits unconsumed in the queue.
        try await stream.sendAudio([0.1, 0.2, 0.3])
        try await stream.sendAudio([0.4])
        let rec1Partial = try await stream.receive()
        XCTAssertEqual(rec1Partial?.text, "partial:gen=1|words=\(secret1)|domain=\(domain1):samples=3")

        // 3. Recording 2 resets the SAME warm stream with gen 2.
        //    Unconsumed Recording 1 partial must be flushed, sample counter resets,
        //    and Recording 1 hotwords/domain must NEVER bleed into Recording 2.
        let secret2 = "CANARY_STREAM_REC2_HUMMINGBIRD"
        let domain2 = "CANARY_DOMAIN_TERMINAL_2"
        try await stream.resetSession(
            context: STTContext(hotwords: [secret2], domainHint: domain2, sessionGeneration: 2)
        )
        try await stream.sendAudio([0.5, 0.6])
        let rec2Partial = try await stream.receive()
        XCTAssertEqual(
            rec2Partial?.text,
            "partial:gen=2|words=\(secret2)|domain=\(domain2):samples=2",
            "Stale Recording 1 partial or context must not bleed into Recording 2"
        )
        XCTAssertFalse(rec2Partial?.text.contains(secret1) ?? true)
        XCTAssertFalse(rec2Partial?.text.contains(domain1) ?? true)

        // 4. Stale gen 1 and duplicate gen 2 resets must throw 409 and NOT clobber Recording 2.
        let staleSecret = "CANARY_STREAM_STALE_RESURRECT"
        for staleContext in [
            STTContext(hotwords: [staleSecret], sessionGeneration: 1),
            STTContext(hotwords: [staleSecret], sessionGeneration: 2),
            STTContext(hotwords: [staleSecret], sessionGeneration: nil),
        ] {
            do {
                try await stream.resetSession(context: staleContext)
                XCTFail("Expected stale_session_generation rejection for \(staleContext)")
            } catch let error as YoozEngineError {
                guard case .serverError(let status, let code, let message) = error else {
                    return XCTFail("Expected serverError 409, got \(error)")
                }
                XCTAssertEqual(status, 409)
                XCTAssertEqual(code, "stale_session_generation")
                XCTAssertFalse(message.contains(staleSecret))
            }
        }

        // Recording 2 is still intact with samples accumulated (not reset by rejected call).
        try await stream.sendAudio([0.7])
        let rec2Continued = try await stream.receive()
        XCTAssertEqual(
            rec2Continued?.text,
            "partial:gen=2|words=\(secret2)|domain=\(domain2):samples=3"
        )

        // 5. Explicit clear with nil drops all hotwords; delayed gen 2 cannot resurrect them.
        try await stream.resetSession(context: nil)
        do {
            try await stream.resetSession(
                context: STTContext(hotwords: [staleSecret], sessionGeneration: 2)
            )
            XCTFail("Expected stale gen 2 after nil clear to be rejected")
        } catch let error as YoozEngineError {
            guard case .serverError(let status, let code, _) = error else {
                return XCTFail("Expected serverError 409, got \(error)")
            }
            XCTAssertEqual(status, 409)
            XCTAssertEqual(code, "stale_session_generation")
        }

        try await stream.sendAudio([0.9])
        let clearedPartial = try await stream.receive()
        XCTAssertEqual(clearedPartial?.text, "partial:none:samples=1")

        // 6. Close finalizes with nil context and rejects subsequent reset with 409 stream_closed.
        stream.close()
        let final = try await stream.receive()
        XCTAssertEqual(final?.type, "final")
        XCTAssertEqual(final?.text, "final:none:samples=1")
        let eof = try await stream.receive()
        XCTAssertNil(eof)

        do {
            try await stream.resetSession(context: STTContext(hotwords: ["AfterClose"], sessionGeneration: 99))
            XCTFail("Expected stream_closed error after close")
        } catch let error as YoozEngineError {
            guard case .serverError(let status, let code, _) = error else {
                return XCTFail("Expected serverError 409 stream_closed, got \(error)")
            }
            XCTAssertEqual(status, 409)
            XCTAssertEqual(code, "stream_closed")
        }

        // 7. Zero-log redaction audit across every emitted transport & session log line.
        let capturedLogs = logs.snapshot()
        XCTAssertTrue(
            capturedLogs.contains { $0.contains("stt.stream.reset") && $0.contains("STTContext(hotwords: 1, gen: 1)") },
            "Expected redacted stream reset log, got: \(capturedLogs)"
        )
        let secrets = [secret1, domain1, secret2, domain2, staleSecret, "AfterClose"]
        for line in capturedLogs {
            for secret in secrets {
                XCTAssertFalse(line.contains(secret), "InProcess stream log leaked '\(secret)': \(line)")
            }
        }
    }

    func testResetWaitsForInFlightAudioAndClearsItsPartial() async throws {
        let audioStarted = expectation(description: "backend is processing recording A")
        let resetStarted = expectation(description: "reset has been submitted")
        let backendReset = DispatchSemaphore(value: 0)
        let events = LogCollector()
        let session = InProcessSTTStreamSession(
            backend: .custom(
                onAudio: { _, context in
                    let text = context?.sessionGeneration == 1 ? "A" : "B"
                    if text == "A" {
                        audioStarted.fulfill()
                        _ = backendReset.wait(timeout: .now() + .milliseconds(500))
                        events.append("audio A finished")
                    }
                    return StreamingSTTResult(type: "partial", text: text, finalized: "", draft: text)
                },
                onReset: { _ in
                    events.append("backend reset")
                    backendReset.signal()
                },
                onFinalize: { _ in
                    StreamingSTTResult(type: "final", text: "", finalized: "", draft: "")
                }
            ),
            initialContext: STTContext(sessionGeneration: 1)
        )
        defer { session.close() }

        let audio = Task.detached { try await session.sendAudio([0.1]) }
        await fulfillment(of: [audioStarted], timeout: 2)
        let reset = Task.detached {
            resetStarted.fulfill()
            try await session.resetSession(context: nil)
        }
        await fulfillment(of: [resetStarted], timeout: 2)
        try await audio.value
        try await reset.value
        XCTAssertEqual(events.snapshot(), ["audio A finished", "backend reset"])

        try await session.sendAudio([0.2])
        let partial = try await session.receive()
        XCTAssertEqual(partial?.text, "B")
    }

    // MARK: - Concurrent multi-session isolation over real XPC

    func testConcurrentStreamsOverRealXPCIsolateContextAndGenerationsWithZeroLogLeak() async throws {
        let logs = LogCollector()
        let transport = InProcessTransport(
            streamBackendFactory: { _, _, _ in
                let probe = StreamBackendProbe()
                return probe.makeBackend()
            },
            logSink: { logs.append($0) }
        )

        let listener = NSXPCListener.anonymous()
        let delegate = XPCServiceListenerDelegate {
            XPCServiceHandler(
                transport: transport,
                logSink: { logs.append($0) }
            )
        }
        listener.delegate = delegate
        listener.resume()
        defer { listener.invalidate() }

        let client = YoozEngineClient(
            transport: XPCTransport(
                connection: NSXPCConnection(listenerEndpoint: listener.endpoint)
            )
        )

        let secretA1 = "CANARY_MULTI_A1_PYTORCH"
        let secretA2 = "CANARY_MULTI_A2_METAL"
        let secretB1 = "CANARY_MULTI_B1_POSTGRES"

        // Open two concurrent streams: Stream A prewarmed (nil), Stream B initialized with B1 (gen 5).
        let streamA = try await client.stt.startStream(language: .english, mode: .normal, context: nil)
        let streamB = try await client.stt.startStream(
            language: .english,
            mode: .normal,
            context: STTContext(hotwords: [secretB1], domainHint: "sql", sessionGeneration: 5)
        )

        // Bind Stream A to gen 1 — must NOT collide with Stream B's gen 5.
        try await streamA.resetSession(
            context: STTContext(hotwords: [secretA1], domainHint: "ml", sessionGeneration: 1)
        )

        try await streamA.sendAudio([0.1])
        try await streamB.sendAudio([0.2, 0.3])

        let partialA1 = try await streamA.receive()
        let partialB1 = try await streamB.receive()
        XCTAssertEqual(partialA1?.text, "partial:gen=1|words=\(secretA1)|domain=ml:samples=1")
        XCTAssertEqual(partialB1?.text, "partial:gen=5|words=\(secretB1)|domain=sql:samples=2")

        // Advance Stream A to gen 2; Stream B must remain bound to B1 (gen 5) untouched.
        try await streamA.resetSession(
            context: STTContext(hotwords: [secretA2], domainHint: "gpu", sessionGeneration: 2)
        )
        try await streamA.sendAudio([0.4])
        try await streamB.sendAudio([0.5])

        let partialA2 = try await streamA.receive()
        let partialB2 = try await streamB.receive()
        XCTAssertEqual(partialA2?.text, "partial:gen=2|words=\(secretA2)|domain=gpu:samples=1")
        XCTAssertEqual(partialB2?.text, "partial:gen=5|words=\(secretB1)|domain=sql:samples=3")

        // Closing Stream A must not clear Stream B's context.
        streamA.close()
        let finalA = try await streamA.receive()
        XCTAssertEqual(finalA?.text, "final:gen=2|words=\(secretA2)|domain=gpu:samples=1")
        let eofA = try await streamA.receive()
        XCTAssertNil(eofA)

        streamB.close()
        let finalB = try await streamB.receive()
        XCTAssertEqual(finalB?.text, "final:gen=5|words=\(secretB1)|domain=sql:samples=3")
        let eofB = try await streamB.receive()
        XCTAssertNil(eofB)

        // Zero-log redaction audit across the entire concurrent XPC run.
        let capturedLogs = logs.snapshot()
        XCTAssertFalse(capturedLogs.isEmpty)
        for line in capturedLogs {
            for secret in [secretA1, secretA2, secretB1] {
                XCTAssertFalse(line.contains(secret), "Concurrent XPC log leaked '\(secret)': \(line)")
            }
            XCTAssertFalse(line.contains("domainHint"), "Log should never expose domainHint key: \(line)")
        }
    }

    func testInProcessSessionTeardownClearsActiveContext() async throws {
        let probe = StreamBackendProbe()
        let session = InProcessSTTStreamSession(
            backend: probe.makeBackend(),
            initialContext: STTContext(hotwords: ["EphemeralSecret"], sessionGeneration: 3)
        )
        XCTAssertEqual(session.activeContext?.hotwords, ["EphemeralSecret"])
        XCTAssertEqual(session.lastAcceptedGeneration, 3)

        session.close()
        let final = try await session.receive()
        XCTAssertEqual(final?.type, "final")
        _ = try await session.receive()

        XCTAssertNil(session.activeContext, "Closing session must clear bound hotwords")
        XCTAssertEqual(session.lastAcceptedGeneration, 3, "High-water generation stays monotonic")
    }
}
