// STTContextClientTests.swift
// YoozEngineClientTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import XCTest
@_spi(StreamingTransport) @testable import YoozEngineClient

/// SDK, protocol-compatibility, `STTStreamContextBinder`, and XPC transport
/// tests for `STTContext` plumbing and prewarmed-stream reset binding (ENG-202).
final class STTContextClientTests: XCTestCase {

    // MARK: - STTStreamContextBinder state machine

    func testBinderPrewarmResetMonotonicGenerationAndClear() throws {
        var binder = STTStreamContextBinder()
        XCTAssertNil(binder.boundContext)
        XCTAssertNil(binder.lastAcceptedGeneration)

        let gen1 = STTContext(
            hotwords: ["  AlphaTerm  ", "", "BetaTerm"],
            domainHint: "code_editor",
            sessionGeneration: 1
        )
        let bound1 = try binder.bind(gen1)
        XCTAssertEqual(bound1?.hotwords, ["AlphaTerm", "BetaTerm"])
        XCTAssertEqual(bound1?.domainHint, "code_editor")
        XCTAssertEqual(bound1?.sessionGeneration, 1)
        XCTAssertEqual(binder.lastAcceptedGeneration, 1)

        // Clearing with nil drops bound hotwords while keeping the generation high-water mark.
        let cleared = try binder.bind(nil)
        XCTAssertNil(cleared)
        XCTAssertNil(binder.boundContext)
        XCTAssertEqual(binder.lastAcceptedGeneration, 1)

        // Stale gen 1 after clear must be rejected so delayed messages cannot resurrect hotwords.
        XCTAssertThrowsError(
            try binder.bind(STTContext(hotwords: ["ZombieHotword"], domainHint: "secret", sessionGeneration: 1))
        ) { error in
            guard let bindError = error as? STTStreamContextBindError else {
                return XCTFail("Expected 409 stale_session_generation, got \(error)")
            }
            XCTAssertEqual(bindError.statusCode, 409)
            XCTAssertEqual(bindError.code, "stale_session_generation")
            XCTAssertFalse(bindError.message.contains("ZombieHotword"))
            XCTAssertFalse(bindError.message.contains("secret"))
        }
        XCTAssertNil(binder.boundContext, "Rejected stale bind must leave cleared context nil")

        // Advancing to gen 2 succeeds with zero bleed from gen 1.
        let gen2 = STTContext(hotwords: ["GammaTerm"], domainHint: "terminal", sessionGeneration: 2)
        let bound2 = try binder.bind(gen2)
        XCTAssertEqual(bound2, gen2)
        XCTAssertEqual(binder.boundContext, gen2)
        XCTAssertEqual(binder.lastAcceptedGeneration, 2)

        // Duplicate gen 2, older gen 1, and unversioned non-nil are all rejected without mutating gen 2.
        for rejected in [
            STTContext(hotwords: ["DupHotword"], sessionGeneration: 2),
            STTContext(hotwords: ["OlderHotword"], sessionGeneration: 1),
            STTContext(hotwords: ["UnversionedHotword"], sessionGeneration: nil),
        ] {
            XCTAssertThrowsError(try binder.bind(rejected)) { error in
                guard let bindError = error as? STTStreamContextBindError else {
                    return XCTFail("Expected 409 stale_session_generation, got \(error)")
                }
                XCTAssertEqual(bindError.statusCode, 409)
                XCTAssertEqual(bindError.code, "stale_session_generation")
                for word in rejected.hotwords ?? [] {
                    XCTAssertFalse(bindError.message.contains(word))
                }
            }
            XCTAssertEqual(binder.boundContext, gen2, "Rejected bind must not overwrite active session context")
        }

        // Description/debugDescription redacts vocabulary and domainHint.
        XCTAssertFalse(binder.description.contains("GammaTerm"))
        XCTAssertFalse(binder.description.contains("terminal"))
        XCTAssertFalse(binder.debugDescription.contains("GammaTerm"))
    }

    func testBinderAllowsUnversionedContextsWhenNoGenerationTracked() throws {
        var binder = STTStreamContextBinder(
            initialContext: STTContext(hotwords: ["First"], domainHint: "prose")
        )
        XCTAssertEqual(binder.boundContext?.hotwords, ["First"])
        XCTAssertNil(binder.lastAcceptedGeneration)

        try binder.bind(STTContext(hotwords: ["Second"]))
        XCTAssertEqual(binder.boundContext?.hotwords, ["Second"])
        XCTAssertNil(binder.boundContext?.domainHint)

        try binder.bind(nil)
        XCTAssertNil(binder.boundContext)
    }

    // MARK: - STTClient batch & stream SDK encoding

    func testSTTClientBatchEncodesContextAndOmitsWhenNil() async throws {
        let spy = ContextSpyTransport()
        let client = YoozEngineClient(transport: spy)

        let ctx = STTContext(
            hotwords: ["YoozWhisper", "Parakeet"],
            domainHint: "code_editor",
            sessionGeneration: 4
        )
        typealias LegacyBatch = ([Float], STTLanguage, AudioMode, STTContext?) async throws -> TranscriptionResult
        let transcribe: LegacyBatch = client.stt.transcribe
        let batchTranscribeAligned: LegacyBatch = client.stt.batchTranscribeAligned
        _ = try await transcribe([0.1, -0.2], .english, .whispered, ctx)
        _ = try await batchTranscribeAligned([0.3], .french, .normal, ctx)
        _ = try await client.stt.transcribe(audioSamples: [0.5])

        XCTAssertEqual(spy.posts.count, 3)

        let first = try JSONDecoder().decode(BatchSTTRequest.self, from: spy.posts[0].body)
        XCTAssertEqual(spy.posts[0].path, "/v1/stt/batch")
        XCTAssertEqual(first.language, "en")
        XCTAssertEqual(first.mode, "whispered")
        XCTAssertNil(first.aligned)
        XCTAssertEqual(first.context, ctx)
        XCTAssertNil(first.biasingIntent)

        let second = try JSONDecoder().decode(BatchSTTRequest.self, from: spy.posts[1].body)
        XCTAssertEqual(second.language, "fr")
        XCTAssertEqual(second.aligned, true)
        XCTAssertEqual(second.context, ctx)
        XCTAssertNil(second.biasingIntent)

        let thirdJSON = try XCTUnwrap(
            JSONSerialization.jsonObject(with: spy.posts[2].body) as? [String: Any]
        )
        XCTAssertNil(thirdJSON["context"], "Nil STTContext must be omitted on encode")
        XCTAssertNil(thirdJSON["biasingIntent"], "Nil biasingIntent must be omitted on encode")
    }

    func testSTTClientBatchForwardsBiasingIntentAndOmitsWhenNil() async throws {
        let spy = ContextSpyTransport()
        let client = YoozEngineClient(transport: spy)
        let ctx = STTContext(hotwords: ["NEMAR"], domainHint: "neuroscience", sessionGeneration: 7)

        _ = try await client.stt.transcribe(
            audioSamples: [0.1, -0.2],
            language: .english,
            mode: .normal,
            context: ctx,
            biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
        )
        _ = try await client.stt.batchTranscribeAligned(
            audioSamples: [0.3],
            language: .english,
            mode: .normal,
            context: ctx,
            biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent
        )
        _ = try await client.stt.batchTranscribeAligned(
            audioSamples: [0.4],
            language: .english,
            mode: .normal,
            context: ctx
        )
        _ = try await client.stt.transcribe(
            audioSamples: [0.5],
            language: .persian,
            mode: .normal,
            context: ctx,
            biasingIntent: BatchSTTRequest.qwenBatchContextBiasingIntent
        )

        XCTAssertEqual(spy.posts.count, 4)
        let first = try JSONDecoder().decode(BatchSTTRequest.self, from: spy.posts[0].body)
        XCTAssertEqual(first.biasingIntent, "en_ptt_final")
        XCTAssertNil(first.aligned)

        let second = try JSONDecoder().decode(BatchSTTRequest.self, from: spy.posts[1].body)
        XCTAssertEqual(second.biasingIntent, "en_ptt_final")
        XCTAssertEqual(second.aligned, true)

        let thirdJSON = try XCTUnwrap(
            JSONSerialization.jsonObject(with: spy.posts[2].body) as? [String: Any]
        )
        XCTAssertNil(thirdJSON["biasingIntent"], "Omitted biasingIntent must not appear on wire")

        let fourth = try JSONDecoder().decode(BatchSTTRequest.self, from: spy.posts[3].body)
        XCTAssertEqual(fourth.biasingIntent, "qwen_batch_context")
        XCTAssertEqual(fourth.language, "fa")
    }

    func testSTTClientTranscribeBinaryEncodesYPCMWireAndExpectedBackend() async throws {
        let spy = ContextSpyTransport()
        let client = YoozEngineClient(transport: spy)
        let ctx = STTContext(hotwords: ["YoozWhisper"], domainHint: "code_editor", sessionGeneration: 12)
        let samples: [Float] = [0.0, 0.25, -0.75, 1.0]

        let result = try await client.stt.transcribeBinary(
            audioSamples: samples,
            language: .english,
            mode: .whispered,
            context: ctx,
            biasingIntent: BatchSTTRequest.enPTTFinalBiasingIntent,
            expectedBackend: "parakeet"
        )
        XCTAssertEqual(result.text, "ok")
        XCTAssertEqual(spy.posts.count, 1)
        XCTAssertEqual(spy.posts[0].path, "/v1/stt/batch")
        XCTAssertEqual(Array(spy.posts[0].body.prefix(4)), BatchSTTRequest.binaryWireMagic)

        let decoded = try BatchSTTRequest.decodeWire(spy.posts[0].body)
        XCTAssertEqual(decoded.samples, samples)
        XCTAssertEqual(decoded.language, "en")
        XCTAssertEqual(decoded.mode, "whispered")
        XCTAssertNil(decoded.aligned)
        XCTAssertEqual(decoded.context, ctx)
        XCTAssertEqual(decoded.biasingIntent, BatchSTTRequest.enPTTFinalBiasingIntent)
        XCTAssertEqual(decoded.expectedBackend, "parakeet")
    }

    // MARK: - External EngineTransport source-compatibility fallback

    /// Proves that an external `EngineTransport` conformer implementing ONLY
    /// the legacy 2-argument `openSTTStream(language:mode:)` (such as
    /// `ReconnectingXPCTransport` in `yooz-whisper`) continues to compile AND
    /// still propagates `STTContext` through the protocol extension's
    /// `resetSession(context:)` fallback.
    func testLegacyTwoArgEngineTransportPropagatesContextViaDefaultFallback() async throws {
        let legacyTransport = LegacyTwoArgTransport()
        let client = YoozEngineClient(transport: legacyTransport)

        let ctx = STTContext(hotwords: ["LegacySafe"], domainHint: "chat", sessionGeneration: 9)
        let stream = try await client.stt.startStream(language: .english, mode: .normal, context: ctx)
        XCTAssertEqual(legacyTransport.openedCalls, 1)
        XCTAssertEqual(legacyTransport.session.resetHistory, [ctx])
        stream.close()
    }

    func testLegacyTwoArgEngineTransportClosesSessionIfContextBindThrows() async throws {
        let legacyTransport = LegacyTwoArgTransport(failReset: true)
        let client = YoozEngineClient(transport: legacyTransport)

        do {
            _ = try await client.stt.startStream(
                language: .english,
                mode: .normal,
                context: STTContext(hotwords: ["Boom"], sessionGeneration: 1)
            )
            XCTFail("expected reset failure to propagate")
        } catch let error as YoozEngineError {
            guard case .serverError(let status, let code, _) = error else {
                return XCTFail("unexpected error: \(error)")
            }
            XCTAssertEqual(status, 409)
            XCTAssertEqual(code, "stale_session_generation")
        }
        XCTAssertTrue(
            legacyTransport.session.wasClosed,
            "default fallback must close the opened session if initial context binding fails"
        )
    }

    func testLegacyStreamWithoutResetSupportThrows() async throws {
        struct LegacyStream: STTStreamSession {
            func sendAudio(_ samples: [Float]) async throws {}
            func receive() async throws -> StreamingSTTResult? { nil }
            func close() {}
        }

        do {
            try await LegacyStream().resetSession(context: nil)
            XCTFail("expected unsupported reset")
        } catch let error as YoozEngineError {
            XCTAssertEqual(error, .unsupportedOperation(operation: "STT stream reset"))
        }
    }

    func testWebSocketResetWaitsForItsReplyAndDropsUnreadPartials() async throws {
        let (outgoing, sent) = AsyncStream<WebSocketSTTStreamSession.Message>.makeStream()
        let (incoming, reply) = AsyncStream<WebSocketSTTStreamSession.Message>.makeStream()
        let reader = WebSocketFrameReader(incoming)
        let session = WebSocketSTTStreamSession(
            initialContext: STTContext(sessionGeneration: 1),
            send: { sent.yield($0) },
            read: { try await reader.next() },
            cancel: { reply.finish() }
        )
        defer { session.close() }
        var requests = outgoing.makeAsyncIterator()

        func resetID(from frame: WebSocketSTTStreamSession.Message?) throws -> UUID {
            guard case .string(let json) = frame else { throw YoozEngineError.invalidResponse }
            let request = try JSONDecoder().decode(STTStreamResetRequest.self, from: Data(json.utf8))
            return try XCTUnwrap(request.resetID)
        }

        let rejected = Task { try await session.resetSession(context: STTContext(sessionGeneration: 2)) }
        let firstFrame = await requests.next()
        let rejectedID = try resetID(from: firstFrame)
        let accepted = Task { try await session.resetSession(context: STTContext(sessionGeneration: 2)) }
        reply.yield(.string(#"{"type":"reset_ack","resetID":"\#(UUID())"}"#))
        reply.yield(.string(
            #"{"type":"error","code":"stale_session_generation","message":"rejected","resetID":"\#(rejectedID)"}"#
        ))
        do {
            try await rejected.value
            return XCTFail("expected the matching rejection to fail reset")
        } catch let error as YoozEngineError {
            guard error == .serverError(
                statusCode: 409, code: "stale_session_generation", message: "rejected"
            ) else { return XCTFail("unexpected reset error: \(error)") }
        }

        let secondFrame = await requests.next()
        let acceptedID = try resetID(from: secondFrame)
        reply.yield(.string(#"{"type":"partial","text":"A","finalized":"","draft":"A"}"#))
        reply.yield(.string(#"{"type":"reset_ack","resetID":"\#(acceptedID)"}"#))
        try await accepted.value
        reply.yield(.string(#"{"type":"partial","text":"B","finalized":"","draft":"B"}"#))
        let received = try await session.receive()
        XCTAssertEqual(received?.text, "B")
    }

    // MARK: - XPC streaming context bind, prewarm-reset, error bridging, and 0-log redaction

    func testXPCStreamingPrewarmResetAndZeroLogRedaction() async throws {
        let logCollector = LogCollector()
        let backendTransport = ContextAwareCannedTransport()
        let listener = NSXPCListener.anonymous()
        let delegate = XPCServiceListenerDelegate {
            XPCServiceHandler(
                transport: backendTransport,
                logSink: { line in logCollector.append(line) }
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

        // 1. Prewarm stream with nil context.
        let stream = try await client.stt.startStream(language: .english, mode: .normal, context: nil)
        try await stream.sendAudio([0.1, 0.2])
        let prewarmPartial = try await stream.receive()
        XCTAssertEqual(prewarmPartial?.text, "ctx=none")

        // 2. Bind Session 1 context on the warm stream.
        let canary1 = "CANARY_XPC_HOTWORD_ALPHA_111"
        let canaryDomain1 = "CANARY_XPC_DOMAIN_111"
        let ctx1 = STTContext(
            hotwords: [canary1],
            domainHint: canaryDomain1,
            sessionGeneration: 1
        )
        try await stream.resetSession(context: ctx1)
        try await stream.sendAudio([0.3])
        let s1Partial = try await stream.receive()
        XCTAssertEqual(s1Partial?.text, "ctx=1:\(canary1)")

        // Leave another Session 1 callback unread across the reset.
        try await stream.sendAudio([0.35])

        // 3. Reset for Session 2 — Session 1's hotwords must not bleed.
        let canary2 = "CANARY_XPC_HOTWORD_BETA_222"
        let canaryDomain2 = "CANARY_XPC_DOMAIN_222"
        let ctx2 = STTContext(
            hotwords: [canary2],
            domainHint: canaryDomain2,
            sessionGeneration: 2
        )
        try await stream.resetSession(context: ctx2)
        try await stream.sendAudio([0.4])
        let s2Partial = try await stream.receive()
        XCTAssertEqual(s2Partial?.text, "ctx=2:\(canary2)")
        XCTAssertFalse(s2Partial?.text.contains(canary1) ?? true)

        // 4. Stale gen 1 must fail with 409 stale_session_generation across XPC
        //    and leave Session 2 intact.
        let staleCanary = "CANARY_XPC_STALE_ZOMBIE_999"
        do {
            try await stream.resetSession(
                context: STTContext(hotwords: [staleCanary], sessionGeneration: 1)
            )
            XCTFail("expected stale_session_generation error over XPC")
        } catch let error as YoozEngineError {
            guard case .serverError(let status, let code, let message) = error else {
                return XCTFail("expected serverError 409, got \(error)")
            }
            XCTAssertEqual(status, 409)
            XCTAssertEqual(code, "stale_session_generation")
            XCTAssertFalse(message.contains(staleCanary))
        }

        // Session 2 must still be active after the rejected stale reset.
        try await stream.sendAudio([0.5])
        let stillS2 = try await stream.receive()
        XCTAssertEqual(stillS2?.text, "ctx=2:\(canary2)")

        // 5. Clear with nil — zero bleed into subsequent audio.
        try await stream.resetSession(context: nil)
        try await stream.sendAudio([0.6])
        let clearedPartial = try await stream.receive()
        XCTAssertEqual(clearedPartial?.text, "ctx=none")

        stream.close()
        let final = try await stream.receive()
        XCTAssertEqual(final?.type, "final")
        XCTAssertEqual(final?.text, "final:none")

        // 6. Zero-log redaction check on every captured XPCServiceHandler log line.
        let logs = logCollector.snapshot()
        XCTAssertFalse(logs.isEmpty, "expected XPCServiceHandler to emit forensic logs")
        XCTAssertTrue(
            logs.contains { $0.contains("xpc.stream.reset") && $0.contains("hotwords: 1") },
            "expected redacted hotword count in logs: \(logs)"
        )
        let forbidden = [canary1, canaryDomain1, canary2, canaryDomain2, staleCanary]
        for line in logs {
            for secret in forbidden {
                XCTAssertFalse(
                    line.contains(secret),
                    "XPC log leaked secret '\(secret)': \(line)"
                )
            }
        }
    }

    func testXPCServiceHandlerRejectsMalformedContextAndUnknownStreamID() async throws {
        let logCollector = LogCollector()
        let handler = XPCServiceHandler(
            transport: ContextAwareCannedTransport(),
            logSink: { logCollector.append($0) }
        )

        // Unknown streamID on resetStream -> 404 stream_not_found.
        let unknownError: Error? = await withCheckedContinuation { cont in
            handler.resetStream(streamID: "does-not-exist", contextData: nil) { error in
                cont.resume(returning: error)
            }
        }
        let mappedUnknown = XPCErrorBridge.toYoozEngineError(try XCTUnwrap(unknownError))
        guard case .serverError(let unknownStatus, let unknownCode, _) = mappedUnknown else {
            return XCTFail("expected 404 stream_not_found, got \(mappedUnknown)")
        }
        XCTAssertEqual(unknownStatus, 404)
        XCTAssertEqual(unknownCode, "stream_not_found")

        // Malformed contextData on openSTTStream -> 400 invalid_context without leaking payload.
        let listener = NSXPCListener.anonymous()
        let delegate = XPCServiceListenerDelegate {
            XPCServiceHandler(
                transport: ContextAwareCannedTransport(),
                logSink: { logCollector.append($0) }
            )
        }
        listener.delegate = delegate
        listener.resume()
        defer { listener.invalidate() }

        let connection = NSXPCConnection(listenerEndpoint: listener.endpoint)
        connection.remoteObjectInterface = NSXPCInterface(with: YoozEngineXPCProtocol.self)
        connection.resume()
        defer { connection.invalidate() }

        let secretMalformed = Data("{\"hotwords\":[\"SECRET_MALFORMED_TOKEN\"], \"sessionGeneration\":\"bad\"}".utf8)
        let invalidError: Error? = await withCheckedContinuation { cont in
            let proxy = connection.remoteObjectProxyWithErrorHandler { cont.resume(returning: $0) }
            (proxy as? YoozEngineXPCProtocol)?.openSTTStream(
                streamID: "bad-ctx-stream",
                language: "en",
                mode: "normal",
                contextData: secretMalformed
            ) { error in
                cont.resume(returning: error)
            }
        }
        let mappedInvalid = XPCErrorBridge.toYoozEngineError(try XCTUnwrap(invalidError))
        guard case .serverError(let badStatus, let badCode, let badMsg) = mappedInvalid else {
            return XCTFail("expected 400 invalid_context, got \(mappedInvalid)")
        }
        XCTAssertEqual(badStatus, 400)
        XCTAssertEqual(badCode, "invalid_context")
        XCTAssertFalse(badMsg.contains("SECRET_MALFORMED_TOKEN"))
        for line in logCollector.snapshot() {
            XCTAssertFalse(line.contains("SECRET_MALFORMED_TOKEN"))
        }
    }
}

// MARK: - Test Doubles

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

private final class ContextSpyTransport: EngineTransport, @unchecked Sendable {
    let baseURL = URL(string: "spy://context")!
    let port = 0
    private let lock = NSLock()
    private(set) var posts: [(path: String, body: Data)] = []

    func connect() async throws {}
    func isReachable() async throws -> Bool { true }
    func get(_ path: String) async throws -> Data { Data() }
    func delete(_ path: String) async throws -> Data { Data() }

    func post(_ path: String, body: Data) async throws -> Data {
        lock.withLock {
            posts.append((path, body))
        }
        return try JSONEncoder().encode(
            TranscriptionResult(text: "ok", finalized: "ok", draft: "", language: "en", tokens: [])
        )
    }

    @available(macOS 14.0, iOS 17.0, *)
    func openSTTStream(language: String, mode: String) async throws -> any STTStreamSession {
        throw YoozEngineError.unsupportedOperation(operation: "spy")
    }

    @available(macOS 14.0, iOS 17.0, *)
    func openEvents() async throws -> AsyncStream<EngineEvent> {
        throw YoozEngineError.unsupportedOperation(operation: "spy")
    }
}

/// Intentionally implements ONLY the legacy 2-arg `openSTTStream(language:mode:)`
/// (does NOT override the 3-arg `context:` overload) to prove source
/// compatibility for external conformers like `ReconnectingXPCTransport`.
private final class LegacyTwoArgTransport: EngineTransport, @unchecked Sendable {
    let baseURL = URL(string: "legacy://test")!
    let port = 0
    let session: RecordingSession
    private let lock = NSLock()
    private(set) var openedCalls = 0

    init(failReset: Bool = false) {
        self.session = RecordingSession(failReset: failReset)
    }

    func connect() async throws {}
    func isReachable() async throws -> Bool { true }
    func get(_ path: String) async throws -> Data { Data() }
    func post(_ path: String, body: Data) async throws -> Data { Data() }
    func delete(_ path: String) async throws -> Data { Data() }

    @available(macOS 14.0, iOS 17.0, *)
    func openSTTStream(language: String, mode: String) async throws -> any STTStreamSession {
        lock.withLock {
            openedCalls += 1
        }
        return session
    }

    @available(macOS 14.0, iOS 17.0, *)
    func openEvents() async throws -> AsyncStream<EngineEvent> {
        throw YoozEngineError.unsupportedOperation(operation: "legacy")
    }
}

@available(macOS 14.0, iOS 17.0, *)
private final class RecordingSession: STTStreamSession, @unchecked Sendable {
    private let failReset: Bool
    private let lock = NSLock()
    private(set) var resetHistory: [STTContext?] = []
    private(set) var wasClosed = false

    init(failReset: Bool) {
        self.failReset = failReset
    }

    func sendAudio(_ samples: [Float]) async throws {}
    func receive() async throws -> StreamingSTTResult? { nil }

    func resetSession(context: STTContext?) async throws {
        lock.withLock {
            resetHistory.append(context)
        }
        if failReset {
            throw YoozEngineError.serverError(
                statusCode: 409,
                code: "stale_session_generation",
                message: "forced failure"
            )
        }
    }

    func close() {
        lock.lock()
        wasClosed = true
        lock.unlock()
    }
}

private final class ContextAwareCannedTransport: EngineTransport, @unchecked Sendable {
    let baseURL = URL(string: "canned://context")!
    let port = 0

    func connect() async throws {}
    func isReachable() async throws -> Bool { true }
    func get(_ path: String) async throws -> Data { Data() }
    func post(_ path: String, body: Data) async throws -> Data { Data() }
    func delete(_ path: String) async throws -> Data { Data() }

    @available(macOS 14.0, iOS 17.0, *)
    func openSTTStream(language: String, mode: String) async throws -> any STTStreamSession {
        try await openSTTStream(language: language, mode: mode, context: nil)
    }

    @available(macOS 14.0, iOS 17.0, *)
    func openSTTStream(
        language: String,
        mode: String,
        context: STTContext?
    ) async throws -> any STTStreamSession {
        ContextAwareCannedSession(initialContext: context)
    }

    @available(macOS 14.0, iOS 17.0, *)
    func openEvents() async throws -> AsyncStream<EngineEvent> {
        throw YoozEngineError.unsupportedOperation(operation: "canned")
    }
}

@available(macOS 14.0, iOS 17.0, *)
private final class ContextAwareCannedSession: STTStreamSession, @unchecked Sendable {
    private let channel = STTResultChannel()
    private let lock = NSLock()
    private var binder: STTStreamContextBinder

    init(initialContext: STTContext?) {
        self.binder = STTStreamContextBinder(initialContext: initialContext)
    }

    private func label(for context: STTContext?) -> String {
        guard let context else { return "none" }
        let gen = context.sessionGeneration.map(String.init) ?? "nil"
        let words = (context.hotwords ?? []).joined(separator: ",")
        return "\(gen):\(words)"
    }

    func sendAudio(_ samples: [Float]) async throws {
        let current = lock.withLock { binder.boundContext }
        let text = "ctx=\(label(for: current))"
        channel.yieldForCurrentRecording(StreamingSTTResult(type: "partial", text: text, finalized: "", draft: text))
    }

    func receive() async throws -> StreamingSTTResult? {
        try await channel.receive()
    }

    func resetSession(context: STTContext?) async throws {
        try lock.withLock {
            do {
                try binder.bind(context)
            } catch let bindError as STTStreamContextBindError {
                throw YoozEngineError.serverError(
                    statusCode: bindError.statusCode,
                    code: bindError.code,
                    message: bindError.message
                )
            }
            channel.advanceRecording()
        }
    }

    func close() {
        lock.lock()
        let current = binder.boundContext
        binder.clearBoundContext()
        lock.unlock()
        let text = "final:\(label(for: current))"
        channel.yieldForCurrentRecording(StreamingSTTResult(type: "final", text: text, finalized: text, draft: ""))
        channel.finish()
    }
}

/// Only the WebSocket reader task advances this iterator.
private final class WebSocketFrameReader: @unchecked Sendable {
    private var frames: AsyncStream<WebSocketSTTStreamSession.Message>.Iterator

    init(_ frames: AsyncStream<WebSocketSTTStreamSession.Message>) {
        self.frames = frames.makeAsyncIterator()
    }

    func next() async throws -> WebSocketSTTStreamSession.Message {
        guard let frame = await frames.next() else { throw CancellationError() }
        return frame
    }
}
