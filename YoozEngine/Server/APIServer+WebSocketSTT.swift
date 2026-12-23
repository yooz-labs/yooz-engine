// APIServer+WebSocketSTT.swift
// YoozEngine
//
// Copyright 2026 Yooz Labs. All rights reserved.

#if canImport(AppleSTTModule)
import AppleSTTModule
#endif
import EngineCore
import Foundation
import Hummingbird
import HummingbirdWebSocket
import Logging
import NIOCore
import os
#if canImport(STTModule)
import STTModule
#endif
import YoozEngineWire

private let cadenceLogger = os.Logger(subsystem: "live.yooz.engine", category: "stt-cadence")

extension APIServer {
    #if canImport(AppleSTTModule)
    /// Wire code for an Apple STT failure on the WebSocket path. The on-device
    /// refusal and a missing recognizer keep their own codes; anything else
    /// reports `fallback`.
    static func appleSTTErrorCode(for error: Error, fallback: WSSTTErrorCode) -> WSSTTErrorCode {
        switch error {
        case AppleSTTError.onDeviceModelUnavailable:
            return .onDeviceModelUnavailable
        case AppleSTTError.recognizerUnavailable:
            return .languageNotSupportedByBackend
        default:
            return fallback
        }
    }
    #endif

    // MARK: - WebSocket Router

    func buildWebSocketRouter() -> Router<BasicWebSocketRequestContext> {
        let wsRouter = Router(context: BasicWebSocketRequestContext.self)
        let sttLogger = Logging.Logger(label: "live.yooz.engine.stt.stream")
        #if canImport(STTModule)
        // One sink instance per server lifetime — file handle stays
        // owned by the actor. Per-request sinks would race on the
        // file URL and confuse lifecycle ("is this sink alive?").
        let metricsSink: any STTMetricsSink = makeSTTMetricsSink(
            optedIn: EngineConfig.telemetryOptedIn,
            fileURL: EngineConfig.sttMetricsFileURL
        )
        #endif

        wsRouter.ws("/v1/stt/stream") { [weak self] inbound, outbound, _ in
            let encoder = JSONEncoder()

            // Encode a WSSTTError and send it to the client. Used both
            // before the per-backend session setup (for early-fail
            // signalling) and inside the message loop. The `code` param
            // is optional so this matches the legacy single-arg call
            // sites; new code can pass typed `WSSTTErrorCode` values.
            func sendError(
                _ message: String, code: WSSTTErrorCode? = nil, resetID: UUID? = nil
            ) async {
                do {
                    let json = try encoder.encode(
                        WSSTTError(
                            type: "error", message: message, code: code, resetID: resetID
                        )
                    )
                    guard let jsonStr = String(data: json, encoding: .utf8) else { return }
                    try await outbound.write(.text(jsonStr))
                } catch {
                    sttLogger.error("Failed to send error message: \(error)")
                }
            }

            func sendResetAck(_ sessionGeneration: UInt64?, resetID: UUID?) async {
                do {
                    let json = try encoder.encode(
                        WSSTTResetAck(sessionGeneration: sessionGeneration, resetID: resetID)
                    )
                    guard let jsonStr = String(data: json, encoding: .utf8) else { return }
                    try await outbound.write(.text(jsonStr))
                } catch {
                    sttLogger.error("Failed to send reset ack: \(error)")
                }
            }

            // Resolve the active engine on connect; `POST /v1/stt/engine`
            // during the session cancels the task via `sttStreamCancel`
            // (installed below), which flips `shouldAbort` and the loop
            // exits at the next iteration so we cleanly close the socket.
            let active: STTEngineCode = await MainActor.run { [weak self] in
                self?.currentSTTEngine ?? .parakeet
            }

            // Wire cooperative cancellation. The closure we register in
            // `sttStreamCancel` flips an `AbortBox`; the handler checks it on
            // each message turn. We keep the flag in a reference type so the
            // closure and the loop share mutable state without awaits.
            let abort = AbortBox()
            await MainActor.run { [weak self] in
                self?.sttStreamCancel = { abort.flag = true }
            }

            // GPU admission: scope `beginInteractive()` / `endInteractive()`
            // strictly around active GPU-contending inference calls (Parakeet
            // `addAudio`/`finalize`, Qwen3 `finalize`, Apple STT `batchTranscribe`
            // on finalize) — never for the whole WebSocket lifetime — so an open,
            // idle prewarmed connection does not hold `interactiveActive >= 1`
            // across recordings and stall background TouchUp / prewarm calls for
            // the full agingInterval. `endInteractive()` is a non-throwing actor
            // method so cleanup still runs on error or Task cancellation.
            #if canImport(AppleSTTModule) || canImport(STTModule)
            func withInteractiveAdmission<T>(
                _ operation: () async throws -> T
            ) async rethrows -> T {
                await MLXAdmissionGate.shared.beginInteractive()
                do {
                    let result = try await operation()
                    await MLXAdmissionGate.shared.endInteractive()
                    return result
                } catch {
                    await MLXAdmissionGate.shared.endInteractive()
                    throw error
                }
            }
            #endif

            #if canImport(AppleSTTModule)
            // Apple STT streaming — Option A (batch-on-close, engine#123):
            // accept the WS handshake, buffer Float32 frames in memory, and
            // emit a single final WSSTTResult by running the buffered audio
            // through AppleSTTEngine.batchTranscribe(samples:) when the client
            // closes the stream (or aborts via setEngineType). Partial frames
            // carry empty text — clients show no preview during recording,
            // but `endSession()` receives the full transcript on close.
            //
            // A real partial-result path (SFSpeechAudioBufferRecognitionRequest /
            // SpeechAnalyzer on macOS 26+) can land later behind the same WS
            // contract without reshaping this code: partial frames would just
            // start arriving with non-empty text where today they carry "".
            if active == .appleSTT {
                func sendAppleResult(_ result: WSSTTResult) async {
                    do {
                        let json = try encoder.encode(result)
                        guard let jsonStr = String(data: json, encoding: .utf8) else {
                            sttLogger.error("Failed to convert encoded result to UTF-8 string")
                            return
                        }
                        try await outbound.write(.text(jsonStr))
                    } catch {
                        sttLogger.error("Failed to send STT result: \(error)")
                    }
                }

                var appleConfigured = false
                var appleBuffer: [Float] = []
                var appleContextState = STTStreamContextBinder()
                appleBuffer.reserveCapacity(16_000 * 30)  // ~30 s typical recording

                sttLogger.info("STT WebSocket client connected (apple_stt)")

                // Abort signal — set by `POST /v1/stt/engine` switching
                // away from apple_stt. We already emitted "Stream
                // cancelled" before exiting the loop; the post-loop
                // finalize block must skip emission of a redundant
                // empty `final` after the explicit error frame.
                var abortedDuringLoop = false

                do {
                for try await message in inbound.messages(maxSize: 10 * 1024 * 1024) {
                    if abort.flag {
                        await sendError("Stream cancelled: STT engine was switched")
                        appleBuffer.removeAll(keepingCapacity: false)
                        appleContextState.clearBoundContext()
                        abortedDuringLoop = true
                        break
                    }
                    switch message {
                    case .text(let text):
                        guard let data = text.data(using: .utf8) else {
                            sttLogger.warning("Received non-UTF8 text message")
                            continue
                        }
                        let frameType: WSSTTFrameType
                        do {
                            frameType = try JSONDecoder().decode(WSSTTFrameType.self, from: data)
                        } catch {
                            sttLogger.warning("Invalid text message frame (apple_stt)")
                            await sendError(
                                "Invalid message format",
                                code: .invalidMessageFormat
                            )
                            continue
                        }

                        switch frameType.type {
                        case STTStreamStartRequest.expectedType:
                            let startRequest: STTStreamStartRequest
                            do {
                                startRequest = try JSONDecoder().decode(
                                    STTStreamStartRequest.self,
                                    from: data
                                )
                            } catch {
                                sttLogger.warning("Invalid config message frame (apple_stt)")
                                await sendError(
                                    "Invalid message format",
                                    code: .invalidMessageFormat
                                )
                                continue
                            }

                            let languageCode = startRequest.language
                            guard let appleLanguage = AppleSTTLanguage.from(
                                rawCode: languageCode
                            ) else {
                                await sendError(
                                    "Unknown language for apple_stt: \(languageCode)",
                                    code: .unknownLanguage
                                )
                                continue
                            }
                            var nextContextState = appleContextState
                            do {
                                try nextContextState.bind(startRequest.context)
                            } catch let bindError as STTStreamContextBindError {
                                await sendError(
                                    bindError.message,
                                    code: .staleSessionGeneration
                                )
                                continue
                            }
                            do {
                                try await AppleSTTEngine.shared.start(
                                    language: appleLanguage
                                )
                            } catch {
                                await sendError(
                                    "Failed to load Apple STT engine: "
                                        + error.localizedDescription,
                                    code: Self.appleSTTErrorCode(for: error, fallback: .modelLoadFailed)
                                )
                                continue
                            }
                            appleContextState = nextContextState
                            appleConfigured = true
                            // Each `config` resets the transcript — mirrors
                            // the qwen3 session-reset semantics.
                            appleBuffer.removeAll(keepingCapacity: true)

                            do {
                                let ready = try encoder.encode(
                                    WSSTTReady(type: "ready", language: languageCode)
                                )
                                if let readyStr = String(data: ready, encoding: .utf8) {
                                    try await outbound.write(.text(readyStr))
                                }
                            } catch {
                                sttLogger.error("Failed to send ready message: \(error)")
                            }
                            let redactedContext = appleContextState.boundContext?.description ?? "none"
                            sttLogger.info(
                                "STT stream configured: language=\(languageCode), backend=apple_stt, context=\(redactedContext)"
                            )

                        case STTStreamResetRequest.expectedType:
                            let resetRequest: STTStreamResetRequest
                            do {
                                resetRequest = try JSONDecoder().decode(
                                    STTStreamResetRequest.self,
                                    from: data
                                )
                            } catch {
                                sttLogger.warning("Invalid reset message frame (apple_stt)")
                                await sendError(
                                    "Invalid message format",
                                    code: .invalidMessageFormat,
                                    resetID: frameType.resetID
                                )
                                continue
                            }

                            do {
                                try appleContextState.bind(resetRequest.context)
                            } catch let bindError as STTStreamContextBindError {
                                await sendError(
                                    bindError.message,
                                    code: .staleSessionGeneration,
                                    resetID: frameType.resetID
                                )
                                continue
                            }
                            appleBuffer.removeAll(keepingCapacity: true)
                            await sendResetAck(
                                appleContextState.boundContext?.sessionGeneration,
                                resetID: resetRequest.resetID
                            )
                            let redactedContext = appleContextState.boundContext?.description ?? "none"
                            sttLogger.info(
                                "STT stream reset: backend=apple_stt, context=\(redactedContext)"
                            )

                        default:
                            sttLogger.warning("Unsupported text frame type (apple_stt)")
                            await sendError(
                                "Invalid message format",
                                code: .invalidMessageFormat
                            )
                        }

                    case .binary(var buffer):
                        let byteCount = buffer.readableBytes
                        cadenceLogger.debug("ws frame in bytes=\(byteCount, privacy: .public)")
                        if byteCount % MemoryLayout<Float>.size != 0 {
                            await sendError(
                                "Audio frame byte count (\(byteCount)) is not a "
                                    + "multiple of Float32 size; expected raw "
                                    + "Float32 PCM at 16 kHz mono.",
                                code: .invalidAudioFrame
                            )
                            continue
                        }
                        let sampleCount = byteCount / MemoryLayout<Float>.size
                        guard sampleCount > 0 else { continue }

                        let samples: [Float] = buffer.withUnsafeReadableBytes { ptr in
                            [Float](unsafeUninitializedCapacity: sampleCount) { dest, initializedCount in
                                _ = UnsafeMutableRawBufferPointer(dest).copyBytes(
                                    from: UnsafeRawBufferPointer(ptr).prefix(sampleCount * MemoryLayout<Float>.size)
                                )
                                initializedCount = sampleCount
                            }
                        }

                        guard appleConfigured else {
                            sttLogger.warning("Audio received before config message (apple_stt)")
                            continue
                        }

                        appleBuffer.append(contentsOf: samples)

                        // Heartbeat partial — the batch backend can't emit
                        // intermediate text without running the recognizer
                        // per frame. Matches the qwen3 path's empty-partial
                        // contract so clients see the route is alive.
                        await sendAppleResult(WSSTTResult(
                            type: "partial",
                            text: "",
                            finalized: "",
                            draft: ""
                        ))
                    }
                }
                } catch is CancellationError {
                    sttLogger.info("STT WebSocket cancelled (apple_stt)")
                    appleBuffer.removeAll(keepingCapacity: false)
                    await MainActor.run { [weak self] in self?.sttStreamCancel = nil }
                    throw CancellationError()
                } catch {
                    sttLogger.error(
                        "STT WebSocket loop threw (apple_stt): \(String(describing: error))"
                    )
                    await sendError(
                        "Stream aborted: \(error.localizedDescription)",
                        code: .streamAborted
                    )
                    appleBuffer.removeAll(keepingCapacity: false)
                    sttLogger.info("STT WebSocket client disconnected (apple_stt, error)")
                    await MainActor.run { [weak self] in self?.sttStreamCancel = nil }
                    return
                }

                // Abort path: we already emitted "Stream cancelled" before
                // breaking out; don't follow it with a redundant empty
                // `final` frame. The client treats the error as terminal.
                if abortedDuringLoop {
                    appleBuffer.removeAll(keepingCapacity: false)
                    sttLogger.info("STT WebSocket client disconnected (apple_stt, aborted)")
                    await MainActor.run { [weak self] in self?.sttStreamCancel = nil }
                    return
                }

                // Clean close: finalize the buffered audio.
                if appleConfigured && !appleBuffer.isEmpty {
                    do {
                        let text = try await withInteractiveAdmission {
                            try await AppleSTTEngine.shared.batchTranscribe(
                                samples: appleBuffer
                            )
                        }
                        await sendAppleResult(WSSTTResult(
                            type: "final",
                            text: text,
                            finalized: text,
                            draft: ""
                        ))
                    } catch {
                        sttLogger.error(
                            "Apple STT batch failed: \(error.localizedDescription)"
                        )
                        await sendError(
                            "Apple STT batch failed: \(error.localizedDescription)",
                            code: Self.appleSTTErrorCode(for: error, fallback: .finalizeFailed)
                        )
                    }
                } else {
                    // Client closed without sending audio (or without config).
                    // Emit an empty final for protocol symmetry — matches the
                    // qwen3 `.empty` branch so consumers can treat silent
                    // sessions uniformly.
                    await sendAppleResult(WSSTTResult(
                        type: "final",
                        text: "",
                        finalized: "",
                        draft: ""
                    ))
                }
                appleBuffer.removeAll(keepingCapacity: false)
                appleContextState.clearBoundContext()
                sttLogger.info("STT WebSocket client disconnected (apple_stt)")
                await MainActor.run { [weak self] in self?.sttStreamCancel = nil }
                return
            }
            #endif

            #if canImport(STTModule)
            let sttEngine = YoozSTTEngine.shared
            var transcriber: StreamingTranscriber?
            // Per-connection streaming session for the qwen3
            // backend. Owns its own audio buffer; the underlying
            // backend actor serializes concurrent transcribe calls.
            var qwen3Session: Qwen3ASRStreamingSession?
            var qwen3LanguageHint: String = "English"
            // Per-connection contextual biasing state with monotonic
            // sessionGeneration tracking (ENG-202).
            var contextState = STTStreamContextBinder()
            // Wall clock at session start for the telemetry record
            // emitted on `final`. Set when the qwen3 session is
            // configured (matches "stream start" semantics).
            var qwen3StreamStartedMs: UInt64?
            // True once we've sent the buffer-cap warning frame.
            // The frame is one-shot per connection so a long
            // dictation past the cap doesn't flood the client with
            // identical warnings.
            var qwen3BufferCapWarned = false

            // Encode a WSSTTResult to JSON and send via WebSocket
            func sendResult(_ result: WSSTTResult) async {
                do {
                    let json = try encoder.encode(result)
                    guard let jsonStr = String(data: json, encoding: .utf8) else {
                        sttLogger.error("Failed to convert encoded result to UTF-8 string")
                        return
                    }
                    try await outbound.write(.text(jsonStr))
                } catch {
                    sttLogger.error("Failed to send STT result: \(error)")
                }
            }

            // Send a one-shot non-fatal warning frame. `code` is a
            // typed enum; the wire still carries the snake_case
            // rawValue ("buffer_cap_reached", etc.) so clients
            // don't see a wire-shape change.
            func sendWarning(
                code: WSSTTWarningCode, message: String
            ) async {
                do {
                    let json = try encoder.encode(
                        WSSTTWarning(
                            type: "warning",
                            code: code,
                            message: message
                        )
                    )
                    guard let jsonStr = String(data: json, encoding: .utf8) else { return }
                    try await outbound.write(.text(jsonStr))
                } catch {
                    sttLogger.error("Failed to send warning: \(error)")
                }
            }

            // Build a Qwen3 telemetry record. `audioMs` is the
            // amount of audio actually consumed by the session
            // (post-cap if truncation happened). `errored` flips
            // when the stream tore down via an exception path so
            // dashboards can distinguish clean closes from drops.
            func buildQwen3Metric(
                audioMs: UInt32, fellBack: Bool, errored: Bool
            ) -> STTBackendMetrics {
                let endMs = DispatchTime.now().uptimeNanoseconds / 1_000_000
                let elapsed: UInt32
                if let started = qwen3StreamStartedMs {
                    elapsed = UInt32(min(endMs &- started, UInt64(UInt32.max)))
                } else {
                    elapsed = 0
                }
                let variant = STTBackendMetrics.defaultModelVariant(
                    for: .qwen3ASRPreview
                )
                return STTBackendMetrics(
                    backend: .qwen3ASRPreview,
                    modelVariant: variant,
                    audioDurationMs: audioMs,
                    timeToFirstTokenMs: nil,
                    endToEndLatencyMs: elapsed,
                    hardwareClass: SystemHardwareClassResolver().resolve(),
                    fellBackFromPreview: fellBack,
                    streamAborted: errored,
                    timestampUTC: Date()
                )
            }

            sttLogger.info("STT WebSocket client connected")

            // Use message-level API to handle fragmented frames automatically.
            // Max message size: 10MB (enough for ~2.7 min of 16kHz Float32 audio).
            //
            // We wrap the loop in do/catch so a thrown error inside
            // `inbound.messages(...)` (oversized frame, abrupt
            // disconnect mid-frame, framer decode error) does NOT
            // bypass the cleanup block below — without this, the
            // qwen3 session never gets `discard()`-ed, no telemetry
            // record fires, and the audio buffer (up to ~19 MB at
            // the 5-min cap) lingers on the actor's executor.
            do {
            for try await message in inbound.messages(maxSize: 10 * 1024 * 1024) {
                if abort.flag {
                    await sendError("Stream cancelled: STT engine was switched")
                    break
                }
                switch message {
                case .text(let text):
                    guard let data = text.data(using: .utf8) else {
                        sttLogger.warning("Received non-UTF8 text message")
                        continue
                    }
                    let frameType: WSSTTFrameType
                    do {
                        frameType = try JSONDecoder().decode(WSSTTFrameType.self, from: data)
                    } catch {
                        sttLogger.warning("Invalid text message frame")
                        await sendError(
                            "Invalid message format",
                            code: .invalidMessageFormat
                        )
                        continue
                    }

                    switch frameType.type {
                    case STTStreamStartRequest.expectedType:
                        // Config message: {"type":"config","language":"en","mode":"normal","context":...}
                        let startRequest: STTStreamStartRequest
                        do {
                            startRequest = try JSONDecoder().decode(
                                STTStreamStartRequest.self,
                                from: data
                            )
                        } catch {
                            sttLogger.warning("Invalid config message frame")
                            await sendError(
                                "Invalid message format",
                                code: .invalidMessageFormat
                            )
                            continue
                        }

                        let languageCode = startRequest.language
                        guard let language = STTLanguage.fromCode(languageCode) else {
                            await sendError(
                                "Unknown language: \(languageCode)",
                                code: .unknownLanguage
                            )
                            continue
                        }

                        guard language.isImplemented else {
                            await sendError(
                                "Language not implemented: \(language.displayName)",
                                code: .languageNotImplemented
                            )
                            continue
                        }

                        var nextContextState = contextState
                        do {
                            try nextContextState.bind(startRequest.context)
                        } catch let bindError as STTStreamContextBindError {
                            await sendError(
                                bindError.message,
                                code: .staleSessionGeneration
                            )
                            continue
                        }

                        // Branch on the active backend at config
                        // time. The qwen3 path opens a streaming
                        // session against the (already-loaded)
                        // backend actor; the Parakeet/FastConformer
                        // path creates a per-connection
                        // `StreamingTranscriber` exactly as before.
                        if sttEngine.currentBackend == .qwen3ASRPreview {
                            // Allow only languages the backend
                            // declares; the engine's `start` would
                            // otherwise refuse later anyway, but
                            // surfacing the error here keeps the
                            // protocol response immediate.
                            guard
                                STTBackendID.qwen3ASRPreview.supportedLanguages
                                    .contains(language)
                            else {
                                await sendError(
                                    "Language not supported by qwen3_asr_preview: "
                                        + language.displayName,
                                    code: .languageNotSupportedByBackend
                                )
                                continue
                            }

                            do {
                                try await sttEngine.start(language: language)
                            } catch {
                                await sendError(
                                    "Failed to load model: \(error.localizedDescription)",
                                    code: .modelLoadFailed
                                )
                                continue
                            }

                            contextState = nextContextState

                            // Discard any prior session — clients
                            // sending a second `config` reset the
                            // transcript. Mirrors how the legacy
                            // path overwrites `transcriber`.
                            if let existing = qwen3Session {
                                await existing.discard()
                            }
                            qwen3LanguageHint = language.qwen3LanguageHint
                            qwen3Session = Qwen3ASRStreamingSession(
                                languageHint: qwen3LanguageHint
                            )
                            qwen3StreamStartedMs =
                                DispatchTime.now().uptimeNanoseconds / 1_000_000
                            // Each `config` message starts a brand-new
                            // session with an empty buffer; the cap
                            // warning is one-shot per session, not per
                            // WS connection, so the prior session's
                            // flag must not silence the next session's
                            // truncation.
                            qwen3BufferCapWarned = false

                            do {
                                let ready = try encoder.encode(
                                    WSSTTReady(type: "ready", language: languageCode)
                                )
                                if let readyStr = String(data: ready, encoding: .utf8) {
                                    try await outbound.write(.text(readyStr))
                                }
                            } catch {
                                sttLogger.error("Failed to send ready message: \(error)")
                            }
                            let redactedContext = contextState.boundContext?.description ?? "none"
                            sttLogger.info(
                                "STT stream configured: language=\(languageCode), backend=qwen3_asr_preview, context=\(redactedContext)"
                            )
                            continue
                        }

                        do {
                            try await sttEngine.start(language: language)
                        } catch {
                            await sendError(
                                "Failed to load model: \(error.localizedDescription)",
                                code: .modelLoadFailed
                            )
                            continue
                        }

                        contextState = nextContextState
                        let mode = AudioMode(rawValue: startRequest.mode) ?? .normal
                        transcriber = sttEngine.createBatchTranscriber(mode: mode)

                        do {
                            let ready = try encoder.encode(WSSTTReady(type: "ready", language: languageCode))
                            if let readyStr = String(data: ready, encoding: .utf8) {
                                try await outbound.write(.text(readyStr))
                            }
                        } catch {
                            sttLogger.error("Failed to send ready message: \(error)")
                        }
                        let redactedContext = contextState.boundContext?.description ?? "none"
                        sttLogger.info("STT stream configured: language=\(languageCode), mode=\(mode.rawValue), context=\(redactedContext)")

                    case STTStreamResetRequest.expectedType:
                        let resetRequest: STTStreamResetRequest
                        do {
                            resetRequest = try JSONDecoder().decode(
                                STTStreamResetRequest.self,
                                from: data
                            )
                        } catch {
                            sttLogger.warning("Invalid reset message frame")
                            await sendError(
                                "Invalid message format",
                                code: .invalidMessageFormat,
                                resetID: frameType.resetID
                            )
                            continue
                        }

                        do {
                            try contextState.bind(resetRequest.context)
                        } catch let bindError as STTStreamContextBindError {
                            await sendError(
                                bindError.message,
                                code: .staleSessionGeneration,
                                resetID: frameType.resetID
                            )
                            continue
                        }

                        if let existing = qwen3Session {
                            await existing.discard()
                            qwen3Session = Qwen3ASRStreamingSession(
                                languageHint: qwen3LanguageHint
                            )
                            qwen3StreamStartedMs =
                                DispatchTime.now().uptimeNanoseconds / 1_000_000
                            qwen3BufferCapWarned = false
                        } else {
                            transcriber?.reset()
                        }

                        await sendResetAck(contextState.boundContext?.sessionGeneration, resetID: resetRequest.resetID)
                        let redactedContext = contextState.boundContext?.description ?? "none"
                        sttLogger.info("STT stream reset: context=\(redactedContext)")

                    default:
                        sttLogger.warning("Unsupported text frame type")
                        await sendError(
                            "Invalid message format",
                            code: .invalidMessageFormat
                        )
                    }

                case .binary(var buffer):
                    let byteCount = buffer.readableBytes
                    // Cadence telemetry (engine #118). `.debug` to avoid
                    // per-frame log spam in production; elevate via
                    // `log config --subsystem live.yooz.engine
                    //  --mode level:debug` when investigating.
                    cadenceLogger.debug("ws frame in bytes=\(byteCount, privacy: .public)")
                    // Reject obviously-malformed frames early. The
                    // protocol expects a multiple of `Float32`-sized
                    // bytes; partial-sample frames are dropped with a
                    // typed error so the client can correct rather
                    // than silently corrupting the buffer.
                    if byteCount % MemoryLayout<Float>.size != 0 {
                        await sendError(
                            "Audio frame byte count (\(byteCount)) is not a "
                                + "multiple of Float32 size; expected raw "
                                + "Float32 PCM at 16 kHz mono.",
                            code: .invalidAudioFrame
                        )
                        continue
                    }
                    let sampleCount = byteCount / MemoryLayout<Float>.size
                    guard sampleCount > 0 else { continue }

                    // Safe copy into aligned Float array via raw byte copy
                    let samples: [Float] = buffer.withUnsafeReadableBytes { ptr in
                        [Float](unsafeUninitializedCapacity: sampleCount) { dest, initializedCount in
                            _ = UnsafeMutableRawBufferPointer(dest).copyBytes(
                                from: UnsafeRawBufferPointer(ptr).prefix(sampleCount * MemoryLayout<Float>.size)
                            )
                            initializedCount = sampleCount
                        }
                    }

                    if let session = qwen3Session {
                        let outcome: Qwen3ASRStreamingSession.PushOutcome
                        do {
                            outcome = try await session.push(samples: samples)
                        } catch let sessionError as Qwen3ASRStreamingSession.SessionError {
                            await sendError(
                                "Streaming session error: \(sessionError.description)",
                                code: .sessionError
                            )
                            continue
                        } catch {
                            await sendError(
                                "Streaming session error: \(error.localizedDescription)",
                                code: .sessionError
                            )
                            continue
                        }
                        // Detect a buffer-cap hit: push() silently
                        // truncates past the soft cap. Fire a
                        // one-shot warning frame the first time
                        // truncation happens — including the very
                        // first chunk that partially crosses the cap,
                        // not just subsequent fully-rejected chunks.
                        // The flag is reset when the client sends a
                        // second `config` (transcript reset), so a
                        // long dictation that re-configs mid-stream
                        // still gets a warning per session.
                        if outcome.truncated && !qwen3BufferCapWarned {
                            qwen3BufferCapWarned = true
                            await sendWarning(
                                code: .bufferCapReached,
                                message:
                                    "Audio buffer reached the streaming "
                                    + "cap. Additional audio is being "
                                    + "discarded. The transcript on "
                                    + "`final` reflects the buffered "
                                    + "audio only."
                            )
                        }
                        // Heartbeat partial — qwen3's streaming model
                        // doesn't expose intermediate text without a
                        // re-prefill on every chunk, so the partial
                        // text fields stay empty until `final`.
                        await sendResult(WSSTTResult(
                            type: "partial",
                            text: "",
                            finalized: "",
                            draft: ""
                        ))
                        continue
                    }

                    guard let transcriber = transcriber else {
                        sttLogger.warning("Audio received before config message")
                        continue
                    }

                    let result = await withInteractiveAdmission {
                        transcriber.addAudio(samples: samples)
                    }

                    let wsResult = WSSTTResult(
                        type: "partial",
                        text: result.text,
                        finalized: result.finalized,
                        draft: result.draft
                    )
                    // Cadence telemetry (engine #118). `text_len` lets a
                    // reviewer correlate this outbound line with the
                    // matching StreamingTranscriber frame log; `type` is
                    // always "partial" at this site so it would carry no
                    // information on its own.
                    cadenceLogger.debug("ws result out type=\(wsResult.type, privacy: .public) text_len=\(wsResult.text.count, privacy: .public)")
                    await sendResult(wsResult)
                }
            }
            } catch is CancellationError {
                // Outer Task was cancelled (server stop, peer
                // dropped, etc.). Run the same cleanup as a clean
                // disconnect so the qwen3 session is `discard()`-ed
                // and a metric record fires with the audio actually
                // consumed before the cancel.
                if let session = qwen3Session {
                    let audioMs = await session.audioDurationMs
                    await session.discard()
                    qwen3Session = nil
                    let metric = buildQwen3Metric(
                        audioMs: audioMs,
                        fellBack: false,
                        errored: true
                    )
                    await metricsSink.record(metric)
                }
                sttLogger.info("STT WebSocket cancelled")
                throw CancellationError()
            } catch {
                // The message loop threw — oversized frame past the
                // 10 MB cap, abrupt connection drop with a partial
                // frame in flight, framer decode error. Run the
                // qwen3 session cleanup we would otherwise miss,
                // emit one error frame to the client (best-effort),
                // and emit a metric record so dashboards see the
                // drop rate.
                sttLogger.error(
                    "STT WebSocket loop threw: \(String(describing: error))"
                )
                await sendError(
                    "Stream aborted: \(error.localizedDescription)",
                    code: .streamAborted
                )
                if let session = qwen3Session {
                    let audioMs = await session.audioDurationMs
                    await session.discard()
                    qwen3Session = nil
                    let metric = buildQwen3Metric(
                        audioMs: audioMs,
                        fellBack: false,
                        errored: true
                    )
                    await metricsSink.record(metric)
                }
                sttLogger.info("STT WebSocket client disconnected (error)")
                return
            }

            // Client disconnected cleanly; finalize whichever
            // session is active.
            if let session = qwen3Session {
                do {
                    let final = try await withInteractiveAdmission {
                        try await session.finalize()
                    }
                    await sendResult(WSSTTResult(
                        type: "final",
                        text: final.text,
                        finalized: final.text,
                        draft: ""
                    ))
                    // Telemetry — opt-in via EngineConfig. The
                    // hoisted sink lives for the server's lifetime;
                    // a `DiscardingMetricsSink` swallows the record
                    // when the user hasn't enabled local telemetry.
                    let metric = buildQwen3Metric(
                        audioMs: final.audioDurationMs,
                        fellBack: false,
                        errored: false
                    )
                    await metricsSink.record(metric)
                } catch Qwen3ASRStreamingSession.SessionError.empty {
                    // Client disconnected without sending audio. Emit
                    // an empty `final` for protocol symmetry.
                    await sendResult(WSSTTResult(
                        type: "final",
                        text: "",
                        finalized: "",
                        draft: ""
                    ))
                } catch let sessionError as Qwen3ASRStreamingSession.SessionError {
                    sttLogger.error(
                        "Qwen3 streaming finalize failed: \(sessionError.description)"
                    )
                    await sendError(
                        "Streaming finalize failed: \(sessionError.description)",
                        code: .finalizeFailed
                    )
                    let metric = buildQwen3Metric(
                        audioMs: await session.audioDurationMs,
                        fellBack: false,
                        errored: true
                    )
                    await metricsSink.record(metric)
                } catch {
                    sttLogger.error(
                        "Qwen3 streaming finalize failed: \(error.localizedDescription)"
                    )
                    await sendError(
                        "Streaming finalize failed: \(error.localizedDescription)",
                        code: .finalizeFailed
                    )
                    let metric = buildQwen3Metric(
                        audioMs: await session.audioDurationMs,
                        fellBack: false,
                        errored: true
                    )
                    await metricsSink.record(metric)
                }
            } else if let transcriber = transcriber {
                let finalResult = await withInteractiveAdmission {
                    transcriber.finalize()
                }
                await sendResult(WSSTTResult(
                    type: "final",
                    text: finalResult.text,
                    finalized: finalResult.finalized,
                    draft: finalResult.draft
                ))
            }

            contextState.clearBoundContext()
            sttLogger.info("STT WebSocket client disconnected")
            await MainActor.run { [weak self] in self?.sttStreamCancel = nil }
            #else
            // Lite variant: no MLX STT linked, so streaming isn't available.
            await sendError("Streaming STT is not bundled in this build variant")
            await MainActor.run { [weak self] in self?.sttStreamCancel = nil }
            #endif
        }

        // `/v1/events` (engine#226): a live push feed of `EngineEvent`s —
        // model-selection changes, load-state transitions, download
        // progress, residency changes — across every module. One-directional
        // (server → client); the handler never reads `inbound` for content,
        // only to detect the client closing the socket.
        //
        // Structured as a `withTaskGroup` race: whichever side ends FIRST —
        // the send loop (failed `outbound.write`, e.g. broken pipe) or the
        // inbound drain (client closed the socket) — cancels the other, and
        // the closure returns so Hummingbird tears the connection down.
        // Cancelling the send child is also what releases the
        // `EngineEventBus` subscription (the bus stream's `onTermination`
        // fires on cancellation). The earlier shape — send loop on a bare
        // `Task` with a `defer { cancel() }` AFTER the inbound drain —
        // leaked the subscription whenever the write path died while the
        // read path stayed open (half-open TCP: sleep/wake, VPN drop): the
        // broken-out send loop stopped consuming, nothing fired
        // `onTermination`, and the subscriber's bus buffer sat registered
        // until the socket fully died (PR #239 review finding).
        let eventsLogger = Logging.Logger(label: "live.yooz.engine.events.stream")
        wsRouter.ws("/v1/events") { inbound, outbound, _ in
            let stream = await EngineEventBus.shared.subscribe()
            await withTaskGroup(of: Void.self) { group in
                group.addTask {
                    let encoder = JSONEncoder()
                    for await event in stream {
                        do {
                            let data = try encoder.encode(event)
                            guard let text = String(data: data, encoding: .utf8) else { continue }
                            try await outbound.write(.text(text))
                        } catch {
                            eventsLogger.debug("events stream: send failed, closing: \(error)")
                            break
                        }
                    }
                }
                group.addTask {
                    do {
                        for try await _ in inbound.messages(maxSize: 1024) {
                            // No client-sent content is expected; draining
                            // `inbound` is only how this handler observes
                            // the client closing the connection.
                        }
                    } catch {
                        eventsLogger.debug("events stream: inbound closed with error: \(error)")
                    }
                }
                // First child to finish wins; cancel the other so the
                // closure returns promptly on either exit path.
                await group.next()
                group.cancelAll()
            }
        }

        return wsRouter
    }
}

// MARK: - WebSocket cancel box

/// Shared single-flag abort signal for WebSocket STT sessions. Writes come
/// from the `sttStreamCancel` closure set by `POST /v1/stt/engine`; reads
/// happen at each loop turn in the WebSocket handler. The class is
/// intentionally unchecked-Sendable — it holds a single `Bool` and the
/// WebSocket handler never mutates it, so the "only flips" contract is
/// safe without a lock.
final class AbortBox: @unchecked Sendable {
    var flag: Bool = false
}
