import AppleSTTModule
import EngineCore
import Foundation
import OSLog
import STTModule
@_spi(StreamingTransport) import YoozEngineClient

/// In-process `STTStreamSession`: drives the engine's streaming transcriber (or
/// Apple buffer) directly — no WebSocket (epic #192 Phase 2b).
///
/// Partials are produced on `sendAudio` and delivered through `receive()` via a
/// single-consumer async channel. `close()` triggers `finalize()` asynchronously,
/// delivers the final result, then ends the stream (a later `receive()` returns
/// nil). A finalize error surfaces by throwing from `receive()`.
///
/// Backends: Parakeet / FastConformer (incremental `StreamingTranscriber`) and
/// Apple STT (buffer-then-finalize). The qwen3 preview backend is loopback/dev
/// only — `InProcessTransport.openSTTStream` reports `unsupportedOperation` for it.
@available(macOS 14.0, iOS 17.0, *)
final class InProcessSTTStreamSession: STTStreamSession, @unchecked Sendable {
    enum Backend {
        /// Parakeet / FastConformer: synchronous incremental transcriber.
        case parakeet(StreamingTranscriber)
        /// Apple STT: buffer audio, transcribe on finalize.
        case apple(AppleSTTEngine)
        /// Headless test seam (no GPU / model weights required) used to verify
        /// prewarm-reset context binding, multi-session isolation, and active
        /// context delivery across InProcess and XPC transports.
        case custom(
            onAudio: @Sendable ([Float], STTContext?) -> StreamingSTTResult,
            onReset: @Sendable (STTContext?) -> Void,
            onFinalize: @Sendable (STTContext?) async throws -> StreamingSTTResult
        )
    }

    private static let logger = Logger(subsystem: "live.yooz.engine", category: "xpc")

    private let backend: Backend
    private let logSink: (@Sendable (String) -> Void)?

    private let results = STTResultChannel()

    // Serialize backend mutation and result publication with reset and close.
    private let lock = NSLock()
    private var contextBinder: STTStreamContextBinder
    private var appleBuffer: [Float] = []
    private var closeTriggered = false

    init(
        backend: Backend,
        initialContext: STTContext? = nil,
        logSink: (@Sendable (String) -> Void)? = nil
    ) {
        self.backend = backend
        self.logSink = logSink
        self.contextBinder = STTStreamContextBinder(initialContext: initialContext)
        let redacted = contextBinder.boundContext?.description ?? "none"
        emitLog("stt.stream.open context=\(redacted)")
    }

    /// Currently active sanitized per-recording context, or `nil` when
    /// prewarmed / cleared. Exposed internally for Epic 3 backends and tests.
    var activeContext: STTContext? {
        lock.lock()
        defer { lock.unlock() }
        return contextBinder.boundContext
    }

    /// Monotonic high-water `sessionGeneration` accepted on this stream.
    var lastAcceptedGeneration: UInt64? {
        lock.lock()
        defer { lock.unlock() }
        return contextBinder.lastAcceptedGeneration
    }

    private func emitLog(_ message: String) {
        Self.logger.log("\(message, privacy: .public)")
        logSink?(message)
    }

    /// Scope `MLXAdmissionGate.shared` interactive admission strictly around
    /// active GPU-contending inference (`parakeet` `addAudio` / `finalize`,
    /// `apple` `batchTranscribe` on finalize) so an open, idle prewarmed
    /// stream never leaks `interactiveActive >= 1` across recordings and
    /// stalls background TouchUp / prewarm calls.
    ///
    /// `endInteractive()` is a non-throwing actor method, so it still executes
    /// even when the enclosing `Task` is cancelled or `operation` throws.
    static func withInteractiveAdmission<T>(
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

    func sendAudio(_ samples: [Float]) async throws {
        switch backend {
        case .parakeet(let transcriber):
            try lock.withLock {
                guard !closeTriggered else { throw Self.closedError("feed") }
            }
            try await Self.withInteractiveAdmission {
                try lock.withLock {
                    guard !closeTriggered else { throw Self.closedError("feed") }
                    let partial = transcriber.addAudio(samples: samples)
                    let result = StreamingSTTResult(
                        type: "partial", text: partial.text, finalized: partial.finalized, draft: partial.draft
                    )
                    results.yieldForCurrentRecording(result)
                }
            }
        case .apple:
            try lock.withLock {
                guard !closeTriggered else { throw Self.closedError("feed") }
                appleBuffer.append(contentsOf: samples)
                // Apple emits an empty heartbeat until final inference.
                let result = StreamingSTTResult(type: "partial", text: "", finalized: "", draft: "")
                results.yieldForCurrentRecording(result)
            }
        case .custom(let onAudio, _, _):
            try lock.withLock {
                guard !closeTriggered else { throw Self.closedError("feed") }
                let result = onAudio(samples, contextBinder.boundContext)
                results.yieldForCurrentRecording(result)
            }
        }
    }

    func resetSession(context: STTContext?) async throws {
        let bound = try lock.withLock {
            guard !closeTriggered else { throw Self.closedError("reset") }
            let bound: STTContext?
            do {
                bound = try contextBinder.bind(context)
            } catch let bindError as STTStreamContextBindError {
                throw YoozEngineError.serverError(
                    statusCode: bindError.statusCode,
                    code: bindError.code,
                    message: bindError.message
                )
            }
            switch backend {
            case .parakeet(let transcriber):
                transcriber.reset()
            case .apple:
                appleBuffer.removeAll(keepingCapacity: true)
            case .custom(_, let onReset, _):
                onReset(bound)
            }
            results.advanceRecording()
            return bound
        }

        let redacted = bound?.description ?? "none"
        emitLog("stt.stream.reset context=\(redacted)")
    }

    func receive() async throws -> StreamingSTTResult? {
        try await results.receive()
    }

    private static func closedError(_ operation: String) -> YoozEngineError {
        .serverError(statusCode: 409, code: "stream_closed", message: "Cannot \(operation) a closed STT stream")
    }

    func close() {
        let shouldFinalize = lock.withLock {
            guard !closeTriggered else { return false }
            closeTriggered = true
            return true
        }
        // Finalization may suspend. Once closeTriggered is set, no feed or
        // reset can mutate the backend or publish another partial.
        if shouldFinalize {
            Task { await self.finalizeAndFinish() }
        }
    }

    private func finalizeAndFinish() async {
        defer {
            lock.withLock {
                contextBinder.clearBoundContext()
            }
        }
        let boundContext = activeContext
        do {
            let result: StreamingSTTResult
            switch backend {
            case .parakeet(let transcriber):
                result = await Self.withInteractiveAdmission {
                    let final = transcriber.finalize()
                    return StreamingSTTResult(
                        type: "final",
                        text: final.text,
                        finalized: final.finalized,
                        draft: ""
                    )
                }
            case .apple(let engine):
                let buffered = lock.withLock { appleBuffer }
                let text = try await Self.withInteractiveAdmission {
                    try await engine.batchTranscribe(samples: buffered)
                }
                result = StreamingSTTResult(type: "final", text: text, finalized: text, draft: "")
            case .custom(_, _, let onFinalize):
                result = try await onFinalize(boundContext)
            }
            results.yieldForCurrentRecording(result)
            results.finish()
        } catch {
            results.finish(throwing: InProcessTransport.typedAppleSTTError(error))
        }
    }
}
