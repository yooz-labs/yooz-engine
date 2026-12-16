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

    /// Handle for the `beginInteractive()` signal fired from `init` (which
    /// is synchronous and cannot `await`). The end side awaits this handle
    /// before calling `endInteractive()`, which enforces begin-happens-
    /// before-end: without it, a session closed immediately after
    /// construction could have its (fire-and-forget) end task reach the
    /// gate actor before the begin task — the end would no-op on the
    /// underflow guard and the late begin would then leak a permanently
    /// elevated interactive count, throttling every future background
    /// generation in the process (engine#228 review finding).
    private let interactiveBeginTask: Task<Void, Never>

    /// Guards the `endInteractive()` release so the `close()` path and the
    /// `deinit` backstop can never both fire it. Guarded by `lock`.
    private var interactiveEndFired = false

    init(
        backend: Backend,
        initialContext: STTContext? = nil,
        logSink: (@Sendable (String) -> Void)? = nil
    ) {
        self.backend = backend
        self.logSink = logSink
        self.contextBinder = STTStreamContextBinder(initialContext: initialContext)
        // GPU admission (engine#228): an in-process streaming STT session is
        // just as latency-sensitive as the loopback WS path — signal
        // interactive load so a concurrently running background MLX
        // submission (TouchUp/LLM) queues or yields instead of contending
        // for the GPU. Cleared exactly once via `releaseInteractiveSignal()`
        // (from `finalizeAndFinish()`, or the `deinit` backstop when a
        // consumer drops the session without ever calling `close()`).
        interactiveBeginTask = Task { await MLXAdmissionGate.shared.beginInteractive() }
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

    deinit {
        // Backstop for consumers that drop the session without calling
        // `close()`: an unbalanced `beginInteractive()` would otherwise
        // throttle every future background generation for the process
        // lifetime. No-op when `close()` ran (the usual path).
        releaseInteractiveSignal()
    }

    /// Clear this session's interactive signal exactly once, after the
    /// begin signal has provably landed (awaiting `interactiveBeginTask`
    /// establishes begin-happens-before-end). Callable from `deinit`
    /// (synchronous) because the actual gate calls hop to an unstructured
    /// Task that captures the handles it needs, not `self`.
    private func releaseInteractiveSignal() {
        lock.lock()
        let alreadyFired = interactiveEndFired
        interactiveEndFired = true
        lock.unlock()
        guard !alreadyFired else { return }
        Task { [interactiveBeginTask] in
            await interactiveBeginTask.value
            await MLXAdmissionGate.shared.endInteractive()
        }
    }

    func sendAudio(_ samples: [Float]) async throws {
        try lock.withLock {
            guard !closeTriggered else { throw Self.closedError("feed") }
            let result: StreamingSTTResult
            switch backend {
            case .parakeet(let transcriber):
                let partial = transcriber.addAudio(samples: samples)
                result = StreamingSTTResult(
                    type: "partial", text: partial.text, finalized: partial.finalized, draft: partial.draft
                )
            case .apple:
                appleBuffer.append(contentsOf: samples)
                // Apple emits an empty heartbeat until final inference.
                result = StreamingSTTResult(type: "partial", text: "", finalized: "", draft: "")
            case .custom(let onAudio, _, _):
                result = onAudio(samples, contextBinder.boundContext)
            }
            results.yieldForCurrentRecording(result)
        }
    }

    func resetSession(context: STTContext?) async throws {
        let bound = try lock.withLock {
            guard !closeTriggered else { throw Self.closedError("reset") }
            let bound = try contextBinder.bind(context)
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
        // Pairs the `beginInteractive()` fired from `init`; ordering and
        // exactly-once are enforced inside `releaseInteractiveSignal()`.
        defer {
            lock.withLock {
                contextBinder.clearBoundContext()
            }
            releaseInteractiveSignal()
        }
        let boundContext = activeContext
        do {
            let result: StreamingSTTResult
            switch backend {
            case .parakeet(let transcriber):
                let final = transcriber.finalize()
                result = StreamingSTTResult(
                    type: "final",
                    text: final.text,
                    finalized: final.finalized,
                    draft: ""
                )
            case .apple(let engine):
                let buffered = lock.withLock { appleBuffer }
                let text = try await engine.batchTranscribe(samples: buffered)
                result = StreamingSTTResult(type: "final", text: text, finalized: text, draft: "")
            case .custom(_, _, let onFinalize):
                result = try await onFinalize(boundContext)
            }
            results.yieldForCurrentRecording(result)
            results.finish()
        } catch {
            results.finish(throwing: error)
        }
    }
}
