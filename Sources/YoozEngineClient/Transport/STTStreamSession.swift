import Foundation

/// Backing for a streaming STT session, provided by the active transport
/// (epic #192 Phase 2b). `STTStream` is a thin public wrapper over this so its
/// API is identical regardless of transport:
///
///   - `WebSocketSTTStreamSession` (loopback): frames over a WebSocket.
///   - `InProcessSTTStreamSession` (`YoozEngineInProcess`): drives the engine
///     `StreamingTranscriber` / Qwen3 session / Apple buffer directly.
@available(macOS 14.0, iOS 17.0, *)
public protocol STTStreamSession: Sendable {
    /// Feed audio samples (Float32 at 16 kHz) into the session.
    func sendAudio(_ samples: [Float]) async throws
    /// Receive the next transcription result, or `nil` once the session is
    /// closed/exhausted.
    func receive() async throws -> StreamingSTTResult?
    /// Reset accumulated streaming audio/transcript state and bind fresh
    /// per-recording context (`nil` clears any previously bound context) so
    /// prewarmed streams never bleed vocabulary across recordings.
    func resetSession(context: STTContext?) async throws
    /// Close the session and release its resources.
    func close()
}

@available(macOS 14.0, iOS 17.0, *)
public extension STTStreamSession {
    /// Preserve source compatibility while reporting a reset the session cannot perform.
    func resetSession(context: STTContext?) async throws {
        throw YoozEngineError.unsupportedOperation(operation: "STT stream reset")
    }
}

/// Per-stream FIFO for operations spanning suspension points.
final class StreamOperationQueue: @unchecked Sendable {
    private let lock = NSLock()
    private var tail: Task<Void, Never>?

    @discardableResult
    func enqueue<Value: Sendable>(
        _ operation: @escaping @Sendable () async throws -> Value
    ) -> Task<Value, Error> {
        lock.withLock {
            let previous = tail
            let next = Task {
                await previous?.value
                return try await operation()
            }
            tail = Task { _ = await next.result }
            return next
        }
    }
}

/// The read pump owns socket receives, so reset replies are handled even
/// when the consumer has no outstanding receive().
@available(macOS 14.0, iOS 17.0, *)
final class WebSocketSTTStreamSession: STTStreamSession, @unchecked Sendable {
    typealias Message = URLSessionWebSocketTask.Message

    private struct PendingReset {
        let id: UUID
        let binder: STTStreamContextBinder
        let reply: CheckedContinuation<Void, Error>
        let timeout: Task<Void, Never>
    }

    private let send: @Sendable (Message) async throws -> Void
    private let cancelSocket: @Sendable () -> Void
    private let operations = StreamOperationQueue()
    private let results = STTResultChannel()
    private let lock = NSLock()
    private var binder: STTStreamContextBinder
    private var pending: PendingReset?
    private var isClosed = false

    convenience init(task: URLSessionWebSocketTask, session: URLSession, initialContext: STTContext?) {
        self.init(
            initialContext: initialContext,
            send: { try await task.send($0) },
            read: { try await task.receive() },
            cancel: {
                task.cancel(with: .normalClosure, reason: nil)
                session.invalidateAndCancel()
            }
        )
    }

    init(
        initialContext: STTContext? = nil,
        send: @escaping @Sendable (Message) async throws -> Void,
        read: @escaping @Sendable () async throws -> Message,
        cancel: @escaping @Sendable () -> Void
    ) {
        self.binder = STTStreamContextBinder(initialContext: initialContext)
        self.send = send
        self.cancelSocket = cancel
        Task { [weak self] in
            do {
                let decoder = JSONDecoder()
                while let message = try await Self.readMessage(read), let self {
                    try self.handle(message, decoder: decoder)
                }
                self?.close()
            } catch {
                self?.terminate(error)
            }
        }
    }

    deinit { close() }

    func sendAudio(_ samples: [Float]) async throws {
        try Task.checkCancellation()
        let data = samples.withUnsafeBufferPointer { Data(buffer: $0) }
        try await operations.enqueue { [self] in try await send(.data(data)) }.value
    }

    func resetSession(context: STTContext?) async throws {
        try Task.checkCancellation()
        try await operations.enqueue { [self] in try await performReset(context: context) }.value
    }

    private func performReset(context: STTContext?) async throws {
        let id = UUID()
        var candidate = lock.withLock { binder }
        let sanitized: STTContext?
        do {
            sanitized = try candidate.bind(context)
        } catch let bindError as STTStreamContextBindError {
            throw YoozEngineError.serverError(
                statusCode: bindError.statusCode,
                code: bindError.code,
                message: bindError.message
            )
        }
        let payload = STTStreamResetRequest(context: sanitized, resetID: id)
        let data = try JSONEncoder().encode(payload)
        guard let text = String(bytes: data, encoding: .utf8) else {
            throw YoozEngineError.decodingError("Failed to encode STT stream reset as UTF-8")
        }

        try await withCheckedThrowingContinuation { (reply: CheckedContinuation<Void, Error>) in
            let registered = lock.withLock {
                guard !isClosed else { return false }
                let timeout = Task { [weak self] in
                    do {
                        try await Task.sleep(for: .seconds(30))
                        self?.terminate(YoozEngineError.webSocketError("Timed out waiting for STT reset"), resetID: id)
                    } catch {}
                }
                pending = PendingReset(id: id, binder: candidate, reply: reply, timeout: timeout)
                return true
            }
            guard registered else {
                reply.resume(throwing: Self.closedError)
                return
            }
            Task {
                do {
                    try await send(.string(text))
                } catch {
                    terminate(error, resetID: id)
                }
            }
        }
    }

    func receive() async throws -> StreamingSTTResult? {
        try await results.receive()
    }

    func close() { terminate(nil) }

    private static var closedError: YoozEngineError {
        .serverError(statusCode: 409, code: "stream_closed", message: "Cannot reset a closed STT stream")
    }

    private func terminate(_ error: Error?, resetID: UUID? = nil) {
        let (closed, reset) = lock.withLock { () -> (Bool, PendingReset?) in
            guard !isClosed, resetID == nil || pending?.id == resetID else { return (false, nil) }
            isClosed = true
            binder.clearBoundContext()
            defer { pending = nil }
            return (true, pending)
        }
        guard closed else { return }
        reset?.timeout.cancel()
        reset?.reply.resume(throwing: error ?? Self.closedError)
        results.finish(throwing: error)
        cancelSocket()
    }

    private static func readMessage(_ read: () async throws -> Message) async throws -> Message? {
        do {
            return try await read()
        } catch is CancellationError {
            return nil
        } catch let error as URLError where error.code == .cancelled || error.code == .networkConnectionLost {
            return nil
        } catch let error as NSError where error.domain == NSPOSIXErrorDomain && error.code == 57 {
            return nil
        }
    }

    private func handle(_ message: Message, decoder: JSONDecoder) throws {
        let data: Data
        switch message {
        case .string(let text): data = Data(text.utf8)
        case .data(let raw): data = raw
        @unknown default: throw YoozEngineError.invalidResponse
        }

        let envelope = try decoder.decode(WSControlEnvelope.self, from: data)
        switch envelope.type {
        case "ready", "warning":
            break
        case "reset_ack":
            guard let id = envelope.resetID else { throw YoozEngineError.invalidResponse }
            resolveReset(id: id, result: .success(()))
        case "error":
            let message = envelope.message ?? "Unknown WebSocket STT error"
            let error: YoozEngineError
            if let code = envelope.code {
                error = .serverError(
                    statusCode: code == "stale_session_generation" ? 409 : 400,
                    code: code,
                    message: message
                )
            } else {
                error = .webSocketError(message)
            }
            guard let id = envelope.resetID else { throw error }
            resolveReset(id: id, result: .failure(error))
        default:
            results.yieldForCurrentRecording(try decoder.decode(StreamingSTTResult.self, from: data))
        }
    }

    private func resolveReset(id: UUID, result: Result<Void, Error>) {
        let reset = lock.withLock { () -> PendingReset? in
            guard let pending, pending.id == id else { return nil }
            if case .success = result {
                binder = pending.binder
                results.advanceRecording()
            }
            self.pending = nil
            return pending
        }
        reset?.timeout.cancel()
        reset?.reply.resume(with: result)
    }
}

private struct WSControlEnvelope: Decodable {
    let type: String
    let message: String?
    let code: String?
    let resetID: UUID?
}
