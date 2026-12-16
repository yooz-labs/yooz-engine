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
    /// Default no-op implementation preserving source compatibility for
    /// external `STTStreamSession` test doubles.
    func resetSession(context: STTContext?) async throws {}
}

/// WebSocket-backed `STTStreamSession` — the loopback transport's streaming
/// implementation, lifted out of `STTStream` behind the session seam.
@available(macOS 14.0, iOS 17.0, *)
final class WebSocketSTTStreamSession: STTStreamSession, @unchecked Sendable {
    private let task: URLSessionWebSocketTask
    private let session: URLSession
    private let lock = NSLock()
    private var binder: STTStreamContextBinder
    private var isClosed = false

    init(
        task: URLSessionWebSocketTask,
        session: URLSession,
        initialContext: STTContext? = nil
    ) {
        self.task = task
        self.session = session
        self.binder = STTStreamContextBinder(initialContext: initialContext)
    }

    deinit {
        lock.lock()
        isClosed = true
        binder.clearBoundContext()
        lock.unlock()
        task.cancel(with: .normalClosure, reason: nil)
        session.invalidateAndCancel()
    }

    /// Thread-safe snapshot of the currently bound sanitized context.
    var activeContext: STTContext? {
        lock.lock()
        defer { lock.unlock() }
        return binder.boundContext
    }

    func sendAudio(_ samples: [Float]) async throws {
        let data = samples.withUnsafeBufferPointer { ptr in
            Data(buffer: ptr)
        }
        try await task.send(.data(data))
    }

    func resetSession(context: STTContext?) async throws {
        let (candidate, sanitized): (STTStreamContextBinder, STTContext?) = try lock.withLock {
            guard !isClosed else {
                throw YoozEngineError.serverError(
                    statusCode: 409,
                    code: "stream_closed",
                    message: "Cannot reset a closed STT stream"
                )
            }
            var next = binder
            let bound = try next.bind(context)
            return (next, bound)
        }

        let payload = STTStreamResetRequest(context: sanitized)
        let data = try JSONEncoder().encode(payload)
        guard let text = String(data: data, encoding: .utf8) else {
            throw YoozEngineError.decodingError("Failed to encode STT stream reset frame as UTF-8")
        }
        try await task.send(.string(text))

        lock.withLock {
            if !isClosed {
                binder = candidate
            }
        }
    }

    func receive() async throws -> StreamingSTTResult? {
        let decoder = JSONDecoder()
        while true {
            let message: URLSessionWebSocketTask.Message
            do {
                message = try await task.receive()
            } catch is CancellationError {
                return nil
            } catch let urlError as URLError
                where urlError.code == .cancelled || urlError.code == .networkConnectionLost {
                return nil
            } catch let nsError as NSError
                where nsError.domain == NSPOSIXErrorDomain && nsError.code == 57 {
                // POSIX error 57: socket is not connected (graceful close)
                return nil
            }

            let data: Data
            switch message {
            case .string(let text):
                guard let utf8 = text.data(using: .utf8) else {
                    throw YoozEngineError.decodingError("Received non-UTF8 text from WebSocket")
                }
                data = utf8
            case .data(let raw):
                data = raw
            @unknown default:
                throw YoozEngineError.invalidResponse
            }

            if let envelope = try? decoder.decode(WSControlEnvelope.self, from: data) {
                switch envelope.type {
                case "ready", "reset_ack", "warning":
                    continue
                case "error":
                    let message = envelope.message ?? "Unknown WebSocket STT error"
                    if let code = envelope.code {
                        let status = code == "stale_session_generation" ? 409 : 400
                        throw YoozEngineError.serverError(
                            statusCode: status,
                            code: code,
                            message: message
                        )
                    }
                    throw YoozEngineError.webSocketError(message)
                default:
                    break
                }
            }

            return try decoder.decode(StreamingSTTResult.self, from: data)
        }
    }

    func close() {
        lock.lock()
        isClosed = true
        binder.clearBoundContext()
        lock.unlock()
        task.cancel(with: .normalClosure, reason: nil)
    }
}

private struct WSControlEnvelope: Decodable {
    let type: String
    let message: String?
    let code: String?
}
