import Foundation

/// Single-consumer async channel for streaming STT results.
///
/// `yield` / `finish` are called from the producer (the XPC callback, or the
/// in-process transcriber drain); `receive()` is the consumer. It is
/// **cancellation-safe**: a consumer whose task is cancelled while suspended is
/// resumed with `CancellationError` rather than leaking the continuation (which
/// would trap on deallocation). Buffers when the consumer isn't waiting.
@_spi(StreamingTransport) public final class STTResultChannel: @unchecked Sendable {
    private let lock = NSLock()
    private var queue: [StreamingSTTResult] = []
    private var recordingID: UInt64 = 0
    private var finished = false
    private var failure: Error?
    private var waiter: CheckedContinuation<StreamingSTTResult?, Error>?

    public init() {}

    /// Commit a reset before waking its caller. A result already handed to
    /// a suspended consumer is checked again when that consumer resumes.
    public func advanceRecording() {
        lock.withLock {
            recordingID += 1
            queue.removeAll(keepingCapacity: true)
        }
    }

    /// Stamp an unstamped result at the point of publication. The producer
    /// serializes publication with reset (or with ack handling on a WebSocket).
    public func yieldForCurrentRecording(_ result: StreamingSTTResult) {
        let id = lock.withLock { recordingID }
        yield(result.forRecording(id))
    }

    /// Hand a result to a waiting `receive()`, or buffer it. No-op after finish.
    func yield(_ result: StreamingSTTResult) {
        lock.lock()
        if finished || (result.recordingID ?? 0) != recordingID {
            lock.unlock()
            return
        }
        if let waiter {
            self.waiter = nil
            lock.unlock()
            waiter.resume(returning: result)
            return
        }
        queue.append(result)
        lock.unlock()
    }

    /// End the stream — `nil` is a clean close, otherwise the error surfaces from
    /// `receive()`. Idempotent.
    public func finish(throwing error: Error? = nil) {
        lock.lock()
        if finished {
            lock.unlock()
            return
        }
        finished = true
        failure = error
        if let waiter {
            self.waiter = nil
            lock.unlock()
            if let error {
                waiter.resume(throwing: error)
            } else {
                waiter.resume(returning: nil)
            }
            return
        }
        lock.unlock()
    }

    /// Next buffered result, or suspend until one arrives / the stream ends.
    /// Returns nil at a clean end; throws the finish error (or `CancellationError`).
    ///
    /// The lock is only touched from the synchronous helpers below — never
    /// directly in this `async` body (`NSLock` is `noasync`).
    public func receive() async throws -> StreamingSTTResult? {
        while let result = try await nextResult() {
            if lock.withLock({ (result.recordingID ?? 0) == recordingID }) {
                return result
            }
        }
        return nil
    }

    private func nextResult() async throws -> StreamingSTTResult? {
        switch dequeueOrSuspend() {
        case .value(let result):
            return result
        case .finished(let error):
            if let error { throw error }
            return nil
        case .suspend:
            return try await withTaskCancellationHandler {
                try await withCheckedThrowingContinuation { continuation in
                    register(continuation)
                }
            } onCancel: {
                resumeWaiterWithCancellation()
            }
        }
    }

    private enum FastPath {
        case value(StreamingSTTResult)
        case finished(Error?)
        case suspend
    }

    private func dequeueOrSuspend() -> FastPath {
        lock.lock()
        defer { lock.unlock() }
        if !queue.isEmpty { return .value(queue.removeFirst()) }
        if finished { return .finished(failure) }
        return .suspend
    }

    /// Register a waiting continuation, re-checking state (yield/finish/cancel
    /// may have raced since `dequeueOrSuspend`).
    private func register(_ continuation: CheckedContinuation<StreamingSTTResult?, Error>) {
        lock.lock()
        if !queue.isEmpty {
            let result = queue.removeFirst()
            lock.unlock()
            continuation.resume(returning: result)
            return
        }
        if finished {
            let pendingError = failure
            lock.unlock()
            if let pendingError {
                continuation.resume(throwing: pendingError)
            } else {
                continuation.resume(returning: nil)
            }
            return
        }
        if Task.isCancelled {
            lock.unlock()
            continuation.resume(throwing: CancellationError())
            return
        }
        waiter = continuation
        lock.unlock()
    }

    private func resumeWaiterWithCancellation() {
        lock.lock()
        let pending = waiter
        waiter = nil
        lock.unlock()
        pending?.resume(throwing: CancellationError())
    }
}
