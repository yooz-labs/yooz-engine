// ByteProgressTracker.swift
// EngineCore
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import HuggingFace

// MARK: - Internal Concurrency & Delegate Types

struct ResponseHeaderMetadata: Sendable {
    var commitHash: String?
    var normalizedEtag: String?

    init() {}

    init(response: URLResponse?) {
        guard let http = response as? HTTPURLResponse else { return }
        self.commitHash = Self.trimmedHeader(http, "X-Repo-Commit")
        let rawEtag = Self.trimmedHeader(http, "X-Linked-Etag") ?? Self.trimmedHeader(http, "ETag")
        self.normalizedEtag = rawEtag.map(Self.normalizeEtag)
    }

    mutating func merge(from response: HTTPURLResponse) {
        let parsed = ResponseHeaderMetadata(response: response)
        if commitHash == nil, let commit = parsed.commitHash {
            commitHash = commit
        }
        if normalizedEtag == nil, let etag = parsed.normalizedEtag {
            normalizedEtag = etag
        }
    }

    private static func trimmedHeader(_ response: HTTPURLResponse, _ name: String) -> String? {
        guard let value = response.value(forHTTPHeaderField: name)?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            !value.isEmpty
        else {
            return nil
        }
        return value
    }

    private static func normalizeEtag(_ raw: String) -> String {
        var value = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if value.hasPrefix("W/") {
            value = String(value.dropFirst(2))
        }
        if value.hasPrefix("\""), value.hasSuffix("\""), value.count >= 2 {
            value = String(value.dropFirst().dropLast())
        }
        return value
    }
}

struct DownloadedFileResult: Sendable {
    let stagedURL: URL
    let redirectMetadata: ResponseHeaderMetadata
    let finalMetadata: ResponseHeaderMetadata
}

final class ResolvedCommitTracker: @unchecked Sendable {
    private let lock = NSLock()
    private var commit: String?
    private var isVerifiedHash = false

    var latest: String? {
        lock.withLock { commit }
    }

    func record(_ value: String, isCommitHash: Bool) {
        lock.withLock {
            if commit == nil || (isCommitHash && !isVerifiedHash) {
                commit = value
                isVerifiedHash = isCommitHash
            }
        }
    }
}

final class StoredEntryTracker: @unchecked Sendable {
    private let lock = NSLock()
    private var records: [ByteProgressHubDownloader.StoredEntryRecord] = []

    func record(_ item: ByteProgressHubDownloader.StoredEntryRecord) {
        lock.withLock { records.append(item) }
    }

    func snapshot() -> [ByteProgressHubDownloader.StoredEntryRecord] {
        lock.withLock { records }
    }
}

final class AggregateByteTracker: @unchecked Sendable {
    private struct ActiveTask {
        var expectedBytes: Int64
        var writtenBytes: Int64
        var hadKnownSize: Bool
        var hasResolvedExpectedSize: Bool
    }

    private let lock = NSLock()
    private var totalBytes: Int64
    private var completedFileBytes: Int64
    private var remainingFileCount: Int
    private var pendingUnknownSizeCount: Int
    private var activeTasks: [Int: ActiveTask] = [:]
    private var lastEmittedPercent: Int = -1
    private let progressHandler: (@Sendable (ByteProgressSnapshotUpdate) -> Void)?

    init(
        initialCompletedBytes: Int64,
        initialTotalBytes: Int64,
        remainingFileCount: Int,
        pendingUnknownSizeCount: Int,
        progressHandler: (@Sendable (ByteProgressSnapshotUpdate) -> Void)?
    ) {
        self.completedFileBytes = initialCompletedBytes
        self.totalBytes = initialTotalBytes
        self.remainingFileCount = max(0, remainingFileCount)
        self.pendingUnknownSizeCount = max(0, pendingUnknownSizeCount)
        self.progressHandler = progressHandler
    }

    func emitInitial() {
        let update: ByteProgressSnapshotUpdate? = lock.withLock {
            let maxFraction = isStillInFlightLocked() ? 0.99 : 1.0
            let maxPercent = isStillInFlightLocked() ? 99 : 100
            let rawFraction: Double
            if totalBytes > 0 {
                rawFraction = Double(completedFileBytes) / Double(totalBytes)
            } else {
                rawFraction = 0.0
            }
            let clamped = min(max(rawFraction, 0.0), maxFraction)
            let percent = min(Int((clamped * 100.0).rounded(.down)), maxPercent)
            lastEmittedPercent = percent
            return ByteProgressSnapshotUpdate(
                completedBytes: completedFileBytes,
                totalBytes: totalBytes,
                fractionCompleted: clamped
            )
        }
        if let update {
            progressHandler?(update)
        }
    }

    func registerTask(taskID: Int, knownSize: Int64?) {
        lock.withLock {
            let hasKnown = knownSize != nil
            activeTasks[taskID] = ActiveTask(
                expectedBytes: knownSize ?? 0,
                writtenBytes: 0,
                hadKnownSize: hasKnown,
                hasResolvedExpectedSize: hasKnown
            )
        }
    }

    func updateTask(
        taskID: Int,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        let update: ByteProgressSnapshotUpdate? = lock.withLock {
            var task = activeTasks[taskID] ?? ActiveTask(
                expectedBytes: 0,
                writtenBytes: 0,
                hadKnownSize: false,
                hasResolvedExpectedSize: false
            )

            if !task.hasResolvedExpectedSize, totalBytesExpectedToWrite > 0 {
                task.hasResolvedExpectedSize = true
                pendingUnknownSizeCount = max(0, pendingUnknownSizeCount - 1)
                if totalBytesExpectedToWrite > task.expectedBytes {
                    totalBytes += (totalBytesExpectedToWrite - task.expectedBytes)
                    task.expectedBytes = totalBytesExpectedToWrite
                }
            } else if !task.hadKnownSize,
                      totalBytesExpectedToWrite > 0,
                      totalBytesExpectedToWrite > task.expectedBytes {
                totalBytes += (totalBytesExpectedToWrite - task.expectedBytes)
                task.expectedBytes = totalBytesExpectedToWrite
            }

            if totalBytesWritten > task.expectedBytes {
                totalBytes += (totalBytesWritten - task.expectedBytes)
                task.expectedBytes = totalBytesWritten
            }

            task.writtenBytes = max(task.writtenBytes, totalBytesWritten)
            activeTasks[taskID] = task

            return makeUpdateIfPercentAdvancedLocked()
        }
        if let update {
            progressHandler?(update)
        }
    }

    func finishTask(taskID: Int, finalBytes: Int64) {
        let update: ByteProgressSnapshotUpdate? = lock.withLock {
            let task = activeTasks.removeValue(forKey: taskID)
            if let task, !task.hasResolvedExpectedSize {
                pendingUnknownSizeCount = max(0, pendingUnknownSizeCount - 1)
            }
            remainingFileCount = max(0, remainingFileCount - 1)
            let previousExpected = task?.expectedBytes ?? 0
            let previousWritten = task?.writtenBytes ?? 0
            let effective = max(previousExpected, max(previousWritten, finalBytes))
            if effective > previousExpected {
                totalBytes += (effective - previousExpected)
            }
            completedFileBytes += effective
            return makeUpdateIfPercentAdvancedLocked()
        }
        if let update {
            progressHandler?(update)
        }
    }

    func failTask(taskID: Int) {
        lock.withLock {
            if let task = activeTasks.removeValue(forKey: taskID), !task.hasResolvedExpectedSize {
                pendingUnknownSizeCount = max(0, pendingUnknownSizeCount - 1)
            }
        }
    }

    func emitFinalIfNeeded() {
        let update: ByteProgressSnapshotUpdate? = lock.withLock {
            guard lastEmittedPercent < 100 else { return nil }
            lastEmittedPercent = 100
            let finalTotal = max(totalBytes, max(completedFileBytes, 1))
            return ByteProgressSnapshotUpdate(
                completedBytes: finalTotal,
                totalBytes: finalTotal,
                fractionCompleted: 1.0
            )
        }
        if let update {
            progressHandler?(update)
        }
    }

    private func isStillInFlightLocked() -> Bool {
        remainingFileCount > 0 || pendingUnknownSizeCount > 0 || !activeTasks.isEmpty
    }

    private func makeUpdateIfPercentAdvancedLocked() -> ByteProgressSnapshotUpdate? {
        guard totalBytes > 0 else { return nil }
        let inFlight = activeTasks.values.reduce(Int64(0)) { $0 + $1.writtenBytes }
        let completed = min(completedFileBytes + inFlight, totalBytes)
        let rawFraction = Double(completed) / Double(totalBytes)
        // Reserve 100% (1.0) exclusively for `emitFinalIfNeeded()` after all files
        // complete and are stored, so unknown-size transfers or missing Content-Length
        // never latch `lastEmittedPercent = 100` mid-download.
        let clamped = min(max(rawFraction, 0.0), 0.99)
        let percent = min(Int((clamped * 100.0).rounded(.down)), 99)
        guard percent > lastEmittedPercent else { return nil }
        lastEmittedPercent = percent
        return ByteProgressSnapshotUpdate(
            completedBytes: completed,
            totalBytes: totalBytes,
            fractionCompleted: clamped
        )
    }
}

private final class TaskCancellationBox: @unchecked Sendable {
    private let lock = NSLock()
    private var isCancelled = false
    private var task: URLSessionDownloadTask?

    /// Attach a created task. Returns `false` if cancellation already occurred.
    func attach(_ task: URLSessionDownloadTask) -> Bool {
        lock.withLock {
            if isCancelled {
                return false
            }
            self.task = task
            return true
        }
    }

    func cancel() {
        let toCancel: URLSessionDownloadTask? = lock.withLock {
            isCancelled = true
            return task
        }
        toCancel?.cancel()
    }
}

final class SessionDownloadDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
    private struct TaskState {
        var continuation: CheckedContinuation<DownloadedFileResult, Error>?
        var redirectMetadata = ResponseHeaderMetadata()
        var stagedURL: URL?
        var stagedSize: Int64 = 0
        var stageError: Error?
    }

    private let lock = NSLock()
    private var states: [Int: TaskState] = [:]
    private let tracker: AggregateByteTracker
    private let stagingDirectory: URL

    init(tracker: AggregateByteTracker, stagingDirectory: URL) {
        self.tracker = tracker
        self.stagingDirectory = stagingDirectory
    }

    func download(
        request: URLRequest,
        using session: URLSession,
        knownSize: Int64?
    ) async throws -> DownloadedFileResult {
        try Task.checkCancellation()
        let cancellationBox = TaskCancellationBox()

        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                let task = session.downloadTask(with: request)
                let taskID = task.taskIdentifier

                guard cancellationBox.attach(task) else {
                    task.cancel()
                    continuation.resume(throwing: CancellationError())
                    return
                }

                lock.withLock {
                    states[taskID] = TaskState(continuation: continuation)
                }
                tracker.registerTask(taskID: taskID, knownSize: knownSize)
                task.resume()
            }
        } onCancel: {
            cancellationBox.cancel()
        }
    }

    // MARK: - URLSessionTaskDelegate

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping (URLRequest?) -> Void
    ) {
        lock.withLock {
            states[task.taskIdentifier]?.redirectMetadata.merge(from: response)
        }

        // Strip Authorization whenever scheme, host, or effective port changes
        // (e.g. HF Hub -> CDN, https -> http downgrade, or port change).
        var redirectRequest = request
        if !Self.isSameOrigin(response.url, request.url) {
            redirectRequest.setValue(nil, forHTTPHeaderField: "Authorization")
        }
        completionHandler(redirectRequest)
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        let state = lock.withLock {
            states.removeValue(forKey: task.taskIdentifier)
        }
        guard let continuation = state?.continuation else { return }

        if let error {
            tracker.failTask(taskID: task.taskIdentifier)
            if let stagedURL = state?.stagedURL {
                try? FileManager.default.removeItem(at: stagedURL)
            }
            if let urlError = error as? URLError, urlError.code == .cancelled {
                continuation.resume(throwing: CancellationError())
            } else {
                continuation.resume(throwing: error)
            }
            return
        }

        if let stageError = state?.stageError {
            tracker.failTask(taskID: task.taskIdentifier)
            if let stagedURL = state?.stagedURL {
                try? FileManager.default.removeItem(at: stagedURL)
            }
            continuation.resume(throwing: stageError)
            return
        }

        guard let stagedURL = state?.stagedURL else {
            tracker.failTask(taskID: task.taskIdentifier)
            continuation.resume(throwing: HTTPClientError.unexpectedError(
                "Download completed without producing a temporary file"
            ))
            return
        }

        tracker.finishTask(taskID: task.taskIdentifier, finalBytes: state?.stagedSize ?? 0)
        let result = DownloadedFileResult(
            stagedURL: stagedURL,
            redirectMetadata: state?.redirectMetadata ?? ResponseHeaderMetadata(),
            finalMetadata: ResponseHeaderMetadata(response: task.response)
        )
        continuation.resume(returning: result)
    }

    // MARK: - URLSessionDownloadDelegate

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        tracker.updateTask(
            taskID: downloadTask.taskIdentifier,
            totalBytesWritten: totalBytesWritten,
            totalBytesExpectedToWrite: totalBytesExpectedToWrite
        )
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        guard let http = downloadTask.response as? HTTPURLResponse else {
            lock.withLock {
                states[downloadTask.taskIdentifier]?.stageError = HTTPClientError.unexpectedError(
                    "Invalid response from server: \(String(describing: downloadTask.response))"
                )
            }
            return
        }

        guard (200..<300).contains(http.statusCode) else {
            let bodySnippet = Self.readErrorSnippet(from: location) ?? "HTTP \(http.statusCode)"
            lock.withLock {
                states[downloadTask.taskIdentifier]?.stageError = HTTPClientError.responseError(
                    response: http,
                    detail: bodySnippet
                )
            }
            return
        }

        // Foundation deletes `location` immediately after this delegate callback returns,
        // so synchronously move the downloaded file to a staging path on the cache volume.
        let stagingURL = stagingDirectory
            .appendingPathComponent(".tmp.\(UUID().uuidString)")
        do {
            try FileManager.default.createDirectory(
                at: stagingDirectory,
                withIntermediateDirectories: true
            )
            try FileManager.default.moveItem(at: location, to: stagingURL)
            let attrs = try? FileManager.default.attributesOfItem(atPath: stagingURL.path)
            let fileSize = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
            lock.withLock {
                states[downloadTask.taskIdentifier]?.stagedURL = stagingURL
                states[downloadTask.taskIdentifier]?.stagedSize = fileSize
            }
        } catch {
            try? FileManager.default.removeItem(at: stagingURL)
            lock.withLock {
                states[downloadTask.taskIdentifier]?.stageError = error
            }
        }
    }

    // MARK: - Helpers

    private static func isSameOrigin(_ lhs: URL?, _ rhs: URL?) -> Bool {
        guard let lhs, let rhs else { return false }
        guard let lhsScheme = lhs.scheme?.lowercased(),
              let rhsScheme = rhs.scheme?.lowercased(),
              lhsScheme == rhsScheme
        else {
            return false
        }
        guard let lhsHost = lhs.host?.lowercased(),
              let rhsHost = rhs.host?.lowercased(),
              lhsHost == rhsHost
        else {
            return false
        }
        let defaultPort: Int? = (lhsScheme == "https") ? 443 : (lhsScheme == "http" ? 80 : nil)
        return (lhs.port ?? defaultPort) == (rhs.port ?? defaultPort)
    }

    private static func readErrorSnippet(from location: URL, maxBytes: Int = 512) -> String? {
        guard let handle = try? FileHandle(forReadingFrom: location) else { return nil }
        defer { try? handle.close() }
        guard let data = try? handle.read(upToCount: maxBytes), !data.isEmpty else { return nil }
        return String(data: data, encoding: .utf8)
    }
}
