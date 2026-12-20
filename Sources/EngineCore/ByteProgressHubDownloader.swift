// ByteProgressHubDownloader.swift
// EngineCore
//
// Copyright 2026 Yooz Labs. All rights reserved.

import CryptoKit
import Darwin
import Foundation
import HuggingFace
import os.log

/// Byte-accurate aggregate download progress snapshot emitted by
/// ``ByteProgressHubDownloader``.
public struct ByteProgressSnapshotUpdate: Sendable, Equatable {
    /// Total bytes completed across cached + in-flight + finished files.
    public let completedBytes: Int64
    /// Total bytes expected across all matching files in the snapshot.
    public let totalBytes: Int64
    /// Fraction completed in `[0.0, 1.0]`.
    public let fractionCompleted: Double

    public init(completedBytes: Int64, totalBytes: Int64, fractionCompleted: Double) {
        self.completedBytes = completedBytes
        self.totalBytes = totalBytes
        self.fractionCompleted = fractionCompleted
    }
}

/// Shared Hugging Face Hub snapshot downloader that emits genuine 1%
/// byte-accurate progress for both STT (Parakeet / FastConformer) and LLM
/// (Touch-Up / MLX) models.
///
/// ## Why this exists
/// `swift-huggingface` 0.9.0's `HubClient.downloadFile` passes a
/// `URLSessionDownloadDelegate` as the per-task `delegate:` argument to
/// `URLSession.download(for:delegate:)`. Because that parameter is typed
/// `(any URLSessionTaskDelegate)?`, Foundation never invokes
/// `urlSession(_:downloadTask:didWriteData:totalBytesWritten:totalBytesExpectedToWrite:)`,
/// so `HubClient.downloadSnapshot` only updates `Progress` when whole files
/// finish (stalling at 0% for single-blob models or jumping 0→33→100%).
///
/// This downloader creates a temporary `URLSession` with a **session-level**
/// `URLSessionDownloadDelegate` so Foundation delivers per-chunk byte callbacks
/// on every received packet, aggregates bytes across all files in the snapshot,
/// emits monotonic 1% increments (`0%..100%`), stores blobs and symlinks via
/// `HubCache.storeFile(...)` (preserving exact Python / `HubCache` /
/// `ModelStore.collapseSnapshots` compatibility), and invalidates the session
/// on completion or cancellation to avoid delegate retain cycles.
public final class ByteProgressHubDownloader: Sendable {
    public static let shared = ByteProgressHubDownloader()

    private let hubClient: HubClient
    private let cache: HubCache
    private let sessionConfiguration: URLSessionConfiguration
    private let maxConcurrentDownloads: Int
    private let onDelegateCreated: (@Sendable (AnyObject) -> Void)?
    private let logger = Logger(
        subsystem: "live.yooz.engine",
        category: "ByteProgressHubDownloader"
    )

    public init(
        hubClient: HubClient = .default,
        cache: HubCache? = nil,
        sessionConfiguration: URLSessionConfiguration = .default,
        maxConcurrentDownloads: Int = 4
    ) {
        self.hubClient = hubClient
        self.cache = cache ?? hubClient.cache ?? .default
        self.sessionConfiguration = sessionConfiguration
        self.maxConcurrentDownloads = max(1, maxConcurrentDownloads)
        self.onDelegateCreated = nil
    }

    /// Internal initializer with delegate observation hook for leak/invalidation tests.
    init(
        hubClient: HubClient,
        cache: HubCache,
        sessionConfiguration: URLSessionConfiguration,
        maxConcurrentDownloads: Int = 4,
        onDelegateCreated: (@Sendable (AnyObject) -> Void)?
    ) {
        self.hubClient = hubClient
        self.cache = cache
        self.sessionConfiguration = sessionConfiguration
        self.maxConcurrentDownloads = max(1, maxConcurrentDownloads)
        self.onDelegateCreated = onDelegateCreated
    }

    /// Download (or resolve from cache) a Hugging Face repository snapshot with
    /// genuine 1% byte-accurate progress reporting.
    ///
    /// - Parameters:
    ///   - repo: Hugging Face repository identifier (`namespace/name`).
    ///   - kind: Repository kind (`.model`, `.dataset`, `.space`).
    ///   - revision: Branch, tag, or 40-char commit hash (defaults to `"main"`).
    ///   - globs: Optional `fnmatch` glob patterns (empty means all files).
    ///   - localFilesOnly: When `true`, resolve from `HubCache` without network
    ///     calls or throw `HubCacheError.cachedPathResolutionFailed`.
    ///   - progressHandler: Optional callback invoked on every monotonic 1%
    ///     increment from initial progress through `1.0`.
    /// - Returns: Local snapshot directory URL under `HubCache`.
    public func downloadSnapshot(
        of repo: Repo.ID,
        kind: Repo.Kind = .model,
        revision: String = "main",
        matching globs: [String] = [],
        localFilesOnly: Bool = false,
        progressHandler: (@Sendable (ByteProgressSnapshotUpdate) -> Void)? = nil
    ) async throws -> URL {
        try Task.checkCancellation()

        // Fast path: offline mode resolves strictly from local HubCache.
        if localFilesOnly {
            guard let cachedURL = cachedSnapshotPathForLocalFilesOnly(
                repo: repo,
                kind: kind,
                revision: revision,
                matching: globs
            ) else {
                throw HubCacheError.cachedPathResolutionFailed(repo.description)
            }
            progressHandler?(ByteProgressSnapshotUpdate(
                completedBytes: 1,
                totalBytes: 1,
                fractionCompleted: 1.0
            ))
            return cachedURL
        }

        // Fast path: pinned commit hash whose metadata & files are already on disk.
        if Self.isCommitHash(revision),
           let completeSnapshot = cachedSnapshotPathFromMetadata(
               repo: repo,
               kind: kind,
               commitHash: revision,
               matching: globs
           ) {
            progressHandler?(ByteProgressSnapshotUpdate(
                completedBytes: 1,
                totalBytes: 1,
                fractionCompleted: 1.0
            ))
            return completeSnapshot
        }

        // List repository tree entries; fall back to local cache on network error.
        let allEntries: [Git.TreeEntry]
        do {
            allEntries = try await hubClient.listFiles(
                in: repo,
                kind: kind,
                revision: revision,
                recursive: true
            )
        } catch is CancellationError {
            throw CancellationError()
        } catch {
            if let fallbackURL = cachedSnapshotPathForLocalFilesOnly(
                repo: repo,
                kind: kind,
                revision: revision,
                matching: globs
            ) {
                progressHandler?(ByteProgressSnapshotUpdate(
                    completedBytes: 1,
                    totalBytes: 1,
                    fractionCompleted: 1.0
                ))
                return fallbackURL
            }
            throw error
        }

        try Task.checkCancellation()

        // Filter out directories and apply fnmatch globs (matching HubClient semantics).
        let matchingEntries = allEntries.filter { entry in
            guard entry.type != .directory else { return false }
            guard !globs.isEmpty else { return true }
            return globs.contains { glob in
                fnmatch(glob, entry.path, 0) == 0
            }
        }

        for entry in matchingEntries {
            try Self.validateEntryPath(entry.path)
        }

        // Account for already-cached files and compute aggregate byte total.
        var totalBytes: Int64 = 0
        var cachedBytes: Int64 = 0
        var uncachedEntries: [Git.TreeEntry] = []

        for entry in matchingEntries {
            let entrySize = entry.size.map { Int64(max($0, 0)) }
            if let cachedFile = cache.cachedFilePath(
                repo: repo,
                kind: kind,
                revision: revision,
                filename: entry.path
            ) {
                let size = entrySize ?? Self.fileSizeIfExists(at: cachedFile)
                cachedBytes += size
                totalBytes += size
            } else {
                uncachedEntries.append(entry)
                if let size = entrySize {
                    totalBytes += size
                }
            }
        }

        // Everything matching the globs is already cached locally.
        if uncachedEntries.isEmpty {
            let resolvedCommit = Self.isCommitHash(revision)
                ? revision
                : cache.resolveRevision(repo: repo, kind: kind, ref: revision) ?? revision
            let snapshotPath = try cache.snapshotPath(
                repo: repo,
                kind: kind,
                commitHash: resolvedCommit
            )
            let finalTotal = max(totalBytes, 1)
            progressHandler?(ByteProgressSnapshotUpdate(
                completedBytes: finalTotal,
                totalBytes: finalTotal,
                fractionCompleted: 1.0
            ))
            return snapshotPath
        }

        // Prepare aggregate byte tracker and session-level download delegate.
        let tracker = AggregateByteTracker(
            initialCompletedBytes: cachedBytes,
            initialTotalBytes: totalBytes,
            progressHandler: progressHandler
        )
        tracker.emitInitial()

        let delegate = SessionDownloadDelegate(tracker: tracker)
        onDelegateCreated?(delegate)

        let session = URLSession(
            configuration: sessionConfiguration,
            delegate: delegate,
            delegateQueue: nil
        )

        let bearerToken = await hubClient.bearerToken
        let userAgent = hubClient.userAgent
        let commitTracker = ResolvedCommitTracker()

        let context = EntryDownloadContext(
            repo: repo,
            kind: kind,
            revision: revision,
            bearerToken: bearerToken,
            userAgent: userAgent,
            session: session,
            delegate: delegate
        )

        do {
            try await withThrowingTaskGroup(of: Void.self) { group in
                var activeCount = 0
                for entry in uncachedEntries {
                    try Task.checkCancellation()
                    while activeCount >= maxConcurrentDownloads {
                        if try await group.next() != nil {
                            activeCount -= 1
                        }
                    }

                    group.addTask { [self] in
                        let commit = try await self.downloadAndStoreEntry(entry, context: context)
                        if let commit {
                            commitTracker.record(commit)
                        }
                    }
                    activeCount += 1
                }

                for try await _ in group {}
            }

            session.finishTasksAndInvalidate()
        } catch {
            session.invalidateAndCancel()
            throw error
        }

        try Task.checkCancellation()

        let resolvedCommit =
            commitTracker.latest
            ?? (Self.isCommitHash(revision)
                ? revision
                : cache.resolveRevision(repo: repo, kind: kind, ref: revision))
            ?? revision

        if Self.isCommitHash(resolvedCommit) {
            try? saveCachedSnapshotMetadata(
                entries: allEntries,
                repo: repo,
                kind: kind,
                commitHash: resolvedCommit
            )
        }

        tracker.emitFinalIfNeeded()

        return try cache.snapshotPath(
            repo: repo,
            kind: kind,
            commitHash: resolvedCommit
        )
    }

    // MARK: - Single File Download + Store

    private struct EntryDownloadContext: @unchecked Sendable {
        let repo: Repo.ID
        let kind: Repo.Kind
        let revision: String
        let bearerToken: String?
        let userAgent: String?
        let session: URLSession
        let delegate: SessionDownloadDelegate
    }

    private func downloadAndStoreEntry(
        _ entry: Git.TreeEntry,
        context: EntryDownloadContext
    ) async throws -> String? {
        try Task.checkCancellation()

        // Re-check cache in case a sibling task populated this file.
        if cache.cachedFilePath(
            repo: context.repo,
            kind: context.kind,
            revision: context.revision,
            filename: entry.path
        ) != nil {
            return nil
        }

        let url = resolveFileURL(
            repo: context.repo,
            kind: context.kind,
            revision: context.revision,
            repoPath: entry.path
        )
        var request = URLRequest(url: url)
        request.httpMethod = "GET"
        if let bearerToken = context.bearerToken, !bearerToken.isEmpty {
            request.setValue("Bearer \(bearerToken)", forHTTPHeaderField: "Authorization")
        }
        if let userAgent = context.userAgent, !userAgent.isEmpty {
            request.setValue(userAgent, forHTTPHeaderField: "User-Agent")
        }

        let knownSize = entry.size.map { Int64(max($0, 0)) }
        let result = try await context.delegate.download(
            request: request,
            using: context.session,
            knownSize: knownSize
        )
        defer { try? FileManager.default.removeItem(at: result.stagedURL) }

        try Task.checkCancellation()

        let commitHash =
            result.redirectMetadata.commitHash
            ?? result.finalMetadata.commitHash
            ?? (Self.isCommitHash(context.revision) ? context.revision : nil)
            ?? entry.lastCommit?.id
            ?? cache.resolveRevision(repo: context.repo, kind: context.kind, ref: context.revision)
            ?? context.revision

        let etag: String
        if let candidate = result.redirectMetadata.normalizedEtag
            ?? result.finalMetadata.normalizedEtag
            ?? entry.oid,
           !candidate.isEmpty {
            etag = candidate
        } else {
            etag = try Self.sha256Hex(ofFileAt: result.stagedURL)
        }

        try await cache.storeFile(
            at: result.stagedURL,
            repo: context.repo,
            kind: context.kind,
            revision: commitHash,
            filename: entry.path,
            etag: etag,
            ref: context.revision != commitHash ? context.revision : nil
        )

        return commitHash
    }

    private func resolveFileURL(
        repo: Repo.ID,
        kind: Repo.Kind,
        revision: String,
        repoPath: String
    ) -> URL {
        var url = hubClient.host
        if kind != .model {
            url = url.appendingPathComponent(kind.pluralized)
        }
        url = url
            .appendingPathComponent(repo.namespace)
            .appendingPathComponent(repo.name)
            .appendingPathComponent("resolve")
            .appendingPathComponent(revision)
        for component in repoPath.split(separator: "/") {
            url = url.appendingPathComponent(String(component))
        }
        return url
    }

    // MARK: - Local Cache Helpers

    private struct CachedSnapshotMetadata: Codable {
        let entries: [Git.TreeEntry]
    }

    private func metadataURL(
        repo: Repo.ID,
        kind: Repo.Kind,
        commitHash: String
    ) -> URL {
        cache.metadataDirectory(repo: repo, kind: kind)
            .appendingPathComponent("\(commitHash).json")
    }

    private func saveCachedSnapshotMetadata(
        entries: [Git.TreeEntry],
        repo: Repo.ID,
        kind: Repo.Kind,
        commitHash: String
    ) throws {
        let url = metadataURL(repo: repo, kind: kind, commitHash: commitHash)
        let data = try JSONEncoder().encode(CachedSnapshotMetadata(entries: entries))
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try data.write(to: url, options: .atomic)
    }

    private func cachedSnapshotPathFromMetadata(
        repo: Repo.ID,
        kind: Repo.Kind,
        commitHash: String,
        matching globs: [String]
    ) -> URL? {
        let metaURL = metadataURL(repo: repo, kind: kind, commitHash: commitHash)
        guard let data = try? Data(contentsOf: metaURL),
              let metadata = try? JSONDecoder().decode(CachedSnapshotMetadata.self, from: data)
        else {
            return nil
        }

        guard let snapshotPath = try? cache.snapshotPath(
            repo: repo,
            kind: kind,
            commitHash: commitHash
        ) else {
            return nil
        }

        let required = metadata.entries.filter { entry in
            guard entry.type != .directory else { return false }
            guard !globs.isEmpty else { return true }
            return globs.contains { glob in
                fnmatch(glob, entry.path, 0) == 0
            }
        }

        let isComplete = required.allSatisfy { entry in
            FileManager.default.fileExists(
                atPath: snapshotPath.appendingPathComponent(entry.path).path
            )
        }
        return isComplete ? snapshotPath : nil
    }

    private func cachedSnapshotPathForLocalFilesOnly(
        repo: Repo.ID,
        kind: Repo.Kind,
        revision: String,
        matching globs: [String]
    ) -> URL? {
        let resolvedCommit = Self.isCommitHash(revision)
            ? revision
            : cache.resolveRevision(repo: repo, kind: kind, ref: revision) ?? revision

        if Self.isCommitHash(resolvedCommit),
           let complete = cachedSnapshotPathFromMetadata(
               repo: repo,
               kind: kind,
               commitHash: resolvedCommit,
               matching: globs
           ) {
            return complete
        }

        guard let snapshotPath = try? cache.snapshotPath(
            repo: repo,
            kind: kind,
            commitHash: resolvedCommit
        ) else {
            return nil
        }
        guard FileManager.default.fileExists(atPath: snapshotPath.path) else {
            return nil
        }
        guard !globs.isEmpty else {
            return snapshotPath
        }
        guard let enumerator = FileManager.default.enumerator(
            at: snapshotPath,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey],
            options: [.skipsHiddenFiles]
        ) else {
            return nil
        }

        while let fileURL = enumerator.nextObject() as? URL {
            let values = try? fileURL.resourceValues(
                forKeys: [.isRegularFileKey, .isSymbolicLinkKey]
            )
            guard values?.isRegularFile == true || values?.isSymbolicLink == true else {
                continue
            }
            let relative = Self.relativePath(from: fileURL, baseDirectory: snapshotPath)
            if globs.contains(where: { fnmatch($0, relative, 0) == 0 }) {
                return snapshotPath
            }
        }
        return nil
    }

    // MARK: - Path & Hash Utilities

    private static func isCommitHash(_ revision: String) -> Bool {
        revision.count == 40 && revision.allSatisfy(\.isHexDigit)
    }

    private static func validateEntryPath(_ path: String) throws {
        guard !path.isEmpty, !path.hasPrefix("/") else {
            throw HubCacheError.invalidPathComponent(path)
        }
        let components = path.split(separator: "/")
        guard !components.contains("..") else {
            throw HubCacheError.invalidPathComponent(path)
        }
    }

    private static func fileSizeIfExists(at url: URL) -> Int64 {
        let resolved = url.resolvingSymlinksInPath()
        let attrs = try? FileManager.default.attributesOfItem(atPath: resolved.path)
        return (attrs?[.size] as? NSNumber)?.int64Value ?? 0
    }

    private static func relativePath(from url: URL, baseDirectory: URL) -> String {
        func normalize(_ path: String) -> String {
            if path.hasPrefix("/private/var/") {
                return String(path.dropFirst("/private".count))
            }
            return path
        }
        let filePath = normalize(url.path)
        let basePath = normalize(baseDirectory.path)
        let prefix = basePath.hasSuffix("/") ? basePath : basePath + "/"
        if filePath.hasPrefix(prefix) {
            return String(filePath.dropFirst(prefix.count))
        }
        return url.lastPathComponent
    }

    private static func sha256Hex(ofFileAt url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            let chunk = try handle.read(upToCount: 1024 * 1024) ?? Data()
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}

// MARK: - Internal Concurrency & Delegate Types

private struct ResponseHeaderMetadata: Sendable {
    var commitHash: String?
    var normalizedEtag: String?
    var linkedSize: Int64?

    init() {}

    init(response: URLResponse?) {
        guard let http = response as? HTTPURLResponse else { return }
        self.commitHash = Self.trimmedHeader(http, "X-Repo-Commit")
        let rawEtag = Self.trimmedHeader(http, "X-Linked-Etag") ?? Self.trimmedHeader(http, "ETag")
        self.normalizedEtag = rawEtag.map(Self.normalizeEtag)
        if let rawSize = Self.trimmedHeader(http, "X-Linked-Size") {
            self.linkedSize = Int64(rawSize)
        }
    }

    mutating func merge(from response: HTTPURLResponse) {
        let parsed = ResponseHeaderMetadata(response: response)
        if commitHash == nil, let commit = parsed.commitHash {
            commitHash = commit
        }
        if normalizedEtag == nil, let etag = parsed.normalizedEtag {
            normalizedEtag = etag
        }
        if linkedSize == nil, let size = parsed.linkedSize {
            linkedSize = size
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

private struct DownloadedFileResult: Sendable {
    let stagedURL: URL
    let redirectMetadata: ResponseHeaderMetadata
    let finalMetadata: ResponseHeaderMetadata
}

private final class ResolvedCommitTracker: @unchecked Sendable {
    private let lock = NSLock()
    private var commit: String?

    var latest: String? {
        lock.withLock { commit }
    }

    func record(_ value: String) {
        lock.withLock {
            if commit == nil {
                commit = value
            }
        }
    }
}

private final class AggregateByteTracker: @unchecked Sendable {
    private struct ActiveTask {
        var expectedBytes: Int64
        var writtenBytes: Int64
        var hadKnownSize: Bool
    }

    private let lock = NSLock()
    private var totalBytes: Int64
    private var completedFileBytes: Int64
    private var activeTasks: [Int: ActiveTask] = [:]
    private var lastEmittedPercent: Int = -1
    private let progressHandler: (@Sendable (ByteProgressSnapshotUpdate) -> Void)?

    init(
        initialCompletedBytes: Int64,
        initialTotalBytes: Int64,
        progressHandler: (@Sendable (ByteProgressSnapshotUpdate) -> Void)?
    ) {
        self.completedFileBytes = initialCompletedBytes
        self.totalBytes = initialTotalBytes
        self.progressHandler = progressHandler
    }

    func emitInitial() {
        let update: ByteProgressSnapshotUpdate? = lock.withLock {
            let fraction: Double
            if totalBytes > 0 {
                fraction = min(max(Double(completedFileBytes) / Double(totalBytes), 0.0), 1.0)
            } else {
                fraction = 0.0
            }
            let percent = Int((fraction * 100.0).rounded(.down))
            lastEmittedPercent = percent
            return ByteProgressSnapshotUpdate(
                completedBytes: completedFileBytes,
                totalBytes: totalBytes,
                fractionCompleted: fraction
            )
        }
        if let update {
            progressHandler?(update)
        }
    }

    func registerTask(taskID: Int, knownSize: Int64?) {
        lock.withLock {
            activeTasks[taskID] = ActiveTask(
                expectedBytes: knownSize ?? 0,
                writtenBytes: 0,
                hadKnownSize: knownSize != nil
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
                hadKnownSize: false
            )

            if !task.hadKnownSize,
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
            _ = activeTasks.removeValue(forKey: taskID)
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

    private func makeUpdateIfPercentAdvancedLocked() -> ByteProgressSnapshotUpdate? {
        guard totalBytes > 0 else { return nil }
        let inFlight = activeTasks.values.reduce(Int64(0)) { $0 + $1.writtenBytes }
        let completed = min(completedFileBytes + inFlight, totalBytes)
        let fraction = min(max(Double(completed) / Double(totalBytes), 0.0), 1.0)
        let percent = Int((fraction * 100.0).rounded(.down))
        guard percent > lastEmittedPercent else { return nil }
        lastEmittedPercent = percent
        return ByteProgressSnapshotUpdate(
            completedBytes: completed,
            totalBytes: totalBytes,
            fractionCompleted: fraction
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

private final class SessionDownloadDelegate: NSObject, URLSessionDownloadDelegate, @unchecked Sendable {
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

    init(tracker: AggregateByteTracker) {
        self.tracker = tracker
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

        // Strip Authorization header when redirecting across hosts (e.g. HF Hub -> CDN).
        var redirectRequest = request
        if response.url?.host?.lowercased() != request.url?.host?.lowercased() {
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
            let bodySnippet = (try? Data(contentsOf: location))
                .flatMap { String(data: $0.prefix(512), encoding: .utf8) }
                ?? "HTTP \(http.statusCode)"
            lock.withLock {
                states[downloadTask.taskIdentifier]?.stageError = HTTPClientError.responseError(
                    response: http,
                    detail: bodySnippet
                )
            }
            return
        }

        // Foundation deletes `location` immediately after this delegate callback returns,
        // so synchronously move the downloaded file to a staging path we own.
        let stagingURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("yooz-hf-\(UUID().uuidString).tmp")
        do {
            try FileManager.default.moveItem(at: location, to: stagingURL)
            let attrs = try? FileManager.default.attributesOfItem(atPath: stagingURL.path)
            let fileSize = (attrs?[.size] as? NSNumber)?.int64Value ?? 0
            lock.withLock {
                states[downloadTask.taskIdentifier]?.stagedURL = stagingURL
                states[downloadTask.taskIdentifier]?.stagedSize = fileSize
            }
        } catch {
            lock.withLock {
                states[downloadTask.taskIdentifier]?.stageError = error
            }
        }
    }
}
