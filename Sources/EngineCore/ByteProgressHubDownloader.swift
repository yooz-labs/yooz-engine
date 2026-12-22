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

        let previousCachedCommit: String? = Self.isCommitHash(revision)
            ? revision
            : cache.resolveRevision(repo: repo, kind: kind, ref: revision)

        // Account for already-cached files and compute aggregate byte total.
        var totalBytes: Int64 = 0
        var cachedBytes: Int64 = 0
        var unknownSizeCount = 0
        var cachedEntries: [(entry: Git.TreeEntry, cachedPath: URL)] = []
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
                cachedEntries.append((entry: entry, cachedPath: cachedFile))
            } else {
                uncachedEntries.append(entry)
                if let size = entrySize {
                    totalBytes += size
                } else {
                    unknownSizeCount += 1
                }
            }
        }

        // Everything matching the globs is already cached locally.
        if uncachedEntries.isEmpty {
            let resolvedCommit = previousCachedCommit ?? revision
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
        // Stage temporary files inside the repo's blobs directory so `HubCache.storeFile`
        // moves/links on the same volume (avoiding 2x copy overhead when HF_HUB_CACHE
        // lives on an external SSD such as /Volumes/S1).
        let stagingDirectory = cache.blobsDirectory(repo: repo, kind: kind)
        let tracker = AggregateByteTracker(
            initialCompletedBytes: cachedBytes,
            initialTotalBytes: totalBytes,
            remainingFileCount: uncachedEntries.count,
            pendingUnknownSizeCount: unknownSizeCount,
            progressHandler: progressHandler
        )
        tracker.emitInitial()

        let delegate = SessionDownloadDelegate(
            tracker: tracker,
            stagingDirectory: stagingDirectory
        )
        onDelegateCreated?(delegate)

        let session = URLSession(
            configuration: sessionConfiguration,
            delegate: delegate,
            delegateQueue: nil
        )

        let bearerToken = await hubClient.bearerToken
        let userAgent = hubClient.userAgent
        let commitTracker = ResolvedCommitTracker()
        let storedTracker = StoredEntryTracker()
        let context = EntryDownloadContext(
            repo: repo,
            kind: kind,
            revision: revision,
            bearerToken: bearerToken,
            userAgent: userAgent,
            session: session,
            delegate: delegate,
            commitTracker: commitTracker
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
                        if let stored = try await self.downloadAndStoreEntry(entry, context: context) {
                            commitTracker.record(
                                stored.commitHash,
                                isCommitHash: stored.isAuthoritativeCommit
                            )
                            storedTracker.record(stored)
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
            ?? previousCachedCommit
            ?? (Self.isCommitHash(revision)
                ? revision
                : cache.resolveRevision(repo: repo, kind: kind, ref: revision))
            ?? revision

        // Ensure the returned snapshot directory is 100% self-contained even if `main`
        // advanced (C1 -> C2) while some files were already cached under C1, or if an
        // earlier file lacked `X-Repo-Commit` and stored under a fallback commit.
        try await materializeMissingSnapshotEntries(
            resolvedCommit: resolvedCommit,
            context: context,
            cachedEntries: cachedEntries,
            storedEntries: storedTracker.snapshot()
        )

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
        let commitTracker: ResolvedCommitTracker
    }

    struct StoredEntryRecord: Sendable {
        let filename: String
        let commitHash: String
        let etag: String
        let isAuthoritativeCommit: Bool
    }

    private func downloadAndStoreEntry(
        _ entry: Git.TreeEntry,
        context: EntryDownloadContext
    ) async throws -> StoredEntryRecord? {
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

        // Never use per-file `entry.lastCommit?.id` as snapshot commit (different files
        // have different last-modified commits). Prefer authoritative `X-Repo-Commit`
        // from redirect/final headers or a pinned 40-hex revision; only those may lock
        // `ResolvedCommitTracker` or update `refs/<branch>`.
        let authoritativeCommit =
            result.redirectMetadata.commitHash
            ?? result.finalMetadata.commitHash
            ?? (Self.isCommitHash(context.revision) ? context.revision : nil)
        let isAuthoritativeCommit = authoritativeCommit != nil
        if let authoritativeCommit {
            context.commitTracker.record(authoritativeCommit, isCommitHash: true)
        }
        let commitHash =
            authoritativeCommit
            ?? context.commitTracker.latest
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
            ref: (isAuthoritativeCommit && context.revision != commitHash) ? context.revision : nil
        )

        return StoredEntryRecord(
            filename: entry.path,
            commitHash: commitHash,
            etag: etag,
            isAuthoritativeCommit: isAuthoritativeCommit
        )
    }

    /// Link any already-cached entries (e.g. from an earlier commit `C1` when `main`
    /// advanced to `C2`) and any entries stored under a fallback commit into
    /// `snapshots/<resolvedCommit>/` (sharing blobs with zero data duplication).
    private func materializeMissingSnapshotEntries(
        resolvedCommit: String,
        context: EntryDownloadContext,
        cachedEntries: [(entry: Git.TreeEntry, cachedPath: URL)],
        storedEntries: [StoredEntryRecord]
    ) async throws {
        let snapshotDir = try cache.snapshotPath(
            repo: context.repo,
            kind: context.kind,
            commitHash: resolvedCommit
        )
        let refToUpdate = context.revision != resolvedCommit ? context.revision : nil

        for (entry, oldCachedPath) in cachedEntries {
            let targetFile = snapshotDir.appendingPathComponent(entry.path)
            if FileManager.default.fileExists(atPath: targetFile.path) {
                continue
            }
            let blobSource = oldCachedPath.resolvingSymlinksInPath()
            let etag = try resolveEtagForCachedFile(oldCachedPath, entry: entry)
            try await cache.storeFile(
                at: blobSource,
                repo: context.repo,
                kind: context.kind,
                revision: resolvedCommit,
                filename: entry.path,
                etag: etag,
                ref: refToUpdate
            )
        }

        for record in storedEntries where record.commitHash != resolvedCommit {
            let targetFile = snapshotDir.appendingPathComponent(record.filename)
            if FileManager.default.fileExists(atPath: targetFile.path) {
                continue
            }
            guard let blobURL = cache.cachedBlobPath(
                repo: context.repo,
                kind: context.kind,
                etag: record.etag
            ) else {
                continue
            }
            try await cache.storeFile(
                at: blobURL,
                repo: context.repo,
                kind: context.kind,
                revision: resolvedCommit,
                filename: record.filename,
                etag: record.etag,
                ref: refToUpdate
            )
        }
    }

    private func resolveEtagForCachedFile(
        _ cachedPath: URL,
        entry: Git.TreeEntry
    ) throws -> String {
        if let linkTarget = try? FileManager.default.destinationOfSymbolicLink(atPath: cachedPath.path) {
            let blobName = (linkTarget as NSString).lastPathComponent
            if !blobName.isEmpty {
                return blobName
            }
        }
        if let oid = entry.oid, !oid.isEmpty {
            return oid
        }
        return try Self.sha256Hex(ofFileAt: cachedPath.resolvingSymlinksInPath())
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
        guard let enumerator = FileManager.default.enumerator(
            at: snapshotPath,
            includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey],
            options: [.skipsHiddenFiles]
        ) else {
            return nil
        }

        var relativeFiles: [String] = []
        while let fileURL = enumerator.nextObject() as? URL {
            let values = try? fileURL.resourceValues(
                forKeys: [.isRegularFileKey, .isSymbolicLinkKey]
            )
            guard values?.isRegularFile == true || values?.isSymbolicLink == true else {
                continue
            }
            relativeFiles.append(Self.relativePath(from: fileURL, baseDirectory: snapshotPath))
        }
        guard !relativeFiles.isEmpty else {
            return nil
        }
        guard !globs.isEmpty else {
            return snapshotPath
        }

        let matchedFiles = relativeFiles.filter { relative in
            globs.contains { fnmatch($0, relative, 0) == 0 }
        }
        guard !matchedFiles.isEmpty else {
            return nil
        }

        // Without saved snapshot metadata (e.g. a pre-existing HF cache or an
        // interrupted download that only landed config.json), verify essential
        // snapshot completeness rather than accepting any single matched file.
        let asksForConfig = globs.contains { fnmatch($0, "config.json", 0) == 0 }
        if asksForConfig && !relativeFiles.contains("config.json") {
            return nil
        }

        let asksForWeights = globs.contains { glob in
            let lower = glob.lowercased()
            return lower.contains("safetensors")
                || lower.contains("mlmodelc")
                || lower.contains(".bin")
        }
        if asksForWeights {
            let hasWeights = relativeFiles.contains { path in
                let lower = path.lowercased()
                return lower.hasSuffix(".safetensors")
                    || lower.hasSuffix(".bin")
                    || lower.contains(".mlmodelc/")
            }
            if !hasWeights {
                return nil
            }
        }

        return snapshotPath
    }

    // MARK: - Path & Hash Utilities

    private static func isCommitHash(_ revision: String) -> Bool {
        revision.count == 40 && revision.allSatisfy(\.isHexDigit)
    }

    static func validateEntryPath(_ path: String) throws {
        let trimmed = path.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty,
              trimmed == path,
              !path.hasPrefix("/"),
              !path.hasSuffix("/"),
              !path.contains("\0"),
              !path.contains("\\"),
              !path.contains("//")
        else {
            throw HubCacheError.invalidPathComponent(path)
        }
        let segments = path.split(separator: "/", omittingEmptySubsequences: false)
        guard !segments.contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }) else {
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
