// ByteProgressHubDownloaderTests.swift
// EngineCoreTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import HuggingFace
import XCTest

@testable import EngineCore

final class ByteProgressHubDownloaderTests: XCTestCase {

    private var tempCacheDir: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempCacheDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ByteProgressHubDownloaderTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: tempCacheDir,
            withIntermediateDirectories: true
        )
        StubHubURLProtocol.reset()
    }

    override func tearDownWithError() throws {
        StubHubURLProtocol.reset()
        if let tempCacheDir {
            try? FileManager.default.removeItem(at: tempCacheDir)
        }
        try super.tearDownWithError()
    }

    // MARK: - Helpers

    private func makeSessionConfig() -> URLSessionConfiguration {
        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [StubHubURLProtocol.self]
        return config
    }

    private func makeDownloader(
        bearerToken: String? = nil,
        maxConcurrentDownloads: Int = 2,
        onDelegateCreated: (@Sendable (AnyObject) -> Void)? = nil
    ) -> (downloader: ByteProgressHubDownloader, cache: HubCache) {
        let config = makeSessionConfig()
        let cache = HubCache(cacheDirectory: tempCacheDir)
        let hubClient = HubClient(
            session: URLSession(configuration: config),
            host: URL(string: "https://hub.example.test")!,
            bearerToken: bearerToken,
            cache: cache
        )
        let downloader = ByteProgressHubDownloader(
            hubClient: hubClient,
            cache: cache,
            sessionConfiguration: config,
            maxConcurrentDownloads: maxConcurrentDownloads,
            onDelegateCreated: onDelegateCreated
        )
        return (downloader, cache)
    }

    private func assertContinuousOnePercentProgress(
        _ updates: [ByteProgressSnapshotUpdate],
        expectedStartFraction: Double = 0.0,
        minDistinctPercents: Int = 20,
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertGreaterThanOrEqual(
            updates.count,
            minDistinctPercents,
            "Expected continuous byte progress (>=\(minDistinctPercents) steps); got \(updates.count)",
            file: file,
            line: line
        )
        XCTAssertEqual(
            updates.first?.fractionCompleted ?? -1,
            expectedStartFraction,
            accuracy: 0.01,
            file: file,
            line: line
        )
        XCTAssertEqual(
            updates.last?.fractionCompleted ?? -1,
            1.0,
            accuracy: 0.0001,
            file: file,
            line: line
        )

        var previousFraction: Double = -1
        var percents: [Int] = []
        for update in updates {
            XCTAssertGreaterThanOrEqual(update.fractionCompleted, previousFraction, file: file, line: line)
            previousFraction = update.fractionCompleted
            let pct = Int((update.fractionCompleted * 100.0).rounded(.down))
            if let last = percents.last {
                XCTAssertGreaterThan(pct, last, "Duplicate or regressed percent \(pct) after \(last)", file: file, line: line)
            }
            percents.append(pct)
        }

        XCTAssertEqual(percents.last, 100, file: file, line: line)
        // Verify genuine streaming progress across early/mid/late bands (never stuck at 0% or jumping 33->100).
        if expectedStartFraction < 0.15 {
            XCTAssertTrue(percents.contains { (1..<20).contains($0) }, "Missing early (1..19%) progress: \(percents)", file: file, line: line)
            XCTAssertTrue(percents.contains { (40...60).contains($0) }, "Missing mid (40..60%) progress: \(percents)", file: file, line: line)
        }
        XCTAssertTrue(percents.contains { (81...99).contains($0) }, "Missing late (81..99%) progress: \(percents)", file: file, line: line)
    }

    // MARK: - Core Streaming & Multi-File Tests

    /// Single large `.safetensors` blob (mirrors Touch-Up 4B checkpoints) must
    /// emit smooth monotonic 1% updates as bytes stream in — never stuck at 0%
    /// until the whole file finishes.
    func testSingleLargeFileStreamsMonotonicOnePercentIncrements() async throws {
        let commitHash = String(repeating: "a", count: 40)
        let blobSize = 200_000
        let payload = Data((0..<blobSize).map { UInt8($0 % 251) })

        let treeJSON = """
        [
          {"path":"model.safetensors","type":"file","oid":"etag-single-blob","size":\(blobSize)}
        ]
        """

        StubHubURLProtocol.register(
            pathPrefix: "/api/models/YoozLabs/single-blob/tree/main",
            handler: .json(treeJSON)
        )
        StubHubURLProtocol.register(
            pathPrefix: "/YoozLabs/single-blob/resolve/main/model.safetensors",
            handler: .streamedFile(
                data: payload,
                chunkSize: 2_000,
                chunkDelayMs: 1,
                headers: [
                    "X-Repo-Commit": commitHash,
                    "ETag": "\"etag-single-blob\"",
                ]
            )
        )

        let (downloader, cache) = makeDownloader()
        let recorder = UpdateRecorder()

        let snapshotURL = try await downloader.downloadSnapshot(
            of: Repo.ID(namespace: "YoozLabs", name: "single-blob"),
            kind: .model,
            revision: "main",
            matching: ["*.safetensors"],
            localFilesOnly: false,
            progressHandler: { update in
                recorder.append(update)
            }
        )

        assertContinuousOnePercentProgress(recorder.snapshot())

        // Verify HubCache snapshot layout + contents + no leftover staging files.
        let downloadedFile = snapshotURL.appendingPathComponent("model.safetensors")
        XCTAssertEqual(try Data(contentsOf: downloadedFile), payload)
        XCTAssertNotNil(
            cache.cachedFilePath(
                repo: Repo.ID(namespace: "YoozLabs", name: "single-blob"),
                kind: .model,
                revision: "main",
                filename: "model.safetensors"
            )
        )
        let blobsDir = cache.blobsDirectory(
            repo: Repo.ID(namespace: "YoozLabs", name: "single-blob"),
            kind: .model
        )
        let leftoverTemps = (try? FileManager.default.contentsOfDirectory(atPath: blobsDir.path))?
            .filter { $0.hasPrefix(".tmp.") } ?? []
        XCTAssertTrue(leftoverTemps.isEmpty, "Unexpected leftover staging files: \(leftoverTemps)")
    }

    /// Multi-file snapshot with small metadata, nested `.mlmodelc` files,
    /// `.directory` entries (must be skipped), glob exclusions (`README.md`),
    /// and redirects across host, scheme (`https` -> `http`), and port
    /// (`:443` -> `:8443`) stripping `Authorization` while preserving
    /// `X-Repo-Commit` + `X-Linked-Etag`.
    func testMultiFileSnapshotWithRedirectNestedBundleAndDirectoryFiltering() async throws {
        let commitHash = String(repeating: "b", count: 40)
        let configData = Data(#"{"model_type":"parakeet"}"#.utf8)
        let mlmodelWeight = Data(repeating: 0x3C, count: 60_000)
        let safetensorsData = Data(repeating: 0x5A, count: 140_000)

        let treeJSON = """
        [
          {"path":"config.json","type":"file","oid":"etag-config","size":\(configData.count)},
          {"path":"ParakeetEncoder.mlmodelc","type":"directory"},
          {"path":"ParakeetEncoder.mlmodelc/weights","type":"directory"},
          {"path":"ParakeetEncoder.mlmodelc/weights/weight.bin","type":"file","oid":"etag-mlweight","size":\(mlmodelWeight.count)},
          {"path":"model.safetensors","type":"file","oid":"etag-weights","size":\(safetensorsData.count)},
          {"path":"README.md","type":"file","oid":"etag-readme","size":4096}
        ]
        """

        StubHubURLProtocol.register(
            pathPrefix: "/api/models/YoozLabs/parakeet-stub/tree/main",
            handler: .json(treeJSON)
        )
        // Same-host scheme downgrade (https -> http) must strip Authorization.
        StubHubURLProtocol.register(
            pathPrefix: "/YoozLabs/parakeet-stub/resolve/main/config.json",
            handler: .redirect(
                location: "http://hub.example.test/downgraded/config.json",
                headers: [
                    "X-Repo-Commit": commitHash,
                    "ETag": "\"etag-config\"",
                ]
            )
        )
        StubHubURLProtocol.register(
            pathPrefix: "/downgraded/config.json",
            handler: .streamedFile(
                data: configData,
                chunkSize: 1_024,
                chunkDelayMs: 0,
                headers: [:]
            )
        )
        // Same-host port change (:443 -> :8443) must strip Authorization.
        StubHubURLProtocol.register(
            pathPrefix: "/YoozLabs/parakeet-stub/resolve/main/ParakeetEncoder.mlmodelc/weights/weight.bin",
            handler: .redirect(
                location: "https://hub.example.test:8443/altport/weight.bin",
                headers: [
                    "X-Repo-Commit": commitHash,
                    "ETag": "\"etag-mlweight\"",
                ]
            )
        )
        StubHubURLProtocol.register(
            pathPrefix: "/altport/weight.bin",
            handler: .streamedFile(
                data: mlmodelWeight,
                chunkSize: 2_000,
                chunkDelayMs: 1,
                headers: [:]
            )
        )
        // Cross-host 302 redirect for LFS weights (mirrors real Hugging Face CDN flow).
        StubHubURLProtocol.register(
            pathPrefix: "/YoozLabs/parakeet-stub/resolve/main/model.safetensors",
            handler: .redirect(
                location: "https://cdn.example.test/lfs/model.safetensors",
                headers: [
                    "X-Repo-Commit": commitHash,
                    "X-Linked-Etag": "\"sha256-lfs-weights\"",
                ]
            )
        )
        StubHubURLProtocol.register(
            pathPrefix: "/lfs/model.safetensors",
            handler: .streamedFile(
                data: safetensorsData,
                chunkSize: 2_000,
                chunkDelayMs: 1,
                headers: [:] // CDN omits X-Repo-Commit & X-Linked-Etag
            )
        )

        let (downloader, cache) = makeDownloader(
            bearerToken: "test-secret-token",
            maxConcurrentDownloads: 1
        )
        let recorder = UpdateRecorder()
        let repo = Repo.ID(namespace: "YoozLabs", name: "parakeet-stub")
        let globs = ["config.json", "*.safetensors", "ParakeetEncoder.mlmodelc/*.*"]

        let snapshotURL = try await downloader.downloadSnapshot(
            of: repo,
            kind: .model,
            revision: "main",
            matching: globs,
            localFilesOnly: false,
            progressHandler: { recorder.append($0) }
        )

        assertContinuousOnePercentProgress(recorder.snapshot())

        // README.md and directory entries were never requested.
        let requestedPaths = StubHubURLProtocol.recordedPaths()
        XCTAssertFalse(requestedPaths.contains { $0.contains("README.md") })
        XCTAssertFalse(requestedPaths.contains { $0.hasSuffix("/ParakeetEncoder.mlmodelc") })
        XCTAssertFalse(requestedPaths.contains { $0.hasSuffix("/ParakeetEncoder.mlmodelc/weights") })

        // Origin-change redirects (cross-host, scheme downgrade, port change) stripped Authorization,
        // while the original hub requests received the Bearer token.
        XCTAssertEqual(
            StubHubURLProtocol.authorizationHeader(forPathPrefix: "/YoozLabs/parakeet-stub/resolve/main/model.safetensors"),
            "Bearer test-secret-token"
        )
        XCTAssertNil(
            StubHubURLProtocol.authorizationHeader(forPathPrefix: "/lfs/model.safetensors"),
            "Cross-host redirect must strip Authorization"
        )
        XCTAssertNil(
            StubHubURLProtocol.authorizationHeader(forPathPrefix: "/downgraded/config.json"),
            "Scheme-downgrade redirect (https -> http) must strip Authorization"
        )
        XCTAssertNil(
            StubHubURLProtocol.authorizationHeader(forPathPrefix: "/altport/weight.bin"),
            "Port-change redirect (:443 -> :8443) must strip Authorization"
        )

        // All 3 files exist in the returned snapshot and in HubCache under the LFS ETag.
        XCTAssertEqual(
            try Data(contentsOf: snapshotURL.appendingPathComponent("config.json")),
            configData
        )
        XCTAssertEqual(
            try Data(contentsOf: snapshotURL.appendingPathComponent("model.safetensors")),
            safetensorsData
        )
        XCTAssertEqual(
            try Data(contentsOf: snapshotURL.appendingPathComponent("ParakeetEncoder.mlmodelc/weights/weight.bin")),
            mlmodelWeight
        )
        XCTAssertNotNil(cache.cachedBlobPath(repo: repo, kind: .model, etag: "sha256-lfs-weights"))

        // Compatible with ModelStore.collapseSnapshots (does not delete live ref snapshot).
        let store = ModelStore(hubCacheDirectory: tempCacheDir)
        let repoDirName = try XCTUnwrap(ModelCacheDescriptor.hubRepoDirName(forHuggingFaceID: "YoozLabs/parakeet-stub"))
        let reclaimed = try await store.collapseSnapshots(hfRepoDirName: repoDirName)
        XCTAssertEqual(reclaimed, 0)
        XCTAssertTrue(FileManager.default.fileExists(atPath: snapshotURL.appendingPathComponent("model.safetensors").path))
    }

    /// Partially cached snapshots credit cached bytes immediately and skip
    /// network for cached files; fully cached snapshots skip all file downloads;
    /// `localFilesOnly: true` avoids network entirely and throws when uncached.
    func testAlreadyCachedFilesSkipNetworkAndCreditBytesImmediately() async throws {
        let commitHash = String(repeating: "c", count: 40)
        let repo = Repo.ID(namespace: "YoozLabs", name: "cached-repo")
        let cachedData = Data(repeating: 0x11, count: 50_000)
        let uncachedData = Data(repeating: 0x22, count: 50_000)

        let (downloader, cache) = makeDownloader(maxConcurrentDownloads: 1)

        // Pre-seed cached-a.safetensors in HubCache.
        let seedFile = tempCacheDir.appendingPathComponent("seed.bin")
        try cachedData.write(to: seedFile)
        try await cache.storeFile(
            at: seedFile,
            repo: repo,
            kind: .model,
            revision: commitHash,
            filename: "cached-a.safetensors",
            etag: "etag-cached-a",
            ref: "main"
        )

        let treeJSON = """
        [
          {"path":"cached-a.safetensors","type":"file","oid":"etag-cached-a","size":\(cachedData.count)},
          {"path":"uncached-b.safetensors","type":"file","oid":"etag-uncached-b","size":\(uncachedData.count)}
        ]
        """
        StubHubURLProtocol.register(
            pathPrefix: "/api/models/YoozLabs/cached-repo/tree/main",
            handler: .json(treeJSON)
        )
        StubHubURLProtocol.register(
            pathPrefix: "/YoozLabs/cached-repo/resolve/main/uncached-b.safetensors",
            handler: .streamedFile(
                data: uncachedData,
                chunkSize: 1_000,
                chunkDelayMs: 1,
                headers: [
                    "X-Repo-Commit": commitHash,
                    "ETag": "\"etag-uncached-b\"",
                ]
            )
        )

        // Run 1: partial cache (50% cached) -> starts at 0.50 and only fetches uncached-b.
        let partialRecorder = UpdateRecorder()
        let snapshot1 = try await downloader.downloadSnapshot(
            of: repo,
            kind: .model,
            revision: "main",
            matching: ["*.safetensors"],
            localFilesOnly: false,
            progressHandler: { partialRecorder.append($0) }
        )
        assertContinuousOnePercentProgress(
            partialRecorder.snapshot(),
            expectedStartFraction: 0.50,
            minDistinctPercents: 15
        )
        XCTAssertFalse(
            StubHubURLProtocol.recordedPaths().contains { $0.contains("cached-a.safetensors") },
            "Already-cached file must not be fetched over HTTP"
        )
        XCTAssertTrue(
            StubHubURLProtocol.recordedPaths().contains { $0.contains("uncached-b.safetensors") }
        )

        // Run 2: now fully cached -> zero file download GETs, immediate 1.0.
        StubHubURLProtocol.clearRecordedRequests()
        let fullRecorder = UpdateRecorder()
        let snapshot2 = try await downloader.downloadSnapshot(
            of: repo,
            kind: .model,
            revision: "main",
            matching: ["*.safetensors"],
            localFilesOnly: false,
            progressHandler: { fullRecorder.append($0) }
        )
        XCTAssertEqual(snapshot1.standardizedFileURL, snapshot2.standardizedFileURL)
        XCTAssertEqual(fullRecorder.snapshot().last?.fractionCompleted ?? -1, 1.0, accuracy: 0.0001)
        XCTAssertFalse(
            StubHubURLProtocol.recordedPaths().contains { $0.contains("/resolve/") },
            "Fully cached snapshot must skip all file downloads"
        )

        // Run 3: localFilesOnly = true -> zero network requests at all (not even tree listing).
        StubHubURLProtocol.clearRecordedRequests()
        let offlineURL = try await downloader.downloadSnapshot(
            of: repo,
            kind: .model,
            revision: "main",
            matching: ["*.safetensors"],
            localFilesOnly: true
        )
        XCTAssertEqual(offlineURL.standardizedFileURL, snapshot1.standardizedFileURL)
        XCTAssertTrue(
            StubHubURLProtocol.recordedPaths().isEmpty,
            "localFilesOnly must not make any network requests"
        )

        // Run 4: localFilesOnly = true for uncached repo throws cachedPathResolutionFailed.
        do {
            _ = try await downloader.downloadSnapshot(
                of: Repo.ID(namespace: "YoozLabs", name: "never-cached"),
                kind: .model,
                revision: "main",
                matching: ["*.safetensors"],
                localFilesOnly: true
            )
            XCTFail("Expected HubCacheError.cachedPathResolutionFailed")
        } catch let error as HubCacheError {
            guard case .cachedPathResolutionFailed = error else {
                return XCTFail("Unexpected HubCacheError: \(error)")
            }
        }
    }

    /// Cancelling the Swift `Task` mid-download cancels the active
    /// `URLSessionDownloadTask`, throws `CancellationError`, and invalidates
    /// the temporary `URLSession` so its delegate is deallocated without leaks.
    func testCancellationCancelsDownloadTaskAndReleasesSessionDelegate() async throws {
        let commitHash = String(repeating: "d", count: 40)
        let blobSize = 200_000
        let payload = Data(repeating: 0x7F, count: blobSize)

        let treeJSON = """
        [
          {"path":"model.safetensors","type":"file","oid":"etag-cancel","size":\(blobSize)}
        ]
        """

        StubHubURLProtocol.register(
            pathPrefix: "/api/models/YoozLabs/cancel-repo/tree/main",
            handler: .json(treeJSON)
        )
        StubHubURLProtocol.register(
            pathPrefix: "/YoozLabs/cancel-repo/resolve/main/model.safetensors",
            handler: .streamedFile(
                data: payload,
                chunkSize: 2_000,
                chunkDelayMs: 25,
                headers: [
                    "X-Repo-Commit": commitHash,
                    "ETag": "\"etag-cancel\"",
                ]
            )
        )

        let weakDelegateHolder = WeakBox()
        let (downloader, _) = makeDownloader(
            maxConcurrentDownloads: 1,
            onDelegateCreated: { delegate in
                weakDelegateHolder.set(delegate)
            }
        )

        let reachedTenPercent = expectation(description: "Download reached >=10% before cancel")
        let didSignal = OnceFlag()

        let downloadTask = Task {
            try await downloader.downloadSnapshot(
                of: Repo.ID(namespace: "YoozLabs", name: "cancel-repo"),
                kind: .model,
                revision: "main",
                matching: ["*.safetensors"],
                localFilesOnly: false,
                progressHandler: { update in
                    if update.fractionCompleted >= 0.10, didSignal.trySet() {
                        reachedTenPercent.fulfill()
                    }
                }
            )
        }

        await fulfillment(of: [reachedTenPercent], timeout: 5.0)
        downloadTask.cancel()

        do {
            _ = try await downloadTask.value
            XCTFail("Expected CancellationError")
        } catch is CancellationError {
            // Expected.
        } catch {
            XCTFail("Expected CancellationError, got \(error)")
        }

        XCTAssertTrue(
            StubHubURLProtocol.didStopLoading(),
            "Active URLSessionDownloadTask should have been cancelled"
        )

        for _ in 0..<40 where weakDelegateHolder.value != nil {
            try? await Task.sleep(for: .milliseconds(25))
        }
        XCTAssertNil(
            weakDelegateHolder.value,
            "Temporary URLSession must invalidate and release its delegate on cancellation"
        )
    }

    // MARK: - Edge-Case & Negative Tests

    /// Non-2xx HTTP responses (404 / 500) must propagate `HTTPClientError.responseError`,
    /// clean up any temporary staging files, and release the `URLSession` delegate.
    func testHTTPErrorThrowsResponseErrorCleansTempFilesAndReleasesDelegate() async throws {
        for statusCode in [404, 500] {
            StubHubURLProtocol.reset()
            let repoName = "error-repo-\(statusCode)"
            let treeJSON = """
            [
              {"path":"model.safetensors","type":"file","oid":"etag-err","size":4096}
            ]
            """
            StubHubURLProtocol.register(
                pathPrefix: "/api/models/YoozLabs/\(repoName)/tree/main",
                handler: .json(treeJSON)
            )
            StubHubURLProtocol.register(
                pathPrefix: "/YoozLabs/\(repoName)/resolve/main/model.safetensors",
                handler: .httpError(statusCode: statusCode, body: "upstream error \(statusCode)")
            )

            let weakDelegateHolder = WeakBox()
            let (downloader, cache) = makeDownloader(
                maxConcurrentDownloads: 1,
                onDelegateCreated: { weakDelegateHolder.set($0) }
            )

            do {
                _ = try await downloader.downloadSnapshot(
                    of: Repo.ID(namespace: "YoozLabs", name: repoName),
                    kind: .model,
                    revision: "main",
                    matching: ["*.safetensors"],
                    localFilesOnly: false
                )
                XCTFail("Expected HTTPClientError.responseError for HTTP \(statusCode)")
            } catch let error as HTTPClientError {
                guard case let .responseError(response, detail) = error else {
                    return XCTFail("Unexpected HTTPClientError: \(error)")
                }
                XCTAssertEqual(response.statusCode, statusCode)
                XCTAssertTrue(detail.contains("upstream error \(statusCode)"))
            }

            let blobsDir = cache.blobsDirectory(
                repo: Repo.ID(namespace: "YoozLabs", name: repoName),
                kind: .model
            )
            let leftoverTemps = (try? FileManager.default.contentsOfDirectory(atPath: blobsDir.path))?
                .filter { $0.hasPrefix(".tmp.") } ?? []
            XCTAssertTrue(leftoverTemps.isEmpty)

            for _ in 0..<40 where weakDelegateHolder.value != nil {
                try? await Task.sleep(for: .milliseconds(25))
            }
            XCTAssertNil(weakDelegateHolder.value, "Delegate must be released after HTTP \(statusCode)")
        }
    }

    /// Entries with `entry.size == nil` (both with and without HTTP `Content-Length`)
    /// must NEVER freeze prematurely at `1.0` (`100%`) before all files complete.
    func testUnknownEntrySizeAndMissingContentLengthNeverFreezeAt100Prematurely() async throws {
        let commitHash = String(repeating: "f", count: 40)
        let firstData = Data(repeating: 0x01, count: 40_000)
        let secondData = Data(repeating: 0x02, count: 60_000)

        // First file has known size; second file omits `size` in tree JSON AND omits Content-Length!
        let treeJSON = """
        [
          {"path":"part1.safetensors","type":"file","oid":"etag-p1","size":\(firstData.count)},
          {"path":"part2.safetensors","type":"file","oid":"etag-p2"}
        ]
        """

        StubHubURLProtocol.register(
            pathPrefix: "/api/models/YoozLabs/unknown-size/tree/main",
            handler: .json(treeJSON)
        )
        StubHubURLProtocol.register(
            pathPrefix: "/YoozLabs/unknown-size/resolve/main/part1.safetensors",
            handler: .streamedFile(
                data: firstData,
                chunkSize: 4_000,
                chunkDelayMs: 1,
                headers: ["X-Repo-Commit": commitHash, "ETag": "\"etag-p1\""]
            )
        )
        StubHubURLProtocol.register(
            pathPrefix: "/YoozLabs/unknown-size/resolve/main/part2.safetensors",
            handler: .streamedFile(
                data: secondData,
                chunkSize: 4_000,
                chunkDelayMs: 1,
                headers: ["X-Repo-Commit": commitHash, "ETag": "\"etag-p2\""],
                omitContentLength: true
            )
        )

        let (downloader, _) = makeDownloader(maxConcurrentDownloads: 1)
        let recorder = UpdateRecorder()

        let snapshotURL = try await downloader.downloadSnapshot(
            of: Repo.ID(namespace: "YoozLabs", name: "unknown-size"),
            kind: .model,
            revision: "main",
            matching: ["*.safetensors"],
            localFilesOnly: false,
            progressHandler: { recorder.append($0) }
        )

        let updates = recorder.snapshot()
        XCTAssertGreaterThanOrEqual(updates.count, 5)
        // Every intermediate update before the final one must stay strictly < 1.0.
        for intermediate in updates.dropLast() {
            XCTAssertLessThan(
                intermediate.fractionCompleted,
                1.0,
                "Premature 100% emitted before all unknown-size files completed"
            )
        }
        XCTAssertEqual(updates.last?.fractionCompleted ?? -1, 1.0, accuracy: 0.0001)
        XCTAssertEqual(try Data(contentsOf: snapshotURL.appendingPathComponent("part2.safetensors")), secondData)
    }

    /// `validateEntryPath` rejects traversal, absolute/trailing slashes, empty segments,
    /// backslashes, NUL bytes, and whitespace-only paths.
    func testValidateEntryPathRejectsUnsafePaths() {
        let invalidPaths = [
            "",
            "   ",
            "\t\n",
            "../secret.json",
            "a/../b",
            "/etc/passwd",
            "models/",
            "a//b.bin",
            "a\\b.bin",
            "model\0.safetensors",
            ".",
            "./config.json",
            " leading-space.json",
            "trailing-space.json ",
        ]
        for path in invalidPaths {
            XCTAssertThrowsError(
                try ByteProgressHubDownloader.validateEntryPath(path),
                "Expected validateEntryPath to reject '\(path)'"
            )
        }

        let validPaths = [
            "config.json",
            "model.safetensors",
            "ParakeetEncoder.mlmodelc/weights/weight.bin",
        ]
        for path in validPaths {
            XCTAssertNoThrow(
                try ByteProgressHubDownloader.validateEntryPath(path),
                "Expected validateEntryPath to allow '\(path)'"
            )
        }
    }

    /// When upstream `main` advances from `C1` to `C2` and some files were already
    /// cached under `C1`, downloading the newly added file under `C2` must materialize
    /// the cached `C1` files into `snapshots/C2/` (sharing blobs) so the returned
    /// snapshot directory is 100% self-contained.
    func testRefAdvanceFromC1ToC2ProducesCompleteSelfContainedSnapshot() async throws {
        let commitC1 = String(repeating: "1", count: 40)
        let commitC2 = String(repeating: "2", count: 40)
        let repo = Repo.ID(namespace: "YoozLabs", name: "ref-advance")
        let configData = Data(#"{"v":1}"#.utf8)
        let newWeightsData = Data(repeating: 0x99, count: 40_000)

        let (downloader, cache) = makeDownloader(maxConcurrentDownloads: 1)

        // Pre-seed config.json under commit C1 with refs/main = C1.
        let seedFile = tempCacheDir.appendingPathComponent("config-c1.json")
        try configData.write(to: seedFile)
        try await cache.storeFile(
            at: seedFile,
            repo: repo,
            kind: .model,
            revision: commitC1,
            filename: "config.json",
            etag: "etag-config-c1",
            ref: "main"
        )

        let treeJSON = """
        [
          {"path":"config.json","type":"file","oid":"etag-config-c1","size":\(configData.count)},
          {"path":"model.safetensors","type":"file","oid":"etag-weights-c2","size":\(newWeightsData.count)}
        ]
        """
        StubHubURLProtocol.register(
            pathPrefix: "/api/models/YoozLabs/ref-advance/tree/main",
            handler: .json(treeJSON)
        )
        StubHubURLProtocol.register(
            pathPrefix: "/YoozLabs/ref-advance/resolve/main/model.safetensors",
            handler: .streamedFile(
                data: newWeightsData,
                chunkSize: 4_000,
                chunkDelayMs: 0,
                headers: [
                    "X-Repo-Commit": commitC2,
                    "ETag": "\"etag-weights-c2\"",
                ]
            )
        )

        let snapshotC2 = try await downloader.downloadSnapshot(
            of: repo,
            kind: .model,
            revision: "main",
            matching: ["config.json", "*.safetensors"],
            localFilesOnly: false
        )

        XCTAssertEqual(snapshotC2.lastPathComponent, commitC2)
        // Both the newly downloaded weights AND the previously-cached config.json must exist in C2!
        XCTAssertEqual(try Data(contentsOf: snapshotC2.appendingPathComponent("config.json")), configData)
        XCTAssertEqual(try Data(contentsOf: snapshotC2.appendingPathComponent("model.safetensors")), newWeightsData)
        XCTAssertEqual(cache.resolveRevision(repo: repo, kind: .model, ref: "main"), commitC2)
    }

    /// A partial interrupted snapshot containing only `config.json` (no weights, no metadata)
    /// must be rejected by `localFilesOnly: true` when weight globs are requested.
    func testLocalFilesOnlyRejectsPartialInterruptedSnapshot() async throws {
        let commitHash = String(repeating: "3", count: 40)
        let repo = Repo.ID(namespace: "YoozLabs", name: "partial-interrupted")
        let (downloader, cache) = makeDownloader()

        let seedConfig = tempCacheDir.appendingPathComponent("partial-config.json")
        try Data(#"{"model_type":"parakeet"}"#.utf8).write(to: seedConfig)
        try await cache.storeFile(
            at: seedConfig,
            repo: repo,
            kind: .model,
            revision: commitHash,
            filename: "config.json",
            etag: "etag-partial-config",
            ref: "main"
        )

        do {
            _ = try await downloader.downloadSnapshot(
                of: repo,
                kind: .model,
                revision: "main",
                matching: ["config.json", "*.safetensors"],
                localFilesOnly: true
            )
            XCTFail("Partial snapshot without weights must be rejected in localFilesOnly mode")
        } catch let error as HubCacheError {
            guard case .cachedPathResolutionFailed = error else {
                return XCTFail("Unexpected HubCacheError: \(error)")
            }
        }
    }
}

// MARK: - Test Support

private final class UpdateRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var updates: [ByteProgressSnapshotUpdate] = []

    func append(_ update: ByteProgressSnapshotUpdate) {
        lock.withLock { updates.append(update) }
    }

    func snapshot() -> [ByteProgressSnapshotUpdate] {
        lock.withLock { updates }
    }
}

private final class WeakBox: @unchecked Sendable {
    private let lock = NSLock()
    private weak var object: AnyObject?

    func set(_ value: AnyObject) {
        lock.withLock { object = value }
    }

    var value: AnyObject? {
        lock.withLock { object }
    }
}

private final class OnceFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var flag = false

    func trySet() -> Bool {
        lock.withLock {
            guard !flag else { return false }
            flag = true
            return true
        }
    }
}

private final class StubHubURLProtocol: URLProtocol, @unchecked Sendable {
    enum RouteHandler {
        case json(String)
        case httpError(statusCode: Int, body: String)
        case redirect(location: String, headers: [String: String])
        case streamedFile(
            data: Data,
            chunkSize: Int,
            chunkDelayMs: UInt32,
            headers: [String: String],
            omitContentLength: Bool = false
        )
    }

    private static let lock = NSLock()
    private static var routes: [(prefix: String, handler: RouteHandler)] = []
    private static var paths: [String] = []
    private static var authByPath: [(path: String, auth: String?)] = []
    private static var stoppedCount: Int = 0

    private let cancelLock = NSLock()
    private var isStopped = false

    static func reset() {
        lock.withLock {
            routes.removeAll()
            paths.removeAll()
            authByPath.removeAll()
            stoppedCount = 0
        }
    }

    static func clearRecordedRequests() {
        lock.withLock {
            paths.removeAll()
            authByPath.removeAll()
        }
    }

    static func register(pathPrefix: String, handler: RouteHandler) {
        lock.withLock {
            routes.append((pathPrefix, handler))
        }
    }

    static func recordedPaths() -> [String] {
        lock.withLock { paths }
    }

    static func authorizationHeader(forPathPrefix prefix: String) -> String? {
        lock.withLock {
            authByPath.first(where: { $0.path.hasPrefix(prefix) })?.auth
        }
    }

    static func didStopLoading() -> Bool {
        lock.withLock { stoppedCount > 0 }
    }

    override static func canInit(with request: URLRequest) -> Bool {
        true
    }

    override static func canonicalRequest(for request: URLRequest) -> URLRequest {
        request
    }

    override func startLoading() {
        guard let url = request.url else {
            client?.urlProtocol(self, didFailWithError: URLError(.badURL))
            return
        }

        let path = url.path
        let authHeader = request.value(forHTTPHeaderField: "Authorization")

        let matched: RouteHandler? = Self.lock.withLock {
            Self.paths.append(path)
            Self.authByPath.append((path: path, auth: authHeader))
            return Self.routes.first(where: { path.hasPrefix($0.prefix) })?.handler
        }

        guard let matched else {
            let response = HTTPURLResponse(
                url: url,
                statusCode: 404,
                httpVersion: "HTTP/1.1",
                headerFields: nil
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)
            return
        }

        switch matched {
        case .json(let body):
            let data = Data(body.utf8)
            let response = HTTPURLResponse(
                url: url,
                statusCode: 200,
                httpVersion: "HTTP/1.1",
                headerFields: [
                    "Content-Type": "application/json",
                    "Content-Length": "\(data.count)",
                ]
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)

        case let .httpError(statusCode, body):
            let data = Data(body.utf8)
            let response = HTTPURLResponse(
                url: url,
                statusCode: statusCode,
                httpVersion: "HTTP/1.1",
                headerFields: [
                    "Content-Type": "text/plain",
                    "Content-Length": "\(data.count)",
                ]
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: data)
            client?.urlProtocolDidFinishLoading(self)

        case let .redirect(location, headers):
            var allHeaders = headers
            allHeaders["Location"] = location
            let response = HTTPURLResponse(
                url: url,
                statusCode: 302,
                httpVersion: "HTTP/1.1",
                headerFields: allHeaders
            )!
            // Preserve incoming headers (including Authorization) on the proposed redirect request
            // so `willPerformHTTPRedirection` genuinely has to strip Authorization on origin change.
            var newRequest = URLRequest(url: URL(string: location)!)
            newRequest.allHTTPHeaderFields = request.allHTTPHeaderFields
            client?.urlProtocol(self, wasRedirectedTo: newRequest, redirectResponse: response)

        case let .streamedFile(data, chunkSize, chunkDelayMs, headers, omitContentLength):
            var allHeaders = headers
            if !omitContentLength {
                allHeaders["Content-Length"] = "\(data.count)"
            }
            let response = HTTPURLResponse(
                url: url,
                statusCode: 200,
                httpVersion: "HTTP/1.1",
                headerFields: allHeaders
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)

            DispatchQueue.global(qos: .userInitiated).async { [weak self] in
                guard let self else { return }
                var offset = 0
                while offset < data.count {
                    if self.checkStopped() { return }
                    let end = min(offset + chunkSize, data.count)
                    let chunk = data.subdata(in: offset..<end)
                    self.client?.urlProtocol(self, didLoad: chunk)
                    offset = end
                    if chunkDelayMs > 0 {
                        usleep(chunkDelayMs * 1_000)
                    }
                }
                if !self.checkStopped() {
                    self.client?.urlProtocolDidFinishLoading(self)
                }
            }
        }
    }

    override func stopLoading() {
        cancelLock.withLock { isStopped = true }
        Self.lock.withLock { Self.stoppedCount += 1 }
    }

    private func checkStopped() -> Bool {
        cancelLock.withLock { isStopped }
    }
}
