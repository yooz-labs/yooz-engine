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

    // MARK: - Tests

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

        let updates = recorder.snapshot()
        XCTAssertGreaterThanOrEqual(
            updates.count,
            95,
            "Expected ~100 1% byte progress steps; got only \(updates.count)"
        )
        XCTAssertEqual(updates.first?.fractionCompleted ?? -1, 0.0, accuracy: 0.001)
        XCTAssertEqual(updates.last?.fractionCompleted ?? -1, 1.0, accuracy: 0.0001)

        // Strictly monotonic non-decreasing fractions and distinct integer percentages.
        var previousFraction: Double = -1
        var seenPercents: [Int] = []
        for update in updates {
            XCTAssertGreaterThanOrEqual(update.fractionCompleted, previousFraction)
            previousFraction = update.fractionCompleted
            let pct = Int((update.fractionCompleted * 100.0).rounded(.down))
            if let last = seenPercents.last {
                XCTAssertGreaterThan(pct, last, "Duplicate or regressed percentage: \(pct) after \(last)")
            }
            seenPercents.append(pct)
        }
        XCTAssertEqual(seenPercents.first, 0)
        XCTAssertEqual(seenPercents.last, 100)

        // Verify HubCache snapshot layout + contents.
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
    }

    /// Multi-file snapshot with small metadata, nested `.mlmodelc` files,
    /// `.directory` entries (must be skipped), glob exclusions (`README.md`),
    /// and a cross-host 302 CDN redirect preserving `X-Repo-Commit` +
    /// `X-Linked-Etag` while stripping `Authorization`.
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
        StubHubURLProtocol.register(
            pathPrefix: "/YoozLabs/parakeet-stub/resolve/main/config.json",
            handler: .streamedFile(
                data: configData,
                chunkSize: 1_024,
                chunkDelayMs: 0,
                headers: [
                    "X-Repo-Commit": commitHash,
                    "ETag": "\"etag-config\"",
                ]
            )
        )
        StubHubURLProtocol.register(
            pathPrefix: "/YoozLabs/parakeet-stub/resolve/main/ParakeetEncoder.mlmodelc/weights/weight.bin",
            handler: .streamedFile(
                data: mlmodelWeight,
                chunkSize: 2_000,
                chunkDelayMs: 1,
                headers: [
                    "X-Repo-Commit": commitHash,
                    "ETag": "\"etag-mlweight\"",
                ]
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
                    "X-Linked-Size": "\(safetensorsData.count)",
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

        // Progress moved smoothly across aggregate bytes (not 0->33->100).
        let updates = recorder.snapshot()
        XCTAssertGreaterThanOrEqual(updates.count, 90)
        XCTAssertEqual(updates.first?.fractionCompleted ?? -1, 0.0, accuracy: 0.001)
        XCTAssertEqual(updates.last?.fractionCompleted ?? -1, 1.0, accuracy: 0.0001)

        // README.md and directory entries were never requested.
        let requestedPaths = StubHubURLProtocol.recordedPaths()
        XCTAssertFalse(requestedPaths.contains { $0.contains("README.md") })
        XCTAssertFalse(requestedPaths.contains { $0.hasSuffix("/ParakeetEncoder.mlmodelc") })
        XCTAssertFalse(requestedPaths.contains { $0.hasSuffix("/ParakeetEncoder.mlmodelc/weights") })

        // Cross-host CDN redirect stripped Authorization while Hub received it.
        let hubAuth = StubHubURLProtocol.authorizationHeader(forHost: "hub.example.test")
        XCTAssertEqual(hubAuth, "Bearer test-secret-token")
        let cdnAuth = StubHubURLProtocol.authorizationHeader(forHost: "cdn.example.test")
        XCTAssertNil(cdnAuth, "Cross-host redirect must strip Authorization header")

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
        let partialUpdates = partialRecorder.snapshot()
        XCTAssertEqual(partialUpdates.first?.fractionCompleted ?? -1, 0.50, accuracy: 0.01)
        XCTAssertEqual(partialUpdates.last?.fractionCompleted ?? -1, 1.0, accuracy: 0.001)
        XCTAssertGreaterThanOrEqual(partialUpdates.count, 48)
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

        // Allow URLSession invalidation callbacks to release the delegate.
        for _ in 0..<40 where weakDelegateHolder.value != nil {
            try? await Task.sleep(for: .milliseconds(25))
        }
        XCTAssertNil(
            weakDelegateHolder.value,
            "Temporary URLSession must invalidate and release its delegate on cancellation"
        )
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
        case redirect(location: String, headers: [String: String])
        case streamedFile(data: Data, chunkSize: Int, chunkDelayMs: UInt32, headers: [String: String])
    }

    private static let lock = NSLock()
    private static var routes: [(prefix: String, handler: RouteHandler)] = []
    private static var paths: [String] = []
    private static var authByHost: [String: String?] = [:]
    private static var stoppedCount: Int = 0

    private let cancelLock = NSLock()
    private var isStopped = false

    static func reset() {
        lock.withLock {
            routes.removeAll()
            paths.removeAll()
            authByHost.removeAll()
            stoppedCount = 0
        }
    }

    static func clearRecordedRequests() {
        lock.withLock {
            paths.removeAll()
            authByHost.removeAll()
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

    static func authorizationHeader(forHost host: String) -> String? {
        lock.withLock { authByHost[host] ?? nil }
    }

    static func didStopLoading() -> Bool {
        lock.withLock { stoppedCount > 0 }
    }

    override class func canInit(with request: URLRequest) -> Bool {
        true
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest {
        request
    }

    override func startLoading() {
        guard let url = request.url else {
            client?.urlProtocol(self, didFailWithError: URLError(.badURL))
            return
        }

        let path = url.path
        let host = url.host ?? ""
        let authHeader = request.value(forHTTPHeaderField: "Authorization")

        let matched: RouteHandler? = Self.lock.withLock {
            Self.paths.append(path)
            if Self.authByHost[host] == nil {
                Self.authByHost[host] = authHeader
            }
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

        case let .redirect(location, headers):
            var allHeaders = headers
            allHeaders["Location"] = location
            let response = HTTPURLResponse(
                url: url,
                statusCode: 302,
                httpVersion: "HTTP/1.1",
                headerFields: allHeaders
            )!
            let newRequest = URLRequest(url: URL(string: location)!)
            client?.urlProtocol(self, wasRedirectedTo: newRequest, redirectResponse: response)

        case let .streamedFile(data, chunkSize, chunkDelayMs, headers):
            var allHeaders = headers
            allHeaders["Content-Length"] = "\(data.count)"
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
