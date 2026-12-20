// ByteProgressMLXDownloaderTests.swift
// LLMModuleTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import HuggingFace
import MLXLMCommon
import XCTest

@testable import LLMModule

final class ByteProgressMLXDownloaderTests: XCTestCase {

    private var tempCacheDir: URL!

    override func setUpWithError() throws {
        try super.setUpWithError()
        tempCacheDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ByteProgressMLXDownloaderTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: tempCacheDir,
            withIntermediateDirectories: true
        )
        MLXStubURLProtocol.reset()
    }

    override func tearDownWithError() throws {
        MLXStubURLProtocol.reset()
        if let tempCacheDir {
            try? FileManager.default.removeItem(at: tempCacheDir)
        }
        try super.tearDownWithError()
    }

    func testInvalidRepositoryIDThrows() async {
        let bridge = ByteProgressMLXDownloader()
        do {
            _ = try await bridge.download(
                id: "not-a-valid-repo-id",
                revision: nil,
                matching: ["*.safetensors"],
                useLatest: false,
                progressHandler: { _ in }
            )
            XCTFail("Expected invalidRepositoryID error")
        } catch {
            XCTAssertTrue(
                error.localizedDescription.contains("not-a-valid-repo-id"),
                "Unexpected error: \(error)"
            )
        }
    }

    func testBridgeUpdatesFoundationProgressAtOnePercentByteIntervals() async throws {
        let commitHash = String(repeating: "e", count: 40)
        let blobSize = 100_000
        let payload = Data(repeating: 0x42, count: blobSize)

        let treeJSON = """
        [
          {"path":"model.safetensors","type":"file","oid":"etag-mlx-4b","size":\(blobSize)}
        ]
        """
        MLXStubURLProtocol.register(
            pathPrefix: "/api/models/YoozLabs/Yooz-Quality-Stub/tree/main",
            data: Data(treeJSON.utf8),
            chunkSize: 4096,
            chunkDelayMs: 0,
            headers: ["Content-Type": "application/json"]
        )
        MLXStubURLProtocol.register(
            pathPrefix: "/YoozLabs/Yooz-Quality-Stub/resolve/main/model.safetensors",
            data: payload,
            chunkSize: 1_000,
            chunkDelayMs: 1,
            headers: [
                "X-Repo-Commit": commitHash,
                "ETag": "\"etag-mlx-4b\"",
            ]
        )

        let config = URLSessionConfiguration.ephemeral
        config.protocolClasses = [MLXStubURLProtocol.self]
        let cache = HubCache(cacheDirectory: tempCacheDir)
        let hubClient = HubClient(
            session: URLSession(configuration: config),
            host: URL(string: "https://mlx-hub.example.test")!,
            cache: cache
        )
        let coreDownloader = ByteProgressHubDownloader(
            hubClient: hubClient,
            cache: cache,
            sessionConfiguration: config,
            maxConcurrentDownloads: 1
        )
        let mlxDownloader: any MLXLMCommon.Downloader = ByteProgressMLXDownloader(
            downloader: coreDownloader
        )

        let recorder = FractionRecorder()
        let snapshotDir = try await mlxDownloader.download(
            id: "YoozLabs/Yooz-Quality-Stub",
            revision: nil,
            matching: ["*.safetensors"],
            useLatest: false,
            progressHandler: { progress in
                recorder.record(
                    completed: progress.completedUnitCount,
                    total: progress.totalUnitCount,
                    fraction: progress.fractionCompleted
                )
            }
        )

        let samples = recorder.snapshot()
        XCTAssertGreaterThanOrEqual(
            samples.count,
            20,
            "Expected continuous 1% byte updates on Foundation.Progress; got \(samples.count)"
        )
        XCTAssertEqual(samples.first?.fraction ?? -1, 0.0, accuracy: 0.001)
        XCTAssertEqual(samples.last?.fraction ?? -1, 1.0, accuracy: 0.0001)
        XCTAssertEqual(samples.last?.total, Int64(blobSize))
        XCTAssertEqual(samples.last?.completed, Int64(blobSize))

        let percents = samples.map { Int(($0.fraction * 100.0).rounded(.down)) }
        XCTAssertTrue(percents.contains { (1..<20).contains($0) })
        XCTAssertTrue(percents.contains { (40...60).contains($0) })
        XCTAssertTrue(percents.contains { (81...99).contains($0) })

        var previous = -1.0
        for sample in samples {
            XCTAssertGreaterThanOrEqual(sample.fraction, previous)
            previous = sample.fraction
        }

        XCTAssertEqual(
            try Data(contentsOf: snapshotDir.appendingPathComponent("model.safetensors")),
            payload
        )
    }
}

private final class FractionRecorder: @unchecked Sendable {
    struct Sample {
        let completed: Int64
        let total: Int64
        let fraction: Double
    }

    private let lock = NSLock()
    private var samples: [Sample] = []

    func record(completed: Int64, total: Int64, fraction: Double) {
        lock.withLock {
            samples.append(Sample(completed: completed, total: total, fraction: fraction))
        }
    }

    func snapshot() -> [Sample] {
        lock.withLock { samples }
    }
}

private final class MLXStubURLProtocol: URLProtocol, @unchecked Sendable {
    private struct Route {
        let prefix: String
        let data: Data
        let chunkSize: Int
        let chunkDelayMs: UInt32
        let headers: [String: String]
    }

    private static let lock = NSLock()
    private static var routes: [Route] = []

    private let cancelLock = NSLock()
    private var isStopped = false

    static func reset() {
        lock.withLock { routes.removeAll() }
    }

    static func register(
        pathPrefix: String,
        data: Data,
        chunkSize: Int,
        chunkDelayMs: UInt32,
        headers: [String: String]
    ) {
        lock.withLock {
            routes.append(
                Route(
                    prefix: pathPrefix,
                    data: data,
                    chunkSize: chunkSize,
                    chunkDelayMs: chunkDelayMs,
                    headers: headers
                )
            )
        }
    }

    override static func canInit(with request: URLRequest) -> Bool { true }
    override static func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        guard let url = request.url else {
            client?.urlProtocol(self, didFailWithError: URLError(.badURL))
            return
        }
        let route = Self.lock.withLock {
            Self.routes.first { url.path.hasPrefix($0.prefix) }
        }
        guard let route else {
            let response = HTTPURLResponse(
                url: url, statusCode: 404, httpVersion: "HTTP/1.1", headerFields: nil
            )!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)
            return
        }
        var headers = route.headers
        headers["Content-Length"] = "\(route.data.count)"
        let response = HTTPURLResponse(
            url: url, statusCode: 200, httpVersion: "HTTP/1.1", headerFields: headers
        )!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)

        if route.chunkDelayMs == 0 {
            client?.urlProtocol(self, didLoad: route.data)
            client?.urlProtocolDidFinishLoading(self)
            return
        }

        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            guard let self else { return }
            var offset = 0
            while offset < route.data.count {
                if self.checkStopped() { return }
                let end = min(offset + route.chunkSize, route.data.count)
                self.client?.urlProtocol(self, didLoad: route.data.subdata(in: offset..<end))
                offset = end
                usleep(route.chunkDelayMs * 1_000)
            }
            if !self.checkStopped() {
                self.client?.urlProtocolDidFinishLoading(self)
            }
        }
    }

    override func stopLoading() {
        cancelLock.withLock { isStopped = true }
    }

    private func checkStopped() -> Bool {
        cancelLock.withLock { isStopped }
    }
}
