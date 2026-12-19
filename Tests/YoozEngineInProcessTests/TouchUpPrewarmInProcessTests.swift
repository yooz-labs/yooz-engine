// TouchUpPrewarmInProcessTests.swift
// YoozEngineInProcessTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import XCTest
import YoozEngineClient
@testable import LLMModule
@testable import YoozEngineInProcess

final class TouchUpPrewarmInProcessTests: XCTestCase {
    private func makeClient() async throws -> YoozEngineClient {
        let transport = InProcessTransport()
        try await transport.connect()
        return YoozEngineClient(transport: transport)
    }

    func testPrewarmRejectsInvalidJSONBody() async throws {
        let transport = InProcessTransport()
        try await transport.connect()
        do {
            _ = try await transport.post("/v1/touchup/prewarm", body: Data("{}".utf8))
            XCTFail("Expected invalid_request 400")
        } catch let error as YoozEngineError {
            guard case .serverError(let status, let code, _) = error else {
                XCTFail("Expected serverError, got \(error)")
                return
            }
            XCTAssertEqual(status, 400)
            XCTAssertEqual(code, "invalid_request")
        }
    }

    func testPrewarmModeOffReturnsSkipped() async throws {
        let client = try await makeClient()
        let response = try await client.touchUp.prewarm(
            TouchUpPrewarmRequest(
                mode: .off,
                contextVocabulary: ["Kubernetes"],
                contextAppName: "Terminal"
            )
        )
        XCTAssertEqual(response.status, .skipped)
        XCTAssertEqual(response.tokenCount, 0)
        XCTAssertEqual(response.promptSHA256, "")
    }

    func testPrewarmUncachedReturnsNotLoadedWithExactPromptHash() async throws {
        let client = try await makeClient()
        let fm = FileManager.default
        let emptyHub = fm.temporaryDirectory.appendingPathComponent("prewarm-empty-hub-\(UUID().uuidString)")
        try fm.createDirectory(at: emptyHub, withIntermediateDirectories: true)
        let savedHome = ProcessInfo.processInfo.environment["HF_HOME"]
        let savedHubCache = ProcessInfo.processInfo.environment["HF_HUB_CACHE"]
        setenv("HF_HOME", emptyHub.path, 1)
        unsetenv("HF_HUB_CACHE")
        defer {
            if let savedHome { setenv("HF_HOME", savedHome, 1) } else { unsetenv("HF_HOME") }
            if let savedHubCache { setenv("HF_HUB_CACHE", savedHubCache, 1) } else { unsetenv("HF_HUB_CACHE") }
            try? fm.removeItem(at: emptyHub)
        }

        let vocab = ["Robinhood", "Cloudflare"]
        let appName = "Slack"
        let response = try await client.touchUp.prewarm(
            TouchUpPrewarmRequest(
                mode: .standard,
                contextVocabulary: vocab,
                contextAppName: appName,
                contextScenario: "chat"
            )
        )

        let expectedPrompt = await TouchUpEngine.shared.composeProofreadSystemPrompt(
            mode: .standard,
            contextVocabulary: vocab,
            contextAppName: appName,
            contextScenario: "chat"
        )
        XCTAssertNotNil(expectedPrompt)
        XCTAssertEqual(response.promptSHA256, EngineConfig.sha256Hex(expectedPrompt!))
        XCTAssertEqual(response.status, .notLoaded)
        XCTAssertEqual(response.tokenCount, 0)
    }
}
