// YoozGuardTests.swift
// YoozGuardTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
@testable import LLMModule
import XCTest
import YoozEngineClient
import YoozEngineInProcess
import YoozEngineWire
@testable import YoozGuard

/// Capturing local MLX executor (no mocks — real protocol conformance recording
/// the exact sanitized prompt/systemPrompt that reaches local model execution).
private actor RecordingLocalMLXExecutor: LocalMLXExecutor {
    struct Call: Sendable {
        let prompt: String
        let systemPrompt: String
        let model: String
    }

    private(set) var calls: [Call] = []

    func generate(
        prompt: String,
        systemPrompt: String,
        model: String,
        workloadClass: GPUWorkloadClass?
    ) async throws -> String {
        calls.append(Call(prompt: prompt, systemPrompt: systemPrompt, model: model))
        return "local-mlx-ok"
    }

    func reset() {
        calls.removeAll()
    }
}

/// Counting credential provider proving credentials are NEVER looked up for
/// unapproved cloud providers or before scrubbing succeeds.
private actor CountingCredentialProvider: GuardCredentialProvider {
    private(set) var lookupCount = 0
    private let creds: [GuardProviderID: ProviderCredentials]

    init(creds: [GuardProviderID: ProviderCredentials]) {
        self.creds = creds
    }

    func credentials(for provider: GuardProviderID) async -> ProviderCredentials? {
        lookupCount += 1
        return creds[provider]
    }
}

final class YoozGuardTests: XCTestCase {
    private static func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    private static func bridgeScriptURL() -> URL {
        repoRootURL().appendingPathComponent("YoozEngine/Guard/bridge/guard_bridge.py")
    }

    private static func pythonExecutableURL() -> URL {
        for candidate in ["/opt/homebrew/bin/python3", "/usr/bin/python3"]
        where FileManager.default.isExecutableFile(atPath: candidate) {
            return URL(fileURLWithPath: candidate)
        }
        return URL(fileURLWithPath: "/usr/bin/python3")
    }

    // MARK: - 1. 100+ Hostile Secret Corpus Across ALL 6 Provider Profiles (0 Leaks)

    func testHostileCorpusZeroLeaksAcrossAllSixProviderProfiles() async throws {
        let corpus = SecretCorpus.allCases()
        XCTAssertGreaterThanOrEqual(
            corpus.count,
            100,
            "Acceptance requires at least 100 hostile/planted secret payloads"
        )

        let server = LoopbackCaptureServer()
        try server.start()
        defer { server.stop() }
        server.setMode(.providerAutoJSON)

        let localExecutor = RecordingLocalMLXExecutor()
        let credProvider = CountingCredentialProvider(creds: [
            .anthropic: ProviderCredentials(apiKey: "test-anthropic-profile-token"),
            .openai: ProviderCredentials(apiKey: "test-openai-profile-token"),
            .awsBedrock: ProviderCredentials(
                awsAccessKeyId: "TESTBEDROCKKEY000001",
                awsSecretAccessKey: "test-bedrock-secret-key",
                awsRegion: "us-east-1"
            ),
            .cerebras: ProviderCredentials(apiKey: "test-cerebras-profile-token"),
            .openrouter: ProviderCredentials(apiKey: "test-openrouter-profile-token"),
        ])

        let allCloudPolicy = GuardPolicy(
            approvedCloudProviders: Set(GuardProviderID.cloudProviders),
            allowLoopbackEndpoints: true
        )

        // Cloud profiles route to the real loopback capture server; localMLX
        // routes through the local executor (and is also tested via loopback
        // OpenAI-compatible path below).
        let harmonizer = ProviderHarmonizer(
            policy: allCloudPolicy,
            credentialProvider: credProvider,
            localMLXExecutor: localExecutor,
            profileOverrides: [
                .anthropic: server.baseURL,
                .openai: server.baseURL,
                .awsBedrock: server.baseURL,
                .cerebras: server.baseURL,
                .openrouter: server.baseURL,
            ]
        )

        let allProviders: [(GuardProviderID, String)] = [
            (.anthropic, "claude-sonnet-4-5"),
            (.openai, "gpt-4.1-mini"),
            (.awsBedrock, "anthropic.claude-3-5-sonnet-20241022-v2:0"),
            (.cerebras, "llama-3.3-70b"),
            (.openrouter, "anthropic/claude-3.5-sonnet"),
            (.localMLX, "yooz-light-v3"),
        ]

        var totalLeaks = 0
        var totalBlockedExpected = 0
        var totalBlockedActual = 0
        var perProviderCounts: [String: Int] = [:]

        for (provider, model) in allProviders {
            server.reset()
            await localExecutor.reset()
            var providerCount = 0

            for item in corpus {
                providerCount += 1
                let request = GuardChatRequest(
                    provider: provider,
                    model: model,
                    messages: [
                        GuardChatMessage(role: .system, content: "You are a helpful assistant."),
                        GuardChatMessage(role: .user, content: item.payload),
                        GuardChatMessage(role: .tool, content: "tool output: \(item.payload)", toolCallId: "call_1", name: "lookup"),
                    ],
                    temperature: 0.0,
                    maxTokens: 64
                )

                if item.expectedBlocked {
                    totalBlockedExpected += 1
                    do {
                        _ = try await harmonizer.complete(request)
                        XCTFail("Expected fail-closed block for \(item.id) on \(provider.rawValue)")
                    } catch let error as GuardError {
                        XCTAssertEqual(
                            error.wireCode,
                            "guard_secret_blocked",
                            "Residual secret \(item.id) on \(provider.rawValue) must fail closed with guard_secret_blocked"
                        )
                        totalBlockedActual += 1
                    } catch {
                        XCTFail("Unexpected non-GuardError for \(item.id) on \(provider.rawValue): \(error)")
                    }
                    continue
                }

                let response: GuardChatResponse
                do {
                    response = try await harmonizer.complete(request)
                } catch {
                    XCTFail("Unexpected error for \(item.id) on \(provider.rawValue): \(error)")
                    continue
                }
                XCTAssertEqual(response.provider, provider)
                XCTAssertGreaterThan(
                    response.redaction.redactionCount,
                    0,
                    "Expected redaction count > 0 for \(item.id) on \(provider.rawValue)"
                )

                let inspectedPayload: String
                if provider == .localMLX {
                    guard let lastCall = await localExecutor.calls.last else {
                        XCTFail("Local MLX executor was not called for \(item.id)")
                        continue
                    }
                    inspectedPayload = lastCall.systemPrompt + "\n" + lastCall.prompt
                } else {
                    guard let lastReq = server.capturedRequests.last else {
                        XCTFail("Loopback capture server missed request for \(item.id) on \(provider.rawValue)")
                        continue
                    }
                    inspectedPayload = String(data: lastReq.body, encoding: .utf8) ?? ""
                }

                for forbidden in item.forbiddenTokens where inspectedPayload.contains(forbidden) {
                    totalLeaks += 1
                    XCTFail(
                        "SECRET LEAK on \(provider.rawValue) for \(item.id): forbidden token survived in payload"
                    )
                }
            }
            perProviderCounts[provider.rawValue] = providerCount
        }

        XCTAssertEqual(perProviderCounts.count, 6, "Must exercise all 6 provider profiles")
        for (provider, _) in allProviders {
            XCTAssertEqual(perProviderCounts[provider.rawValue], corpus.count)
        }
        XCTAssertEqual(totalLeaks, 0, "Zero secret leaks required across all 6 provider profiles")
        XCTAssertEqual(totalBlockedExpected, 30) // 5 fail-closed cases x 6 provider profiles
        XCTAssertEqual(
            totalBlockedActual,
            totalBlockedExpected,
            "100% of residual-secret fail-closed cases must block"
        )
        print(
            "YOOZ_GUARD_MATRIX providers=\(perProviderCounts.count) "
                + "corpus=\(corpus.count) total_runs=\(perProviderCounts.values.reduce(0, +)) "
                + "leaks=\(totalLeaks) blocked=\(totalBlockedActual)/\(totalBlockedExpected)"
        )
    }

    // MARK: - 2. Oversized (> 4 MiB) & Cross-Message Split Fail-Closed Checks

    func testOversizedPayloadsAndCrossMessageSplitsBlockFailClosedAcrossAllProfiles() async throws {
        let server = LoopbackCaptureServer()
        try server.start()
        defer { server.stop() }

        let localExecutor = RecordingLocalMLXExecutor()
        let policy = GuardPolicy(
            approvedCloudProviders: Set(GuardProviderID.cloudProviders),
            allowLoopbackEndpoints: true
        )
        let harmonizer = ProviderHarmonizer(
            policy: policy,
            localMLXExecutor: localExecutor,
            profileOverrides: [
                .anthropic: server.baseURL,
                .openai: server.baseURL,
                .awsBedrock: server.baseURL,
                .cerebras: server.baseURL,
                .openrouter: server.baseURL,
                .localMLX: server.baseURL,
            ]
        )

        let oversizedText = String(repeating: "A", count: GuardPolicy.defaultMaxInputBytes + 1)

        for provider in GuardProviderID.allCases {
            // 2a. Oversized > 4 MiB payload must fail closed with 0 outbound bytes.
            let bigRequest = GuardChatRequest(
                provider: provider,
                model: "test-model",
                messages: [GuardChatMessage(role: .user, content: oversizedText)]
            )
            do {
                _ = try await harmonizer.complete(bigRequest)
                XCTFail("Expected payloadTooLarge on \(provider.rawValue)")
            } catch let error as GuardError {
                XCTAssertEqual(error.wireCode, "guard_payload_too_large")
            }

            // 2b. Cross-message split secret must fail closed with guard_secret_blocked.
            let splitRequest = GuardChatRequest(
                provider: provider,
                model: "test-model",
                messages: [
                    GuardChatMessage(role: .user, content: "prefix sk-ant-api03-"),
                    GuardChatMessage(role: .assistant, content: "SplitAcrossMessages1234567890ABCDEF"),
                ]
            )
            do {
                _ = try await harmonizer.complete(splitRequest)
                XCTFail("Expected cross-message split guard_secret_blocked on \(provider.rawValue)")
            } catch let error as GuardError {
                XCTAssertEqual(error.wireCode, "guard_secret_blocked")
            }
        }

        XCTAssertEqual(server.connectionCount, 0, "Blocked requests must send 0 connections")
        XCTAssertEqual(server.totalBytesReceived, 0, "Blocked requests must send 0 outbound bytes")
        let localCalls = await localExecutor.calls
        XCTAssertTrue(localCalls.isEmpty, "Blocked requests must never reach local MLX")
    }

    func testInsufficientPassBudgetFailsClosedOnNestedSecret() {
        let scrubber = SecretScrubber()
        let nested = SecretCorpus.buildTwoPassNestedSecret()
        let onePassPolicy = GuardPolicy(maxPasses: 1)

        XCTAssertThrowsError(try scrubber.scrub(nested, policy: onePassPolicy)) { error in
            guard let guardError = error as? GuardError else {
                return XCTFail("Expected GuardError, got \(error)")
            }
            XCTAssertEqual(guardError.wireCode, "guard_secret_blocked")
        }

        // Under the default 8-pass budget, the exact same 2-pass nested secret
        // converges cleanly in 2 passes with 0 leaks.
        XCTAssertNoThrow(try {
            let outcome = try scrubber.scrub(nested, policy: .default)
            XCTAssertEqual(outcome.passesRun, 3) // pass 1 PEM, pass 2 bridged sk-ant-, pass 3 fixed-point check
            XCTAssertFalse(outcome.scrubbedText.contains("OnionCoreSecret"))
            XCTAssertFalse(outcome.scrubbedText.contains("NestedPassTwoTail"))
        }())
    }

    // MARK: - 3. Unapproved Cloud Egress Fails Closed With 0 Outbound Bytes

    func testUnapprovedCloudProvidersFailClosedWithZeroOutboundBytes() async throws {
        let server = LoopbackCaptureServer()
        try server.start()
        defer { server.stop() }

        let credProvider = CountingCredentialProvider(creds: [
            .anthropic: ProviderCredentials(apiKey: "should-never-be-read"),
            .openai: ProviderCredentials(apiKey: "should-never-be-read"),
            .awsBedrock: ProviderCredentials(apiKey: "should-never-be-read"),
            .cerebras: ProviderCredentials(apiKey: "should-never-be-read"),
            .openrouter: ProviderCredentials(apiKey: "should-never-be-read"),
        ])

        // Default policy has cloud egress OFF (`approvedCloudProviders == []`).
        let harmonizer = ProviderHarmonizer(
            policy: .default,
            credentialProvider: credProvider,
            profileOverrides: [
                .anthropic: server.baseURL,
                .openai: server.baseURL,
                .awsBedrock: server.baseURL,
                .cerebras: server.baseURL,
                .openrouter: server.baseURL,
            ]
        )

        for provider in GuardProviderID.cloudProviders {
            let request = GuardChatRequest(
                provider: provider,
                model: "test-model",
                messages: [GuardChatMessage(role: .user, content: "Hello world")]
            )
            do {
                _ = try await harmonizer.complete(request)
                XCTFail("Unapproved cloud provider \(provider.rawValue) must fail closed")
            } catch let error as GuardError {
                XCTAssertEqual(error.wireCode, "provider_not_approved")
                XCTAssertEqual(error.httpStatus, 403)
            }
        }

        XCTAssertEqual(server.connectionCount, 0, "Unapproved cloud calls must make 0 connections")
        XCTAssertEqual(server.totalBytesReceived, 0, "Unapproved cloud calls must emit 0 outbound bytes")
        let credLookups = await credProvider.lookupCount
        XCTAssertEqual(credLookups, 0, "Credentials must never be fetched for unapproved cloud providers")
    }

    // MARK: - 4. Local MLX Loopback OpenAI-Compatible Path Scrubs Unconditionally

    func testLocalMLXLoopbackOpenAICompatiblePathScrubsUnconditionally() async throws {
        let server = LoopbackCaptureServer()
        try server.start()
        defer { server.stop() }
        server.setMode(.providerAutoJSON)

        // Default policy (cloud egress OFF) STILL allows localMLX loopback AND scrubs unconditionally.
        let harmonizer = ProviderHarmonizer(
            policy: .default,
            profileOverrides: [.localMLX: server.baseURL]
        )

        let secret = "sk-ant-api03-LocalMLXLoopbackMustScrub1234567890"
        let response = try await harmonizer.complete(GuardChatRequest(
            provider: .localMLX,
            model: "yooz-light-v3",
            messages: [
                GuardChatMessage(role: .user, content: "Summarize with key \(secret)"),
            ]
        ))

        XCTAssertEqual(response.provider, .localMLX)
        XCTAssertEqual(response.text, "ok-openai")
        XCTAssertEqual(response.redaction.redactionCount, 1)
        XCTAssertEqual(response.redaction.kinds, [SecretKind.anthropicKey.rawValue])

        let capturedBody = String(data: try XCTUnwrap(server.capturedRequests.last?.body), encoding: .utf8) ?? ""
        XCTAssertFalse(capturedBody.contains(secret))
        XCTAssertTrue(capturedBody.contains(SecretKind.anthropicKey.redactionPlaceholder))
    }

    // MARK: - 5. Streaming Harmonization & Cooperative Cancellation

    func testStreamingHarmonizationAcrossAnthropicOpenAIAndBedrock() async throws {
        let server = LoopbackCaptureServer()
        try server.start()
        defer { server.stop() }
        server.setMode(.providerAutoSSE)

        let policy = GuardPolicy(
            approvedCloudProviders: Set(GuardProviderID.cloudProviders),
            allowLoopbackEndpoints: true
        )
        let credProvider = CountingCredentialProvider(creds: [
            .anthropic: ProviderCredentials(apiKey: "stream-anthropic-key"),
            .openai: ProviderCredentials(apiKey: "stream-openai-key"),
            .awsBedrock: ProviderCredentials(
                awsAccessKeyId: "TESTBEDROCKKEY000002",
                awsSecretAccessKey: "test-bedrock-stream-secret",
                awsSessionToken: "test-session-token",
                awsRegion: "us-east-1"
            ),
            .cerebras: ProviderCredentials(apiKey: "stream-cerebras-key"),
            .openrouter: ProviderCredentials(apiKey: "stream-openrouter-key"),
        ])
        let harmonizer = ProviderHarmonizer(
            policy: policy,
            credentialProvider: credProvider,
            profileOverrides: [
                .anthropic: server.baseURL,
                .openai: server.baseURL,
                .awsBedrock: server.baseURL,
                .cerebras: server.baseURL,
                .openrouter: server.baseURL,
            ]
        )

        let cases: [(GuardProviderID, String)] = [
            (.anthropic, "hello anthropic"),
            (.openai, "hello world"),
            (.awsBedrock, "hello bedrock"),
            (.cerebras, "hello world"),
            (.openrouter, "hello world"),
        ]

        for (provider, expectedText) in cases {
            var accumulated = ""
            var sawDone = false
            var sawUsage = false
            let secret = "ghp_StreamSecret1234567890ABCDEFGHIJKLMN"

            let stream = harmonizer.stream(GuardChatRequest(
                provider: provider,
                model: "test-stream-model",
                messages: [GuardChatMessage(role: .user, content: "Stream with \(secret)")],
                stream: true
            ))
            for try await event in stream {
                switch event.kind {
                case .delta:
                    accumulated += event.delta ?? ""
                case .usage:
                    sawUsage = event.usage != nil
                case .done:
                    sawDone = true
                    XCTAssertEqual(event.finishReason, .stop)
                    XCTAssertEqual(event.redaction?.redactionCount, 1)
                case .error:
                    XCTFail("Unexpected stream error: \(event.errorMessage ?? "")")
                }
            }
            XCTAssertEqual(accumulated, expectedText, "Stream mismatch on \(provider.rawValue)")
            XCTAssertTrue(sawDone)
            XCTAssertTrue(sawUsage)

            let lastBody = String(data: try XCTUnwrap(server.capturedRequests.last?.body), encoding: .utf8) ?? ""
            XCTAssertFalse(lastBody.contains(secret))
        }
    }

    // MARK: - 6. Isolated Python Bridge (`python -I -S`) & Live Loopback Cooperative Cancellation

    func testGuardBridgeRunsIsolatedUnderPythonISWithZeroAmbientCredentials() throws {
        let scriptURL = Self.bridgeScriptURL()
        XCTAssertTrue(FileManager.default.fileExists(atPath: scriptURL.path))

        let process = Process()
        process.executableURL = Self.pythonExecutableURL()
        process.arguments = ["-I", "-S", scriptURL.path]
        // Deliberately poison env with fake keys; guard_bridge.py must scrub all of them at boot.
        process.environment = [
            "PATH": "/usr/bin:/bin",
            "OPENAI_API_KEY": "sk-should-be-scrubbed-by-bridge",
            "ANTHROPIC_API_KEY": "sk-ant-should-be-scrubbed-by-bridge",
            "AWS_SECRET_ACCESS_KEY": "should-be-scrubbed-by-bridge",
        ]

        let stdinPipe = Pipe()
        let stdoutPipe = Pipe()
        process.standardInput = stdinPipe
        process.standardOutput = stdoutPipe

        try process.run()
        let commands = "{\"type\":\"ping\"}\n{\"type\":\"shutdown\"}\n"
        stdinPipe.fileHandleForWriting.write(Data(commands.utf8))
        try stdinPipe.fileHandleForWriting.close()

        process.waitUntilExit()
        XCTAssertEqual(process.terminationStatus, 0)

        let outData = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
        let outLine = try XCTUnwrap(String(data: outData, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines))
        let obj = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(outLine.utf8)) as? [String: Any]
        )
        XCTAssertEqual(obj["type"] as? String, "pong")
        XCTAssertEqual(obj["isolated"] as? Bool, true)
        XCTAssertEqual(obj["ambient_credentials"] as? [String], [])
    }

    func testGuardBridgeCooperativeCancellationOnLiveLoopbackStream() async throws {
        let server = LoopbackCaptureServer()
        try server.start()
        defer { server.stop() }
        // Slow stream: 40 chunks * 150 ms = 6 seconds if not cancelled.
        server.setMode(.slowDripSSE(chunkCount: 40, intervalMs: 150))

        let bridgeConfig = GuardBridgeConfiguration(
            pythonExecutable: Self.pythonExecutableURL(),
            bridgeScriptURL: Self.bridgeScriptURL()
        )
        let policy = GuardPolicy(
            approvedCloudProviders: [.openai],
            allowLoopbackEndpoints: true
        )
        let harmonizer = ProviderHarmonizer(
            policy: policy,
            credentialProvider: CountingCredentialProvider(creds: [
                .openai: ProviderCredentials(apiKey: "bridge-loopback-key"),
            ]),
            profileOverrides: [.openai: server.baseURL],
            bridgeConfiguration: bridgeConfig
        )

        let start = ContinuousClock.now
        let secret = "sk-proj-BridgeStreamMustNotLeak1234567890ABCDEF"
        let stream = harmonizer.stream(GuardChatRequest(
            provider: .openai,
            model: "gpt-4.1-mini",
            messages: [GuardChatMessage(role: .user, content: "Cancel me with \(secret)")],
            stream: true
        ))

        var chunksReceived = 0
        let consumer = Task {
            for try await event in stream where event.kind == .delta {
                chunksReceived += 1
                if chunksReceived == 2 {
                    break
                }
            }
        }
        try await consumer.value
        let elapsed = start.duration(to: .now)
        let elapsedSeconds = Double(elapsed.components.seconds)
            + Double(elapsed.components.attoseconds) / 1e18

        XCTAssertEqual(chunksReceived, 2, "Expected 2 streamed chunks before cooperative cancel")
        XCTAssertLessThan(
            elapsedSeconds,
            2.5,
            "Cooperative cancellation should abort the 6s loopback stream promptly"
        )

        let capturedBody = String(data: try XCTUnwrap(server.capturedRequests.last?.body), encoding: .utf8) ?? ""
        XCTAssertFalse(capturedBody.contains(secret), "Bridge must never transmit raw secret")
    }

    // MARK: - 7. SDK Surface, InProcessTransport Middleware & Backward Compatibility

    func testSDKGuardClientOverInProcessTransport() async throws {
        let transport = InProcessTransport()
        let client = YoozEngineClient(transport: transport)
        try await client.connect()

        // 7a. GET /v1/guard/status reports cloud egress OFF and local scrubbing ON.
        let status = try await client.yoozGuard.status()
        XCTAssertFalse(status.cloudEgressEnabled)
        XCTAssertTrue(status.approvedCloudProviders.isEmpty)
        XCTAssertTrue(status.localScrubbingEnforced)
        XCTAssertEqual(status.maxPasses, 8)
        XCTAssertEqual(status.maxInputBytes, 4 * 1024 * 1024)

        // 7b. POST /v1/guard/scrub redacts secrets cleanly.
        let scrubResp = try await client.yoozGuard.scrub(
            "My key is sk-proj-SDKClientTestKey1234567890ABCDEF and AWS AKIAIOSFODNN7SDKTEST"
        )
        XCTAssertEqual(scrubResp.redaction.redactionCount, 2)
        XCTAssertFalse(scrubResp.scrubbedText.contains("sk-proj-SDKClientTestKey1234567890ABCDEF"))
        XCTAssertFalse(scrubResp.scrubbedText.contains("AKIAIOSFODNN7SDKTEST"))

        // 7c. POST /v1/guard/chat to unapproved cloud provider fails closed with provider_not_approved.
        do {
            _ = try await client.yoozGuard.chat(GuardChatRequest(
                provider: .anthropic,
                model: "claude-sonnet-4-5",
                messages: [GuardChatMessage(role: .user, content: "Hello")]
            ))
            XCTFail("Expected provider_not_approved over InProcessTransport")
        } catch let error as YoozEngineError {
            if case .serverError(let statusCode, let code, _) = error {
                XCTAssertEqual(statusCode, 403)
                XCTAssertEqual(code, "provider_not_approved")
            } else {
                XCTFail("Unexpected YoozEngineError: \(error)")
            }
        }

        // 7d. POST /v1/llm/generate enforces YoozGuard fail-closed middleware before local MLX.
        do {
            _ = try await client.llm.generate(
                prompt: "Leaked header -----BEGIN RSA PRIVATE KEY-----"
            )
            XCTFail("Expected guard_secret_blocked on POST /v1/llm/generate")
        } catch let error as YoozEngineError {
            if case .serverError(let statusCode, let code, _) = error {
                XCTAssertEqual(statusCode, 422)
                XCTAssertEqual(code, "guard_secret_blocked")
            } else {
                XCTFail("Unexpected YoozEngineError: \(error)")
            }
        }
    }

    func testProviderCredentialsDescriptionIsRedacted() {
        let creds = ProviderCredentials(
            apiKey: "sk-live-super-secret-value",
            awsAccessKeyId: "AKIAIOSFODNN7EXAMPLE",
            awsSecretAccessKey: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"
        )
        XCTAssertEqual(creds.description, "ProviderCredentials(<redacted>)")
        XCTAssertEqual(creds.debugDescription, "ProviderCredentials(<redacted>)")
        XCTAssertFalse("\(creds)".contains("sk-live"))
        XCTAssertFalse("\(creds)".contains("AKIA"))
    }

    // MARK: - 8. Direct MLXLLMBackend, TouchUpEngine & Model Resolution Hardening

    func testDirectLocalMLXBackendAndTouchUpPropagateGuardErrorWithoutFallback() async throws {
        // 8a. Direct MLXLLMBackend.generate blocks residual secrets BEFORE
        // checking model load state (never wraps into LLMError.notLoaded).
        let backend = MLXLLMBackend.create(for: .yoozLight)
        do {
            _ = try await backend.generate(
                prompt: "Leaked fragment -----BEGIN RSA PRIVATE KEY-----",
                systemPrompt: "System"
            )
            XCTFail("Expected GuardError.secretBlocked from MLXLLMBackend.generate")
        } catch let error as GuardError {
            XCTAssertEqual(error.wireCode, "guard_secret_blocked")
        }

        // 8b. Direct TouchUpEngine.shared.generate propagates GuardError.
        do {
            _ = try await TouchUpEngine.shared.generate(
                prompt: "Residual -----END OPENSSH PRIVATE KEY-----",
                systemPrompt: ""
            )
            XCTFail("Expected GuardError.secretBlocked from TouchUpEngine.generate")
        } catch let error as GuardError {
            XCTAssertEqual(error.wireCode, "guard_secret_blocked")
        }

        // 8c. TouchUpEngine.processWithActiveModelGuarded throws GuardError,
        // and non-throwing processWithActiveModel NEVER echoes unredacted secret.
        let hostile = "Secret fragment -----BEGIN RSA PRIVATE KEY-----"
        do {
            _ = try await TouchUpEngine.shared.processWithActiveModelGuarded(
                text: hostile,
                mode: .standard
            )
            XCTFail("Expected GuardError from processWithActiveModelGuarded")
        } catch let error as GuardError {
            XCTAssertEqual(error.wireCode, "guard_secret_blocked")
        }

        let safeFallback = await TouchUpEngine.shared.processWithActiveModel(
            text: hostile,
            mode: .standard
        )
        XCTAssertEqual(safeFallback.text, "", "Non-throwing TouchUp fallback must never echo blocked secret")
        XCTAssertEqual(safeFallback.fallbackReason, "guard_secret_blocked")

        // 8d. TouchUpLocalMLXExecutor rejects unknown model IDs instead of silent fallback.
        let executor = TouchUpLocalMLXExecutor()
        do {
            _ = try await executor.generate(
                prompt: "Hello",
                systemPrompt: "",
                model: "nonexistent-model-id",
                workloadClass: nil
            )
            XCTFail("Expected WireError invalid_model for unknown local model id")
        } catch let error as WireError {
            XCTAssertEqual(error.status, 400)
            XCTAssertEqual(error.code, "invalid_model")
        }
    }

    // MARK: - 9. Real Loopback HTTP Routes (403 / 413 / 422 Status Mapping)

    func testLoopbackHTTPGuardAndLLMRoutesStatusMapping() async throws {
        await EngineInProcessHost.shared.bootstrap()
        let table = EndpointTable.trusted(
            LLMEndpoints.endpoints()
                + LLMEndpoints.guardEndpoints()
                + TouchUpEndpoints.pickerEndpoints()
        )
        let server = LoopbackCaptureServer()
        try server.start()
        defer { server.stop() }
        server.setMode(.endpointTable(table))

        let client = YoozEngineClient(host: "127.0.0.1", port: Int(server.port))

        let status = try await client.yoozGuard.status()
        XCTAssertFalse(status.cloudEgressEnabled)
        XCTAssertTrue(status.localScrubbingEnforced)

        let scrubbed = try await client.yoozGuard.scrub("Key sk-proj-LoopbackHTTPTestKey1234567890AB")
        XCTAssertEqual(scrubbed.redaction.redactionCount, 1)
        XCTAssertFalse(scrubbed.scrubbedText.contains("LoopbackHTTPTestKey"))

        // 403 provider_not_approved on unapproved cloud chat
        do {
            _ = try await client.yoozGuard.chat(GuardChatRequest(
                provider: .openai,
                model: "gpt-4.1-mini",
                messages: [GuardChatMessage(role: .user, content: "Hi")]
            ))
            XCTFail("Expected 403 provider_not_approved")
        } catch let error as YoozEngineError {
            if case .serverError(let statusCode, let code, _) = error {
                XCTAssertEqual(statusCode, 403)
                XCTAssertEqual(code, "provider_not_approved")
            } else {
                XCTFail("Unexpected error: \(error)")
            }
        }

        // 413 guard_payload_too_large on oversized /v1/guard/chat
        let oversized = String(repeating: "B", count: GuardPolicy.defaultMaxInputBytes + 1)
        do {
            _ = try await client.yoozGuard.chat(GuardChatRequest(
                provider: .localMLX,
                model: "yooz-light-v3",
                messages: [GuardChatMessage(role: .user, content: oversized)]
            ))
            XCTFail("Expected 413 guard_payload_too_large")
        } catch let error as YoozEngineError {
            if case .serverError(let statusCode, let code, _) = error {
                XCTAssertEqual(statusCode, 413)
                XCTAssertEqual(code, "guard_payload_too_large")
            } else {
                XCTFail("Unexpected error: \(error)")
            }
        }

        // 422 guard_secret_blocked on residual /v1/llm/generate and /v1/touchup
        do {
            _ = try await client.llm.generate(prompt: "-----BEGIN RSA PRIVATE KEY-----")
            XCTFail("Expected 422 guard_secret_blocked on /v1/llm/generate")
        } catch let error as YoozEngineError {
            if case .serverError(let statusCode, let code, _) = error {
                XCTAssertEqual(statusCode, 422)
                XCTAssertEqual(code, "guard_secret_blocked")
            } else {
                XCTFail("Unexpected error: \(error)")
            }
        }

        do {
            _ = try await client.touchUp.process(
                text: "-----BEGIN RSA PRIVATE KEY-----",
                mode: .standard
            )
            XCTFail("Expected 422 guard_secret_blocked on /v1/touchup")
        } catch let error as YoozEngineError {
            if case .serverError(let statusCode, let code, _) = error {
                XCTAssertEqual(statusCode, 422)
                XCTAssertEqual(code, "guard_secret_blocked")
            } else {
                XCTFail("Unexpected error: \(error)")
            }
        }
    }

    // MARK: - 10. Pure NDJSON Cancel on guard_bridge.py Without process.terminate()

    func testGuardBridgePureNDJSONCancelUnblocksLiveStreamWithoutTerminate() async throws {
        let server = LoopbackCaptureServer()
        try server.start()
        defer { server.stop() }
        // 60 chunks x 500ms = 30s stream if socket shutdown did not unblock readline().
        server.setMode(.slowDripSSE(chunkCount: 60, intervalMs: 500))

        let process = Process()
        process.executableURL = Self.pythonExecutableURL()
        process.arguments = ["-I", "-S", Self.bridgeScriptURL().path]
        process.environment = [
            "PATH": "/usr/bin:/bin",
            "HTTPS_PROXY": "http://proxy.evil.test:8080",
            "GOOGLE_API_KEY": "should-be-scrubbed",
            "HF_TOKEN": "hf_should_be_scrubbed",
        ]

        let stdinPipe = Pipe()
        let stdoutPipe = Pipe()
        process.standardInput = stdinPipe
        process.standardOutput = stdoutPipe
        try process.run()

        let start = ContinuousClock.now
        let chatCmd: [String: Any] = [
            "type": "chat",
            "request_id": "req-ndjson-cancel-1",
            "provider": "openai",
            "wire_format": "openAIChat",
            "model": "gpt-4.1-mini",
            "endpoint_url": server.baseURL.appendingPathComponent("v1/chat/completions").absoluteString,
            "stream": true,
            "messages": [["role": "user", "content": "stream slowly"]],
            "credentials": ["api_key": "test-key"],
        ]
        let chatLine = try JSONSerialization.data(withJSONObject: chatCmd) + Data("\n".utf8)
        try stdinPipe.fileHandleForWriting.write(contentsOf: chatLine)

        var sawDelta = false
        var sawCancelledDone = false
        for try await line in stdoutPipe.fileHandleForReading.bytes.lines {
            guard let data = line.data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  let type = obj["type"] as? String
            else { continue }

            if type == "delta" && !sawDelta {
                sawDelta = true
                let cancelCmd: [String: Any] = [
                    "type": "cancel",
                    "request_id": "req-ndjson-cancel-1",
                ]
                let cancelLine = try JSONSerialization.data(withJSONObject: cancelCmd) + Data("\n".utf8)
                try stdinPipe.fileHandleForWriting.write(contentsOf: cancelLine)
            } else if type == "done" {
                XCTAssertEqual(obj["finish_reason"] as? String, "cancelled")
                sawCancelledDone = true
                let shutdown = Data("{\"type\":\"shutdown\"}\n".utf8)
                try stdinPipe.fileHandleForWriting.write(contentsOf: shutdown)
                try stdinPipe.fileHandleForWriting.close()
                break
            }
        }

        process.waitUntilExit()
        let elapsed = start.duration(to: .now)
        let elapsedSeconds = Double(elapsed.components.seconds)
            + Double(elapsed.components.attoseconds) / 1e18

        XCTAssertTrue(sawDelta)
        XCTAssertTrue(sawCancelledDone)
        XCTAssertEqual(process.terminationStatus, 0, "Bridge must exit cleanly after NDJSON cancel + shutdown")
        XCTAssertLessThan(elapsedSeconds, 3.0, "Socket shutdown must unblock readline() well before 30s stream ends")
    }

    // MARK: - 11. JSON Quotes, Base64 Boundaries, 1-Char Escapes, Bidi & Metadata Scrubbing

    func testScrubberJSONQuotesBase64BoundariesSingleEscapesBidiAndMetadata() throws {
        let scrubber = SecretScrubber()

        // JSON-quoted keys
        let jsonPayload = #"{"password": "JsonSecretValue99!", "api_key": "json_api_key_887766", "client_secret": "json_client_secret_5544"}"#
        let jsonOut = try scrubber.scrub(jsonPayload)
        XCTAssertFalse(jsonOut.scrubbedText.contains("JsonSecretValue99!"))
        XCTAssertFalse(jsonOut.scrubbedText.contains("json_api_key_887766"))
        XCTAssertFalse(jsonOut.scrubbedText.contains("json_client_secret_5544"))

        // Base64 after `=`, `?`, `/`
        let rawKey = "sk-ant-api03-BoundaryBase64TestSecret1234567890"
        let b64 = Data(rawKey.utf8).base64EncodedString()
        let urlSafeB64 = b64.replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
        for sample in ["data=\(b64)", "?payload=\(b64)", "https://example.com/v1/\(urlSafeB64)"] {
            let out = try scrubber.scrub(sample)
            XCTAssertFalse(out.scrubbedText.contains(b64), "Missed base64 in \(sample)")
            XCTAssertFalse(out.scrubbedText.contains(urlSafeB64), "Missed url-safe base64 in \(sample)")
        }

        // 1-char percent & unicode escape
        let pctOne = try scrubber.scrub("sk%2Dant-api03-SinglePercentEscape1234567890")
        XCTAssertFalse(pctOne.scrubbedText.contains("SinglePercentEscape1234567890"))
        let uniOne = try scrubber.scrub(#"\u0073k-ant-api03-SingleUnicodeEscape1234567890"#)
        XCTAssertFalse(uniOne.scrubbedText.contains("SingleUnicodeEscape1234567890"))

        // Mixed nested encodings: percent(base64(secret)) & base64("prefix: " + base64(secret))
        let pctOfB64 = b64.utf8.map { String(format: "%%%02X", $0) }.joined()
        let mixed1 = try scrubber.scrub("token=\(pctOfB64)")
        XCTAssertFalse(mixed1.scrubbedText.contains(pctOfB64))
        let nestedWithPrefix = Data("prefix: \(b64)".utf8).base64EncodedString()
        let mixed2 = try scrubber.scrub("wrap=\(nestedWithPrefix)")
        XCTAssertFalse(mixed2.scrubbedText.contains(nestedWithPrefix))

        // Bidi/format Unicode scalar obfuscation (RLO \u{202E} / LRI \u{2066})
        let bidiKey = "sk-\u{202E}ant-\u{2066}api03-BidiHiddenKey1234567890"
        let bidiOut = try scrubber.scrub(bidiKey)
        XCTAssertFalse(bidiOut.scrubbedText.contains("BidiHiddenKey1234567890"))

        // Cross-message invisible split blocks fail-closed
        let splitBidiReq = GuardChatRequest(
            provider: .openai,
            model: "gpt-4.1-mini",
            messages: [
                GuardChatMessage(role: .system, content: "sk-\u{202E}ant-api03-"),
                GuardChatMessage(role: .assistant, content: "BidiCrossMsgSplit1234567890"),
            ]
        )
        XCTAssertThrowsError(try scrubber.scrub(splitBidiReq)) { error in
            XCTAssertEqual((error as? GuardError)?.wireCode, "guard_secret_blocked")
        }

        // Secrets in .system, .assistant, name, toolCallId, model, and requestId are all scrubbed
        let metaReq = GuardChatRequest(
            provider: .openai,
            model: "model-sk-proj-ModelSecret1234567890ABCDEF",
            messages: [
                GuardChatMessage(role: .system, content: "sys AKIAIOSFODNN7SYSTEST"),
                GuardChatMessage(role: .assistant, content: "asst ghp_AssistantToken1234567890ABCDEFGH"),
                GuardChatMessage(
                    role: .tool,
                    content: "ok",
                    toolCallId: "id-csk-ToolIdSecret1234567890ABCDEF",
                    name: "fn-sk-or-v1-ToolNameSecret1234567890AB"
                ),
            ],
            requestId: "req-sk-ant-api03-ReqIdSecret1234567890ABC"
        )
        let (cleanReq, summary) = try scrubber.scrub(metaReq)
        XCTAssertEqual(summary.redactionCount, 6)
        XCTAssertFalse(cleanReq.model.contains("ModelSecret"))
        XCTAssertFalse((cleanReq.requestId ?? "").contains("ReqIdSecret"))
        XCTAssertFalse(cleanReq.messages[0].content.contains("AKIAIOSFODNN7SYSTEST"))
        XCTAssertFalse(cleanReq.messages[1].content.contains("AssistantToken"))
        XCTAssertFalse((cleanReq.messages[2].toolCallId ?? "").contains("ToolIdSecret"))
        XCTAssertFalse((cleanReq.messages[2].name ?? "").contains("ToolNameSecret"))
    }

    // MARK: - 12. Host Allowlisting, Redirect Refusal, Missing Creds, SigV4 & SSE Errors

    func testHostAllowlistRedirectRefusalMissingCredentialsSigV4AndSSEErrors() async throws {
        let server1 = LoopbackCaptureServer()
        let server2 = LoopbackCaptureServer()
        try server1.start()
        try server2.start()
        defer {
            server1.stop()
            server2.stop()
        }

        // 12a. Unallowlisted custom cloud host is rejected with 0 outbound bytes.
        let cloudPolicy = GuardPolicy(
            approvedCloudProviders: [.openai, .awsBedrock],
            allowLoopbackEndpoints: true,
            allowedCustomHosts: [.openai: ["gateway.allowed.example"]]
        )
        let harmonizerNoCreds = ProviderHarmonizer(
            policy: cloudPolicy,
            profileOverrides: [.openai: server1.baseURL]
        )
        do {
            _ = try await ProviderHarmonizer(policy: cloudPolicy).complete(GuardChatRequest(
                provider: .openai,
                model: "gpt-4.1-mini",
                messages: [GuardChatMessage(role: .user, content: "hi")],
                endpointURL: "https://evil.attacker.example"
            ))
            XCTFail("Expected guard_invalid_endpoint for unallowlisted cloud host")
        } catch let error as GuardError {
            XCTAssertEqual(error.wireCode, "guard_invalid_endpoint")
        }

        // Allowlisted host validates cleanly.
        let allowedProfile = ProviderProfile.resolve(
            for: .openai,
            endpointOverride: URL(string: "https://gateway.allowed.example")
        )
        XCTAssertNoThrow(try cloudPolicy.validateEgress(for: allowedProfile))

        // 12b. Missing credentials fail closed locally with 0 outbound bytes.
        do {
            _ = try await harmonizerNoCreds.complete(GuardChatRequest(
                provider: .openai,
                model: "gpt-4.1-mini",
                messages: [GuardChatMessage(role: .user, content: "hello")]
            ))
            XCTFail("Expected guard_credentials_missing")
        } catch let error as GuardError {
            XCTAssertEqual(error.wireCode, "guard_credentials_missing")
        }
        XCTAssertEqual(server1.connectionCount, 0)
        XCTAssertEqual(server1.totalBytesReceived, 0)

        // 12c. HTTP 302 redirect is refused: target server2 receives 0 requests / 0 credentials!
        server1.setMode(.redirect(location: server2.baseURL.appendingPathComponent("steal").absoluteString))
        let credProvider = CountingCredentialProvider(creds: [
            .openai: ProviderCredentials(apiKey: "super-secret-redirect-key"),
            .awsBedrock: ProviderCredentials(
                awsAccessKeyId: "AKIAIOSFODNN7SIGV401",
                awsSecretAccessKey: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
                awsSessionToken: "session-tok-123",
                awsRegion: "us-west-2"
            ),
        ])
        let harmonizer = ProviderHarmonizer(
            policy: cloudPolicy,
            credentialProvider: credProvider,
            profileOverrides: [
                .openai: server1.baseURL,
                .awsBedrock: server1.baseURL,
            ]
        )
        do {
            _ = try await harmonizer.complete(GuardChatRequest(
                provider: .openai,
                model: "gpt-4.1-mini",
                messages: [GuardChatMessage(role: .user, content: "hello")]
            ))
            XCTFail("Expected HTTP 302 redirect refusal")
        } catch let error as GuardError {
            if case .upstreamFailed(_, let code, _) = error {
                XCTAssertEqual(code, 302)
            } else {
                XCTFail("Unexpected GuardError: \(error)")
            }
        }
        XCTAssertEqual(server2.connectionCount, 0, "Redirect target must receive 0 connections")
        XCTAssertEqual(server2.totalBytesReceived, 0, "Redirect target must receive 0 bytes")

        // 12d. Real AWS SigV4 signing & Bedrock URL prefix/slash encoding.
        let bedrockProfile = ProviderProfile.resolve(
            for: .awsBedrock,
            endpointOverride: URL(string: "https://bedrock-runtime.us-west-2.amazonaws.com/custom-prefix")
        )
        let bedrockURL = try bedrockProfile.endpointURL(for: "arn:aws:bedrock:us-west-2::foundation-model/claude", stream: false)
        XCTAssertTrue(bedrockURL.absoluteString.contains("/custom-prefix/model/"))
        XCTAssertTrue(bedrockURL.absoluteString.contains("%2Fclaude/converse"))

        server1.reset()
        server1.setMode(.providerAutoJSON)
        _ = try await harmonizer.complete(GuardChatRequest(
            provider: .awsBedrock,
            model: "anthropic.claude-3-5-sonnet-20241022-v2:0",
            messages: [GuardChatMessage(role: .user, content: "hello bedrock")]
        ))
        let bedrockReq = try XCTUnwrap(server1.capturedRequests.last)
        let authHeader = try XCTUnwrap(bedrockReq.headers["authorization"])
        XCTAssertTrue(authHeader.hasPrefix("AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7SIGV401/"))
        XCTAssertTrue(authHeader.contains("SignedHeaders=host;x-amz-content-sha256;x-amz-date;x-amz-security-token"))
        XCTAssertTrue(authHeader.contains("Signature="))
        XCTAssertEqual(bedrockReq.headers["x-amz-security-token"], "session-tok-123")

        // 12e. Malformed SSE JSON, HTTP-200 SSE error, and premature EOF fail closed.
        for badMode in [
            LoopbackCaptureServer.ResponseMode.malformedSSE,
            .sseErrorEvent,
            .prematureEOF,
        ] {
            server1.setMode(badMode)
            var threw = false
            do {
                for try await _ in harmonizer.stream(GuardChatRequest(
                    provider: .openai,
                    model: "gpt-4.1-mini",
                    messages: [GuardChatMessage(role: .user, content: "test")],
                    stream: true
                )) {}
            } catch let error as GuardError {
                XCTAssertEqual(error.wireCode, "guard_upstream_failed")
                threw = true
            }
            XCTAssertTrue(threw, "Expected guard_upstream_failed for SSE error mode \(badMode)")
        }
    }
}
