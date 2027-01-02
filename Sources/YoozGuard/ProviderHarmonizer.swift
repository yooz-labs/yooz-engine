// ProviderHarmonizer.swift
// YoozGuard
//
// Copyright 2026 Yooz Labs. All rights reserved.

import CryptoKit
import Foundation
import YoozEngineWire

/// Executor abstraction for local MLX inference invoked by `ProviderHarmonizer`
/// after unconditional zero-trust secret scrubbing.
public protocol LocalMLXExecutor: Sendable {
    func generate(
        prompt: String,
        systemPrompt: String,
        model: String,
        workloadClass: GPUWorkloadClass?
    ) async throws -> String
}

/// Credential lookup invoked strictly AFTER `GuardPolicy.validateEgress` and
/// `SecretScrubber.scrub` both pass.
public protocol GuardCredentialProvider: Sendable {
    func credentials(for provider: GuardProviderID) async -> ProviderCredentials?
}

/// Configuration for the optional isolated Python `litellm-core` bridge worker
/// (`YoozEngine/Guard/bridge/guard_bridge.py`), always launched with `-I -S`,
/// a scrubbed minimal environment, and a fresh empty temporary `HOME` directory.
public struct GuardBridgeConfiguration: Sendable, Equatable {
    public let pythonExecutable: URL
    public let bridgeScriptURL: URL
    public let sitePackagesURL: URL?

    public init(
        pythonExecutable: URL,
        bridgeScriptURL: URL,
        sitePackagesURL: URL? = nil
    ) {
        self.pythonExecutable = pythonExecutable
        self.bridgeScriptURL = bridgeScriptURL
        self.sitePackagesURL = sitePackagesURL
    }
}

/// Validated, scrubbed guard chat request ready for dispatch.
public struct PreparedGuardChat: Sendable, Equatable {
    public let profile: ProviderProfile
    public let request: GuardChatRequest
    public let summary: GuardRedactionSummary

    public init(
        profile: ProviderProfile,
        request: GuardChatRequest,
        summary: GuardRedactionSummary
    ) {
        self.profile = profile
        self.request = request
        self.summary = summary
    }
}

/// Single shared middleware entry point enforced across `LLMEndpoints`,
/// `APIServer`, and `InProcessTransport` so every local MLX and cloud LLM call
/// passes through `YoozGuard` before inference.
public enum YoozGuardMiddleware {
    private static let scrubber = SecretScrubber()

    /// Unconditionally scrub a local MLX prompt and system prompt.
    /// Zero bypass flags exist in any build configuration.
    public static func scrubLocalLLM(
        prompt: String,
        systemPrompt: String,
        policy: GuardPolicy = .default
    ) throws -> ScrubbedLocalPrompt {
        try scrubber.scrubLocalPrompt(
            prompt: prompt,
            systemPrompt: systemPrompt,
            policy: policy
        )
    }

    /// Validate egress policy and unconditionally scrub a `GuardChatRequest`
    /// before dispatch to either a cloud provider or local MLX backend.
    public static func prepareChatRequest(
        _ request: GuardChatRequest,
        policy: GuardPolicy,
        endpointOverride: URL? = nil
    ) throws -> PreparedGuardChat {
        let resolvedOverride: URL?
        if let explicit = endpointOverride {
            resolvedOverride = explicit
        } else if let rawURL = request.endpointURL?
            .trimmingCharacters(in: .whitespacesAndNewlines),
                  !rawURL.isEmpty {
            guard let parsed = URL(string: rawURL), parsed.scheme != nil, parsed.host != nil else {
                throw GuardError.invalidEndpoint("Malformed endpointURL '\(rawURL)'")
            }
            resolvedOverride = parsed
        } else {
            resolvedOverride = nil
        }

        let profile = ProviderProfile.resolve(
            for: request.provider,
            endpointOverride: resolvedOverride
        )
        try policy.validateEgress(for: profile)
        let (scrubbed, summary) = try scrubber.scrub(request, policy: policy)
        return PreparedGuardChat(profile: profile, request: scrubbed, summary: summary)
    }

    /// Scrub arbitrary text via the same zero-trust scrubber pipeline.
    public static func scrubText(
        _ text: String,
        policy: GuardPolicy = .default
    ) throws -> ScrubOutcome {
        try scrubber.scrub(text, policy: policy)
    }
}

/// Refuses HTTP redirects so injected cloud credentials (`Authorization`,
/// `x-api-key`, `X-Amz-Security-Token`) can never be forwarded to a redirect target.
private final class GuardRedirectBlockingDelegate: NSObject, URLSessionTaskDelegate, Sendable {
    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse,
        newRequest request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        completionHandler(nil)
    }
}

/// Synchronized stdin pipe writer preventing concurrent write/close races.
private final class LockedStdinWriter: @unchecked Sendable {
    private let lock = NSLock()
    private let handle: FileHandle
    private var isClosed = false

    init(handle: FileHandle) {
        self.handle = handle
    }

    func write(_ data: Data) throws {
        lock.lock()
        defer { lock.unlock() }
        guard !isClosed else { return }
        try handle.write(contentsOf: data)
    }

    func writeBestEffort(_ data: Data) {
        lock.lock()
        defer { lock.unlock() }
        guard !isClosed else { return }
        try? handle.write(contentsOf: data)
    }

    func close() {
        lock.lock()
        defer { lock.unlock() }
        guard !isClosed else { return }
        isClosed = true
        try? handle.close()
    }
}

/// Unified zero-trust provider harmonizer normalizing Anthropic, OpenAI,
/// AWS Bedrock, Cerebras, OpenRouter, and local MLX / OpenAI-compatible
/// endpoints under one `GuardChatRequest` / `GuardStreamEvent` contract.
public actor ProviderHarmonizer {
    private let policy: GuardPolicy
    private let credentialProvider: (any GuardCredentialProvider)?
    private let localMLXExecutor: (any LocalMLXExecutor)?
    private let profileOverrides: [GuardProviderID: URL]
    private let bridgeConfiguration: GuardBridgeConfiguration?
    private let session: URLSession
    private let redirectDelegate = GuardRedirectBlockingDelegate()

    public init(
        policy: GuardPolicy = .default,
        credentialProvider: (any GuardCredentialProvider)? = nil,
        localMLXExecutor: (any LocalMLXExecutor)? = nil,
        profileOverrides: [GuardProviderID: URL] = [:],
        bridgeConfiguration: GuardBridgeConfiguration? = nil,
        session: URLSession? = nil
    ) {
        self.policy = policy
        self.credentialProvider = credentialProvider
        self.localMLXExecutor = localMLXExecutor
        self.profileOverrides = profileOverrides
        self.bridgeConfiguration = bridgeConfiguration
        if let session {
            self.session = session
        } else {
            let config = URLSessionConfiguration.ephemeral
            config.timeoutIntervalForRequest = 60
            config.timeoutIntervalForResource = 300
            self.session = URLSession(configuration: config)
        }
    }

    /// Current guard policy status summary.
    public func status() -> GuardStatusResponse {
        GuardStatusResponse(
            approvedCloudProviders: Array(policy.approvedCloudProviders)
                .sorted { $0.rawValue < $1.rawValue },
            cloudEgressEnabled: policy.cloudEgressEnabled,
            maxInputBytes: policy.maxInputBytes,
            maxPasses: policy.maxPasses,
            localScrubbingEnforced: true
        )
    }

    /// Execute a single non-streaming harmonized completion.
    public func complete(_ request: GuardChatRequest) async throws -> GuardChatResponse {
        let start = ContinuousClock.now
        let prepared = try YoozGuardMiddleware.prepareChatRequest(
            request,
            policy: policy,
            endpointOverride: profileOverrides[request.provider]
        )
        let profile = prepared.profile
        let scrubbed = prepared.request
        let summary = prepared.summary

        try Task.checkCancellation()

        // Local MLX in-process path when no loopback OpenAI-compatible override is supplied.
        if profile.provider == .localMLX && profile.wireFormat == .localMLX {
            guard let executor = localMLXExecutor else {
                throw GuardError.upstreamFailed(
                    provider: .localMLX,
                    statusCode: 503,
                    message: "Local MLX executor is not configured"
                )
            }
            let (systemPrompt, userPrompt) = Self.flattenMessagesForLocalMLX(scrubbed.messages)
            let text = try await executor.generate(
                prompt: userPrompt,
                systemPrompt: systemPrompt,
                model: scrubbed.model,
                workloadClass: scrubbed.workloadClass
            )
            let elapsed = start.duration(to: .now)
            let elapsedMs = Int(elapsed.components.seconds * 1_000)
                + Int(elapsed.components.attoseconds / 1_000_000_000_000_000)
            return GuardChatResponse(
                provider: .localMLX,
                model: scrubbed.model,
                text: text,
                finishReason: .stop,
                usage: nil,
                redaction: summary,
                processingTimeMs: elapsedMs
            )
        }

        // Credentials fetched and validated strictly AFTER egress approval + scrubbing succeed.
        let credentials = await resolveCredentials(for: profile.provider)
        try policy.validateCredentials(credentials, for: profile.provider)

        if let bridgeConfiguration {
            let invocation = BridgeInvocation(
                config: bridgeConfiguration,
                profile: profile,
                request: scrubbed,
                credentials: credentials,
                summary: summary
            )
            return try await completeViaBridge(invocation, start: start)
        }

        let urlRequest = try buildHTTPRequest(
            profile: profile,
            request: scrubbed,
            credentials: credentials,
            stream: false
        )
        let (data, response) = try await session.data(
            for: urlRequest,
            delegate: redirectDelegate
        )
        guard let http = response as? HTTPURLResponse else {
            throw GuardError.upstreamFailed(
                provider: profile.provider,
                statusCode: nil,
                message: "Non-HTTP response received"
            )
        }
        guard (200..<300).contains(http.statusCode) else {
            let bodyPreview = String(data: data.prefix(512), encoding: .utf8) ?? ""
            throw GuardError.upstreamFailed(
                provider: profile.provider,
                statusCode: http.statusCode,
                message: bodyPreview
            )
        }

        let parsed = try Self.parseNonStreamingResponse(
            data: data,
            wireFormat: profile.wireFormat,
            provider: profile.provider
        )
        let elapsed = start.duration(to: .now)
        let elapsedMs = Int(elapsed.components.seconds * 1_000)
            + Int(elapsed.components.attoseconds / 1_000_000_000_000_000)
        return GuardChatResponse(
            provider: profile.provider,
            model: scrubbed.model,
            text: parsed.text,
            finishReason: parsed.finishReason,
            usage: parsed.usage,
            redaction: summary,
            processingTimeMs: elapsedMs
        )
    }

    /// Execute a harmonized streaming completion with cooperative cancellation.
    public nonisolated func stream(
        _ request: GuardChatRequest
    ) -> AsyncThrowingStream<GuardStreamEvent, Error> {
        AsyncThrowingStream { continuation in
            let worker = Task {
                do {
                    try await self.runStream(request: request, continuation: continuation)
                } catch is CancellationError {
                    continuation.yield(GuardStreamEvent(kind: .done, finishReason: .cancelled))
                    continuation.finish()
                } catch let error as GuardError {
                    if case .secretBlocked = error {
                        continuation.yield(GuardStreamEvent(
                            kind: .done,
                            finishReason: .blocked,
                            errorCode: error.wireCode,
                            errorMessage: error.localizedDescription
                        ))
                    }
                    continuation.finish(throwing: error)
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { @Sendable _ in
                worker.cancel()
            }
        }
    }

    private func runStream(
        request: GuardChatRequest,
        continuation: AsyncThrowingStream<GuardStreamEvent, Error>.Continuation
    ) async throws {
        let prepared = try YoozGuardMiddleware.prepareChatRequest(
            request,
            policy: policy,
            endpointOverride: profileOverrides[request.provider]
        )
        let profile = prepared.profile
        let scrubbed = prepared.request
        let summary = prepared.summary

        try Task.checkCancellation()

        if profile.provider == .localMLX && profile.wireFormat == .localMLX {
            guard let executor = localMLXExecutor else {
                throw GuardError.upstreamFailed(
                    provider: .localMLX,
                    statusCode: 503,
                    message: "Local MLX executor is not configured"
                )
            }
            let (systemPrompt, userPrompt) = Self.flattenMessagesForLocalMLX(scrubbed.messages)
            let text = try await executor.generate(
                prompt: userPrompt,
                systemPrompt: systemPrompt,
                model: scrubbed.model,
                workloadClass: scrubbed.workloadClass
            )
            try Task.checkCancellation()
            if !text.isEmpty {
                continuation.yield(GuardStreamEvent(kind: .delta, delta: text))
            }
            continuation.yield(GuardStreamEvent(
                kind: .done,
                finishReason: .stop,
                redaction: summary
            ))
            continuation.finish()
            return
        }

        let credentials = await resolveCredentials(for: profile.provider)
        try policy.validateCredentials(credentials, for: profile.provider)

        if let bridgeConfiguration {
            let invocation = BridgeInvocation(
                config: bridgeConfiguration,
                profile: profile,
                request: scrubbed,
                credentials: credentials,
                summary: summary
            )
            try await streamViaBridge(invocation, continuation: continuation)
            return
        }

        let urlRequest = try buildHTTPRequest(
            profile: profile,
            request: scrubbed,
            credentials: credentials,
            stream: true
        )
        let (bytes, response) = try await session.bytes(
            for: urlRequest,
            delegate: redirectDelegate
        )
        guard let http = response as? HTTPURLResponse else {
            throw GuardError.upstreamFailed(
                provider: profile.provider,
                statusCode: nil,
                message: "Non-HTTP stream response received"
            )
        }
        guard (200..<300).contains(http.statusCode) else {
            var errorBody = Data()
            for try await byte in bytes {
                errorBody.append(byte)
                if errorBody.count >= 512 { break }
            }
            let message = String(data: errorBody, encoding: .utf8) ?? ""
            throw GuardError.upstreamFailed(
                provider: profile.provider,
                statusCode: http.statusCode,
                message: message
            )
        }

        var finalFinishReason: GuardFinishReason = .stop
        var finalUsage: GuardTokenUsage?
        var sawTerminalSignal = false

        for try await line in bytes.lines {
            try Task.checkCancellation()
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty || trimmed.hasPrefix(":") || trimmed.hasPrefix("event:") {
                continue
            }
            let payloadStr: String
            if trimmed.hasPrefix("data:") {
                payloadStr = String(trimmed.dropFirst(5)).trimmingCharacters(in: .whitespaces)
            } else {
                payloadStr = trimmed
            }
            if payloadStr == "[DONE]" {
                sawTerminalSignal = true
                break
            }
            guard let payloadData = payloadStr.data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: payloadData) as? [String: Any]
            else {
                throw GuardError.upstreamFailed(
                    provider: profile.provider,
                    statusCode: http.statusCode,
                    message: "Malformed SSE JSON frame from upstream"
                )
            }

            if let errMsg = Self.extractStreamError(from: obj) {
                throw GuardError.upstreamFailed(
                    provider: profile.provider,
                    statusCode: http.statusCode,
                    message: errMsg
                )
            }

            let parsed = Self.parseStreamChunk(obj, wireFormat: profile.wireFormat)
            if let delta = parsed.delta, !delta.isEmpty {
                continuation.yield(GuardStreamEvent(kind: .delta, delta: delta))
            }
            if let usage = parsed.usage {
                finalUsage = usage
                continuation.yield(GuardStreamEvent(kind: .usage, usage: usage))
            }
            if let reason = parsed.finishReason {
                finalFinishReason = reason
                sawTerminalSignal = true
            }
            if parsed.isStopFrame {
                sawTerminalSignal = true
            }
        }

        try Task.checkCancellation()
        guard sawTerminalSignal else {
            throw GuardError.upstreamFailed(
                provider: profile.provider,
                statusCode: http.statusCode,
                message: "Upstream stream closed prematurely before completion signal"
            )
        }
        continuation.yield(GuardStreamEvent(
            kind: .done,
            finishReason: finalFinishReason,
            usage: finalUsage,
            redaction: summary
        ))
        continuation.finish()
    }

    // MARK: - Credentials & HTTP Request Building

    private func resolveCredentials(for provider: GuardProviderID) async -> ProviderCredentials? {
        guard provider.isCloud else { return nil }
        return await credentialProvider?.credentials(for: provider)
    }

    private func buildHTTPRequest(
        profile: ProviderProfile,
        request: GuardChatRequest,
        credentials: ProviderCredentials?,
        stream: Bool
    ) throws -> URLRequest {
        let endpoint = try profile.endpointURL(for: request.model, stream: stream)
        var urlRequest = URLRequest(url: endpoint)
        urlRequest.httpMethod = "POST"
        urlRequest.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if stream {
            urlRequest.setValue("text/event-stream", forHTTPHeaderField: "Accept")
        }

        let bodyObject = Self.buildWireBody(
            wireFormat: profile.wireFormat,
            request: request,
            stream: stream
        )
        let bodyData = try JSONSerialization.data(withJSONObject: bodyObject, options: [])
        urlRequest.httpBody = bodyData

        // Inject credentials strictly on the approved target profile.
        if profile.provider.isCloud {
            guard let credentials, credentials.hasRequiredAuth(for: profile.provider) else {
                throw GuardError.missingCredentials(profile.provider)
            }
            switch profile.provider {
            case .anthropic:
                if let key = credentials.apiKey, !key.isEmpty {
                    urlRequest.setValue(key, forHTTPHeaderField: "x-api-key")
                }
                urlRequest.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
            case .openai, .cerebras, .openrouter:
                if let key = credentials.apiKey, !key.isEmpty {
                    urlRequest.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
                }
                if profile.provider == .openrouter {
                    urlRequest.setValue("YoozEngine", forHTTPHeaderField: "X-Title")
                }
            case .awsBedrock:
                if let key = credentials.apiKey, !key.isEmpty {
                    urlRequest.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
                } else {
                    try Self.applyAWSSigV4(
                        to: &urlRequest,
                        body: bodyData,
                        credentials: credentials
                    )
                }
            case .localMLX:
                break
            }
        }

        return urlRequest
    }

    /// Sign an AWS Bedrock Runtime request using AWS Signature Version 4
    /// (`AWS4-HMAC-SHA256`) with `CryptoKit`.
    static func applyAWSSigV4(
        to request: inout URLRequest,
        body: Data,
        credentials: ProviderCredentials,
        now: Date = Date()
    ) throws {
        guard let accessKey = credentials.awsAccessKeyId, !accessKey.isEmpty,
              let secretKey = credentials.awsSecretAccessKey, !secretKey.isEmpty,
              let url = request.url,
              let host = url.host
        else {
            throw GuardError.missingCredentials(.awsBedrock)
        }

        let region = (credentials.awsRegion?.isEmpty == false)
            ? credentials.awsRegion!
            : "us-east-1"
        let service = "bedrock"

        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyyMMdd'T'HHmmss'Z'"
        let amzDate = formatter.string(from: now)
        let dateStamp = String(amzDate.prefix(8))

        let payloadHash = sha256Hex(body)
        let hostHeader = url.port.map { "\(host):\($0)" } ?? host

        request.setValue(hostHeader, forHTTPHeaderField: "Host")
        request.setValue(amzDate, forHTTPHeaderField: "X-Amz-Date")
        request.setValue(payloadHash, forHTTPHeaderField: "X-Amz-Content-Sha256")
        var signedPairs: [(String, String)] = [
            ("host", hostHeader),
            ("x-amz-content-sha256", payloadHash),
            ("x-amz-date", amzDate),
        ]
        if let token = credentials.awsSessionToken, !token.isEmpty {
            request.setValue(token, forHTTPHeaderField: "X-Amz-Security-Token")
            signedPairs.append(("x-amz-security-token", token))
        }
        signedPairs.sort { $0.0 < $1.0 }

        let canonicalHeaders = signedPairs
            .map { "\($0.0):\($0.1.trimmingCharacters(in: .whitespaces))\n" }
            .joined()
        let signedHeaders = signedPairs.map(\.0).joined(separator: ";")

        let components = URLComponents(url: url, resolvingAgainstBaseURL: true)
        let rawPath = components?.percentEncodedPath ?? "/"
        let canonicalURI = rawPath.isEmpty ? "/" : rawPath
        let canonicalQuery = components?.percentEncodedQuery ?? ""

        let canonicalRequest = [
            request.httpMethod ?? "POST",
            canonicalURI,
            canonicalQuery,
            canonicalHeaders,
            signedHeaders,
            payloadHash,
        ].joined(separator: "\n")

        let credentialScope = "\(dateStamp)/\(region)/\(service)/aws4_request"
        let stringToSign = [
            "AWS4-HMAC-SHA256",
            amzDate,
            credentialScope,
            sha256Hex(Data(canonicalRequest.utf8)),
        ].joined(separator: "\n")

        let kDate = hmacSHA256(key: Data("AWS4\(secretKey)".utf8), message: Data(dateStamp.utf8))
        let kRegion = hmacSHA256(key: kDate, message: Data(region.utf8))
        let kService = hmacSHA256(key: kRegion, message: Data(service.utf8))
        let kSigning = hmacSHA256(key: kService, message: Data("aws4_request".utf8))
        let signature = hmacSHA256(key: kSigning, message: Data(stringToSign.utf8))
            .map { String(format: "%02x", $0) }
            .joined()

        let authHeader = "AWS4-HMAC-SHA256 Credential=\(accessKey)/\(credentialScope), "
            + "SignedHeaders=\(signedHeaders), Signature=\(signature)"
        request.setValue(authHeader, forHTTPHeaderField: "Authorization")
    }

    private static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    private static func hmacSHA256(key: Data, message: Data) -> Data {
        let code = HMAC<SHA256>.authenticationCode(
            for: message,
            using: SymmetricKey(data: key)
        )
        return Data(code)
    }

    static func buildWireBody(
        wireFormat: ProviderWireFormat,
        request: GuardChatRequest,
        stream: Bool
    ) -> [String: Any] {
        switch wireFormat {
        case .anthropicMessages:
            let systemText = request.messages
                .filter { $0.role == .system }
                .map(\.content)
                .joined(separator: "\n\n")
            let messages: [[String: Any]] = request.messages
                .filter { $0.role != .system }
                .map { msg in
                    let mappedRole = msg.role == .assistant ? "assistant" : "user"
                    return ["role": mappedRole, "content": msg.content]
                }
            var body: [String: Any] = [
                "model": request.model,
                "max_tokens": request.maxTokens ?? 1024,
                "messages": messages,
                "stream": stream,
            ]
            if !systemText.isEmpty {
                body["system"] = systemText
            }
            if let temperature = request.temperature {
                body["temperature"] = temperature
            }
            return body

        case .openAIChat, .localMLX:
            let messages: [[String: Any]] = request.messages.map { msg in
                var entry: [String: Any] = [
                    "role": msg.role.rawValue,
                    "content": msg.content,
                ]
                if let name = msg.name { entry["name"] = name }
                if let toolCallId = msg.toolCallId { entry["tool_call_id"] = toolCallId }
                return entry
            }
            var body: [String: Any] = [
                "model": request.model,
                "messages": messages,
                "stream": stream,
            ]
            if let temperature = request.temperature {
                body["temperature"] = temperature
            }
            if let maxTokens = request.maxTokens {
                body["max_tokens"] = maxTokens
            }
            return body

        case .bedrockConverse:
            let systemBlocks: [[String: String]] = request.messages
                .filter { $0.role == .system }
                .map { ["text": $0.content] }
            let messages: [[String: Any]] = request.messages
                .filter { $0.role != .system }
                .map { msg in
                    let mappedRole = msg.role == .assistant ? "assistant" : "user"
                    return [
                        "role": mappedRole,
                        "content": [["text": msg.content]],
                    ]
                }
            var body: [String: Any] = ["messages": messages]
            if !systemBlocks.isEmpty {
                body["system"] = systemBlocks
            }
            var inferenceConfig: [String: Any] = [:]
            if let temperature = request.temperature {
                inferenceConfig["temperature"] = temperature
            }
            if let maxTokens = request.maxTokens {
                inferenceConfig["maxTokens"] = maxTokens
            }
            if !inferenceConfig.isEmpty {
                body["inferenceConfig"] = inferenceConfig
            }
            return body
        }
    }

    // MARK: - Response Parsing

    private struct ParsedResponse {
        let text: String
        let finishReason: GuardFinishReason
        let usage: GuardTokenUsage?
    }

    private struct ParsedStreamChunk {
        let delta: String?
        let finishReason: GuardFinishReason?
        let usage: GuardTokenUsage?
        let isStopFrame: Bool
    }

    private struct BridgeInvocation: Sendable {
        let config: GuardBridgeConfiguration
        let profile: ProviderProfile
        let request: GuardChatRequest
        let credentials: ProviderCredentials?
        let summary: GuardRedactionSummary
    }

    private static func extractStreamError(from json: [String: Any]) -> String? {
        if let type = json["type"] as? String, type == "error" {
            if let err = json["error"] as? [String: Any],
               let msg = err["message"] as? String {
                return msg
            }
            if let msg = json["message"] as? String {
                return msg
            }
            return "Upstream reported SSE error event"
        }
        if let err = json["error"] as? [String: Any] {
            return err["message"] as? String ?? "Upstream reported error payload"
        }
        if let errStr = json["error"] as? String, !errStr.isEmpty {
            return errStr
        }
        return nil
    }

    private static func parseNonStreamingResponse(
        data: Data,
        wireFormat: ProviderWireFormat,
        provider: GuardProviderID
    ) throws -> ParsedResponse {
        guard let json = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw GuardError.upstreamFailed(
                provider: provider,
                statusCode: nil,
                message: "Expected JSON object response"
            )
        }

        switch wireFormat {
        case .anthropicMessages:
            var text = ""
            if let content = json["content"] as? [[String: Any]] {
                text = content.compactMap { $0["text"] as? String }.joined()
            }
            let stopReason = json["stop_reason"] as? String
            let finish = mapFinishReason(stopReason)
            var usage: GuardTokenUsage?
            if let u = json["usage"] as? [String: Any] {
                let prompt = u["input_tokens"] as? Int ?? 0
                let completion = u["output_tokens"] as? Int ?? 0
                usage = GuardTokenUsage(
                    promptTokens: prompt,
                    completionTokens: completion,
                    totalTokens: prompt + completion
                )
            }
            return ParsedResponse(text: text, finishReason: finish, usage: usage)

        case .bedrockConverse:
            var text = ""
            if let output = json["output"] as? [String: Any],
               let message = output["message"] as? [String: Any],
               let content = message["content"] as? [[String: Any]] {
                text = content.compactMap { $0["text"] as? String }.joined()
            }
            let stopReason = json["stopReason"] as? String
            let finish = mapFinishReason(stopReason)
            var usage: GuardTokenUsage?
            if let u = json["usage"] as? [String: Any] {
                let prompt = u["inputTokens"] as? Int ?? 0
                let completion = u["outputTokens"] as? Int ?? 0
                let total = u["totalTokens"] as? Int ?? (prompt + completion)
                usage = GuardTokenUsage(
                    promptTokens: prompt,
                    completionTokens: completion,
                    totalTokens: total
                )
            }
            return ParsedResponse(text: text, finishReason: finish, usage: usage)

        case .openAIChat, .localMLX:
            var text = ""
            var finishReason: GuardFinishReason = .stop
            if let choices = json["choices"] as? [[String: Any]], let first = choices.first {
                if let message = first["message"] as? [String: Any],
                   let content = message["content"] as? String {
                    text = content
                }
                finishReason = mapFinishReason(first["finish_reason"] as? String)
            } else if let directText = json["text"] as? String {
                text = directText
            }
            var usage: GuardTokenUsage?
            if let u = json["usage"] as? [String: Any] {
                let prompt = u["prompt_tokens"] as? Int ?? 0
                let completion = u["completion_tokens"] as? Int ?? 0
                let total = u["total_tokens"] as? Int ?? (prompt + completion)
                usage = GuardTokenUsage(
                    promptTokens: prompt,
                    completionTokens: completion,
                    totalTokens: total
                )
            }
            return ParsedResponse(text: text, finishReason: finishReason, usage: usage)
        }
    }

    private static func parseStreamChunk(
        _ json: [String: Any],
        wireFormat: ProviderWireFormat
    ) -> ParsedStreamChunk {
        switch wireFormat {
        case .anthropicMessages:
            let type = json["type"] as? String
            if type == "content_block_delta",
               let deltaObj = json["delta"] as? [String: Any],
               let text = deltaObj["text"] as? String {
                return ParsedStreamChunk(delta: text, finishReason: nil, usage: nil, isStopFrame: false)
            }
            if type == "message_delta" {
                let reason = (json["delta"] as? [String: Any])?["stop_reason"] as? String
                var usage: GuardTokenUsage?
                if let u = json["usage"] as? [String: Any] {
                    let completion = u["output_tokens"] as? Int ?? 0
                    let prompt = u["input_tokens"] as? Int ?? 0
                    usage = GuardTokenUsage(
                        promptTokens: prompt,
                        completionTokens: completion,
                        totalTokens: prompt + completion
                    )
                }
                return ParsedStreamChunk(
                    delta: nil,
                    finishReason: reason.map(mapFinishReason),
                    usage: usage,
                    isStopFrame: reason != nil
                )
            }
            if type == "message_stop" {
                return ParsedStreamChunk(delta: nil, finishReason: nil, usage: nil, isStopFrame: true)
            }
            return ParsedStreamChunk(delta: nil, finishReason: nil, usage: nil, isStopFrame: false)

        case .bedrockConverse:
            if let deltaObj = json["contentBlockDelta"] as? [String: Any],
               let delta = deltaObj["delta"] as? [String: Any],
               let text = delta["text"] as? String {
                return ParsedStreamChunk(delta: text, finishReason: nil, usage: nil, isStopFrame: false)
            }
            if let stopObj = json["messageStop"] as? [String: Any],
               let reason = stopObj["stopReason"] as? String {
                return ParsedStreamChunk(
                    delta: nil,
                    finishReason: mapFinishReason(reason),
                    usage: nil,
                    isStopFrame: true
                )
            }
            if let meta = json["metadata"] as? [String: Any],
               let u = meta["usage"] as? [String: Any] {
                let prompt = u["inputTokens"] as? Int ?? 0
                let completion = u["outputTokens"] as? Int ?? 0
                let total = u["totalTokens"] as? Int ?? (prompt + completion)
                return ParsedStreamChunk(
                    delta: nil,
                    finishReason: nil,
                    usage: GuardTokenUsage(
                        promptTokens: prompt,
                        completionTokens: completion,
                        totalTokens: total
                    ),
                    isStopFrame: false
                )
            }
            return ParsedStreamChunk(delta: nil, finishReason: nil, usage: nil, isStopFrame: false)

        case .openAIChat, .localMLX:
            var deltaText: String?
            var reason: GuardFinishReason?
            if let choices = json["choices"] as? [[String: Any]], let first = choices.first {
                if let deltaObj = first["delta"] as? [String: Any] {
                    deltaText = deltaObj["content"] as? String
                }
                if let rawReason = first["finish_reason"] as? String {
                    reason = mapFinishReason(rawReason)
                }
            }
            var usage: GuardTokenUsage?
            if let u = json["usage"] as? [String: Any] {
                let prompt = u["prompt_tokens"] as? Int ?? 0
                let completion = u["completion_tokens"] as? Int ?? 0
                let total = u["total_tokens"] as? Int ?? (prompt + completion)
                usage = GuardTokenUsage(
                    promptTokens: prompt,
                    completionTokens: completion,
                    totalTokens: total
                )
            }
            return ParsedStreamChunk(
                delta: deltaText,
                finishReason: reason,
                usage: usage,
                isStopFrame: reason != nil
            )
        }
    }

    static func mapFinishReason(_ raw: String?) -> GuardFinishReason {
        switch raw?.lowercased() {
        case "length", "max_tokens":
            return .length
        case "cancelled", "canceled":
            return .cancelled
        case "blocked", "content_filter":
            return .blocked
        default:
            return .stop
        }
    }

    private static func flattenMessagesForLocalMLX(
        _ messages: [GuardChatMessage]
    ) -> (systemPrompt: String, prompt: String) {
        let systemParts = messages.filter { $0.role == .system }.map(\.content)
        let nonSystem = messages.filter { $0.role != .system }
        let conversationParts = nonSystem.map { msg in
            if nonSystem.count == 1 && msg.role == .user {
                return msg.content
            }
            return "\(msg.role.rawValue): \(msg.content)"
        }
        return (
            systemParts.joined(separator: "\n\n"),
            conversationParts.joined(separator: "\n")
        )
    }

    // MARK: - Isolated Python Bridge (`python -I -S`)

    private func completeViaBridge(
        _ invocation: BridgeInvocation,
        start: ContinuousClock.Instant
    ) async throws -> GuardChatResponse {
        var collected = ""
        var finishReason: GuardFinishReason = .stop
        var usage: GuardTokenUsage?

        let bridgeStream = AsyncThrowingStream<GuardStreamEvent, Error> { continuation in
            let task = Task {
                do {
                    try await self.streamViaBridge(invocation, continuation: continuation)
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { @Sendable _ in task.cancel() }
        }

        for try await event in bridgeStream {
            switch event.kind {
            case .delta:
                if let delta = event.delta { collected += delta }
            case .usage:
                usage = event.usage
            case .done:
                if let reason = event.finishReason { finishReason = reason }
            case .error:
                throw GuardError.bridgeFailed(event.errorMessage ?? "Bridge error")
            }
        }

        let elapsed = start.duration(to: .now)
        let elapsedMs = Int(elapsed.components.seconds * 1_000)
            + Int(elapsed.components.attoseconds / 1_000_000_000_000_000)
        return GuardChatResponse(
            provider: invocation.profile.provider,
            model: invocation.request.model,
            text: collected,
            finishReason: finishReason,
            usage: usage,
            redaction: invocation.summary,
            processingTimeMs: elapsedMs
        )
    }

    private func streamViaBridge(
        _ invocation: BridgeInvocation,
        continuation: AsyncThrowingStream<GuardStreamEvent, Error>.Continuation
    ) async throws {
        let config = invocation.config
        let profile = invocation.profile
        let request = invocation.request
        let credentials = invocation.credentials
        let summary = invocation.summary

        // Isolated ephemeral HOME/TMPDIR prevents the Python worker from
        // reading user-level dot-config files or ambient credential stores.
        let tempHome = FileManager.default.temporaryDirectory
            .appendingPathComponent("yooz-guard-bridge-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempHome, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempHome) }

        let process = Process()
        process.executableURL = config.pythonExecutable
        var args = ["-I", "-S", config.bridgeScriptURL.path]
        if let sitePackages = config.sitePackagesURL {
            args += ["--site-packages", sitePackages.path]
        }
        process.arguments = args
        // Minimal scrubbed environment: zero ambient provider keys, proxy vars,
        // or Keychain hints; Python runs with `-I -S` (no site.py / no .pth).
        process.environment = [
            "PATH": "/usr/bin:/bin",
            "HOME": tempHome.path,
            "TMPDIR": tempHome.path,
            "LC_ALL": "C.UTF-8",
            "PYTHONDONTWRITEBYTECODE": "1",
        ]

        let stdinPipe = Pipe()
        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        process.standardInput = stdinPipe
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe

        let stdinWriter = LockedStdinWriter(handle: stdinPipe.fileHandleForWriting)

        // Drain stderr asynchronously so the child never deadlocks on a full pipe.
        let stderrTask = Task.detached(priority: .utility) { () -> String in
            let data = stderrPipe.fileHandleForReading.readDataToEndOfFile()
            return String(data: data.prefix(8192), encoding: .utf8) ?? ""
        }

        try process.run()

        let requestId = request.requestId ?? UUID().uuidString
        var payload: [String: Any] = [
            "type": "chat",
            "request_id": requestId,
            "provider": profile.provider.rawValue,
            "wire_format": profile.wireFormat.rawValue,
            "model": request.model,
            "litellm_model": profile.litellmModelName(for: request.model),
            "api_base": profile.baseURL.absoluteString,
            "endpoint_url": try profile.endpointURL(for: request.model, stream: true).absoluteString,
            "use_litellm": config.sitePackagesURL != nil,
            "stream": true,
            "messages": request.messages.map { msg in
                var entry: [String: Any] = [
                    "role": msg.role.rawValue,
                    "content": msg.content,
                ]
                if let name = msg.name { entry["name"] = name }
                if let toolCallId = msg.toolCallId { entry["tool_call_id"] = toolCallId }
                return entry
            },
        ]
        if let temperature = request.temperature { payload["temperature"] = temperature }
        if let maxTokens = request.maxTokens { payload["max_tokens"] = maxTokens }
        if let credentials {
            var credDict: [String: String] = [:]
            if let key = credentials.apiKey { credDict["api_key"] = key }
            if let ak = credentials.awsAccessKeyId { credDict["aws_access_key_id"] = ak }
            if let sk = credentials.awsSecretAccessKey { credDict["aws_secret_access_key"] = sk }
            if let st = credentials.awsSessionToken { credDict["aws_session_token"] = st }
            if let region = credentials.awsRegion { credDict["aws_region"] = region }
            payload["credentials"] = credDict
        }

        let requestLine = try JSONSerialization.data(withJSONObject: payload) + Data("\n".utf8)
        try stdinWriter.write(requestLine)

        let cancelPayload = (try? JSONSerialization.data(
            withJSONObject: ["type": "cancel", "request_id": requestId]
        )).map { $0 + Data("\n".utf8) }

        var sawDone = false
        try await withTaskCancellationHandler {
            for try await line in stdoutPipe.fileHandleForReading.bytes.lines {
                try Task.checkCancellation()
                guard let lineData = line.data(using: .utf8),
                      let obj = try? JSONSerialization.jsonObject(with: lineData) as? [String: Any],
                      let type = obj["type"] as? String
                else { continue }

                switch type {
                case "delta":
                    if let delta = obj["delta"] as? String, !delta.isEmpty {
                        continuation.yield(GuardStreamEvent(kind: .delta, delta: delta))
                    }
                case "usage":
                    let prompt = obj["prompt_tokens"] as? Int ?? 0
                    let completion = obj["completion_tokens"] as? Int ?? 0
                    let total = obj["total_tokens"] as? Int ?? (prompt + completion)
                    continuation.yield(GuardStreamEvent(
                        kind: .usage,
                        usage: GuardTokenUsage(
                            promptTokens: prompt,
                            completionTokens: completion,
                            totalTokens: total
                        )
                    ))
                case "done":
                    sawDone = true
                    let reason = Self.mapFinishReason(obj["finish_reason"] as? String)
                    continuation.yield(GuardStreamEvent(
                        kind: .done,
                        finishReason: reason,
                        redaction: summary
                    ))
                    let shutdown = Data("{\"type\":\"shutdown\"}\n".utf8)
                    stdinWriter.writeBestEffort(shutdown)
                    stdinWriter.close()
                case "error":
                    let msg = obj["message"] as? String ?? "Unknown bridge error"
                    stdinWriter.close()
                    throw GuardError.bridgeFailed(msg)
                default:
                    continue
                }
            }
        } onCancel: {
            if let cancelPayload {
                stdinWriter.writeBestEffort(cancelPayload)
            }
            stdinWriter.close()
            if process.isRunning {
                process.terminate()
            }
        }

        stdinWriter.close()
        let exitCode = await Self.awaitExitStatus(of: process)
        let stderrText = await stderrTask.value.trimmingCharacters(in: .whitespacesAndNewlines)

        if Task.isCancelled {
            throw CancellationError()
        }
        guard sawDone else {
            let detail = stderrText.isEmpty ? "exit \(exitCode)" : "exit \(exitCode): \(stderrText)"
            throw GuardError.bridgeFailed("Bridge ended prematurely before done (\(detail))")
        }
        if exitCode != 0 {
            let detail = stderrText.isEmpty ? "exit \(exitCode)" : "exit \(exitCode): \(stderrText)"
            throw GuardError.bridgeFailed("Bridge exited non-zero (\(detail))")
        }
        continuation.finish()
    }

    private static func awaitExitStatus(of process: Process) async -> Int32 {
        await Task.detached(priority: .utility) {
            process.waitUntilExit()
            return process.terminationStatus
        }.value
    }
}
