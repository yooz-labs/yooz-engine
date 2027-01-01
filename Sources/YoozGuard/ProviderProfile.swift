// ProviderProfile.swift
// YoozGuard
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import YoozEngineWire

/// Native wire dialect spoken by a provider backend.
public enum ProviderWireFormat: String, Sendable, Equatable {
    case anthropicMessages
    case openAIChat
    case bedrockConverse
    case localMLX
}

/// Ephemeral credentials injected strictly on an approved target profile after
/// `SecretScrubber` clears the outbound payload.
///
/// Intentionally non-Codable and redacted in `CustomStringConvertible` so
/// credentials cannot leak into logs or serialized wire payloads.
public struct ProviderCredentials: Sendable, CustomStringConvertible, CustomDebugStringConvertible {
    public let apiKey: String?
    public let awsAccessKeyId: String?
    public let awsSecretAccessKey: String?
    public let awsSessionToken: String?
    public let awsRegion: String?

    public init(
        apiKey: String? = nil,
        awsAccessKeyId: String? = nil,
        awsSecretAccessKey: String? = nil,
        awsSessionToken: String? = nil,
        awsRegion: String? = nil
    ) {
        self.apiKey = apiKey
        self.awsAccessKeyId = awsAccessKeyId
        self.awsSecretAccessKey = awsSecretAccessKey
        self.awsSessionToken = awsSessionToken
        self.awsRegion = awsRegion
    }

    public var hasRequiredAuthForCloud: Bool {
        if let apiKey, !apiKey.isEmpty { return true }
        if let ak = awsAccessKeyId, !ak.isEmpty,
           let sk = awsSecretAccessKey, !sk.isEmpty {
            return true
        }
        return false
    }

    /// Provider-specific credential completeness check.
    public func hasRequiredAuth(for provider: GuardProviderID) -> Bool {
        switch provider {
        case .localMLX:
            return true
        case .awsBedrock:
            return hasRequiredAuthForCloud
        case .anthropic, .openai, .cerebras, .openrouter:
            if let apiKey, !apiKey.isEmpty { return true }
            return false
        }
    }

    public var description: String { "ProviderCredentials(<redacted>)" }
    public var debugDescription: String { "ProviderCredentials(<redacted>)" }
}

/// Resolved endpoint and wire configuration for one of the 6 supported providers.
public struct ProviderProfile: Sendable, Equatable {
    public let provider: GuardProviderID
    public let wireFormat: ProviderWireFormat
    public let baseURL: URL
    public let customEndpointURL: URL?
    public let litellmPrefix: String

    public init(
        provider: GuardProviderID,
        wireFormat: ProviderWireFormat,
        baseURL: URL,
        customEndpointURL: URL? = nil,
        litellmPrefix: String
    ) {
        self.provider = provider
        self.wireFormat = wireFormat
        self.baseURL = baseURL
        self.customEndpointURL = customEndpointURL
        self.litellmPrefix = litellmPrefix
    }

    /// Resolve the canonical profile for `provider` with optional endpoint override.
    public static func resolve(
        for provider: GuardProviderID,
        endpointOverride: URL? = nil
    ) -> ProviderProfile {
        switch provider {
        case .anthropic:
            let defaultURL = URL(string: "https://api.anthropic.com")!
            return ProviderProfile(
                provider: .anthropic,
                wireFormat: .anthropicMessages,
                baseURL: endpointOverride ?? defaultURL,
                customEndpointURL: endpointOverride,
                litellmPrefix: "anthropic/"
            )
        case .openai:
            let defaultURL = URL(string: "https://api.openai.com")!
            return ProviderProfile(
                provider: .openai,
                wireFormat: .openAIChat,
                baseURL: endpointOverride ?? defaultURL,
                customEndpointURL: endpointOverride,
                litellmPrefix: "openai/"
            )
        case .awsBedrock:
            let defaultURL = URL(string: "https://bedrock-runtime.us-east-1.amazonaws.com")!
            return ProviderProfile(
                provider: .awsBedrock,
                wireFormat: .bedrockConverse,
                baseURL: endpointOverride ?? defaultURL,
                customEndpointURL: endpointOverride,
                litellmPrefix: "bedrock/"
            )
        case .cerebras:
            let defaultURL = URL(string: "https://api.cerebras.ai")!
            return ProviderProfile(
                provider: .cerebras,
                wireFormat: .openAIChat,
                baseURL: endpointOverride ?? defaultURL,
                customEndpointURL: endpointOverride,
                litellmPrefix: "cerebras/"
            )
        case .openrouter:
            let defaultURL = URL(string: "https://openrouter.ai/api")!
            return ProviderProfile(
                provider: .openrouter,
                wireFormat: .openAIChat,
                baseURL: endpointOverride ?? defaultURL,
                customEndpointURL: endpointOverride,
                litellmPrefix: "openrouter/"
            )
        case .localMLX:
            let defaultURL = URL(string: "http://127.0.0.1:19920")!
            return ProviderProfile(
                provider: .localMLX,
                wireFormat: endpointOverride == nil ? .localMLX : .openAIChat,
                baseURL: endpointOverride ?? defaultURL,
                customEndpointURL: endpointOverride,
                litellmPrefix: "openai/"
            )
        }
    }

    /// Normalize a model identifier for LiteLLM dispatch without double prefixing.
    public func litellmModelName(for model: String) -> String {
        if model.hasPrefix(litellmPrefix) {
            return model
        }
        return litellmPrefix + model
    }

    /// True if `host` matches this provider's canonical production API host.
    public func isCanonicalHost(_ host: String) -> Bool {
        let lower = host.lowercased()
        switch provider {
        case .anthropic:
            return lower == "api.anthropic.com"
        case .openai:
            return lower == "api.openai.com"
        case .awsBedrock:
            guard lower.hasPrefix("bedrock-runtime."),
                  lower.hasSuffix(".amazonaws.com")
            else { return false }
            let middle = lower.dropFirst("bedrock-runtime.".count)
                .dropLast(".amazonaws.com".count)
            return !middle.isEmpty && middle.allSatisfy {
                $0.isASCII && ($0.isLetter || $0.isNumber || $0 == "-")
            }
        case .cerebras:
            return lower == "api.cerebras.ai"
        case .openrouter:
            return lower == "openrouter.ai"
        case .localMLX:
            return lower == "127.0.0.1" || lower == "localhost" || lower == "::1"
        }
    }

    /// Build the concrete HTTP endpoint URL for this profile and model,
    /// preserving any path prefix configured on `baseURL`.
    public func endpointURL(for model: String, stream: Bool) throws -> URL {
        switch wireFormat {
        case .anthropicMessages:
            return try appendPercentEncodedSuffix("/v1/messages", to: baseURL)
        case .openAIChat:
            return try appendPercentEncodedSuffix("/v1/chat/completions", to: baseURL)
        case .bedrockConverse:
            let trimmed = model.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty,
                  trimmed != ".",
                  trimmed != "..",
                  !trimmed.split(separator: "/").contains("..")
            else {
                throw GuardError.invalidEndpoint("Invalid Bedrock model identifier '\(model)'")
            }
            let allowed = CharacterSet(
                charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~"
            )
            guard let encodedModel = trimmed.addingPercentEncoding(withAllowedCharacters: allowed) else {
                throw GuardError.invalidEndpoint("Unable to percent-encode Bedrock model '\(model)'")
            }
            let suffix = stream ? "converse-stream" : "converse"
            return try appendPercentEncodedSuffix("/model/\(encodedModel)/\(suffix)", to: baseURL)
        case .localMLX:
            return try appendPercentEncodedSuffix("/v1/llm/generate", to: baseURL)
        }
    }

    private func appendPercentEncodedSuffix(_ suffix: String, to base: URL) throws -> URL {
        guard var components = URLComponents(url: base, resolvingAgainstBaseURL: true) else {
            throw GuardError.invalidEndpoint("Invalid base URL '\(base.absoluteString)'")
        }
        let existingPath = components.percentEncodedPath
        let trimmedBase = existingPath.hasSuffix("/")
            ? String(existingPath.dropLast())
            : existingPath
        components.percentEncodedPath = trimmedBase + suffix
        guard let url = components.url else {
            throw GuardError.invalidEndpoint("Unable to construct endpoint URL from '\(base.absoluteString)'")
        }
        return url
    }

    /// True if `url` targets a strictly local loopback interface.
    public static func isLoopbackURL(_ url: URL) -> Bool {
        guard let scheme = url.scheme?.lowercased(),
              scheme == "http" || scheme == "https",
              let host = url.host?.lowercased()
        else { return false }
        return host == "127.0.0.1" || host == "localhost" || host == "::1"
    }
}
