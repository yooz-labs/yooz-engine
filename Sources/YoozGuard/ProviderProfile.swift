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

    /// Build the concrete HTTP endpoint URL for this profile and model.
    public func endpointURL(for model: String, stream: Bool) throws -> URL {
        switch wireFormat {
        case .anthropicMessages:
            return baseURL.appendingPathComponent("v1/messages")
        case .openAIChat:
            return baseURL.appendingPathComponent("v1/chat/completions")
        case .bedrockConverse:
            let encodedModel = model.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? model
            let suffix = stream ? "converse-stream" : "converse"
            guard let url = URL(string: "model/\(encodedModel)/\(suffix)", relativeTo: baseURL)?.absoluteURL else {
                throw GuardError.invalidEndpoint("Unable to construct Bedrock URL for model '\(model)'")
            }
            return url
        case .localMLX:
            return baseURL.appendingPathComponent("v1/llm/generate")
        }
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
