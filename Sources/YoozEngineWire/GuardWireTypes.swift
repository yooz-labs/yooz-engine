// GuardWireTypes.swift
// YoozEngineWire
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Normalized provider identifier supported by Yooz Guard.
public enum GuardProviderID: String, Codable, Sendable, CaseIterable, Equatable, Hashable {
    case anthropic
    case openai
    case awsBedrock = "aws_bedrock"
    case cerebras
    case openrouter
    case localMLX = "local_mlx"

    /// True when dispatching to this provider requires outbound network egress
    /// to an external cloud API.
    public var isCloud: Bool {
        self != .localMLX
    }

    /// All five supported cloud provider profiles.
    public static var cloudProviders: [GuardProviderID] {
        [.anthropic, .openai, .awsBedrock, .cerebras, .openrouter]
    }
}

/// Role of a single message in a harmonized guard chat request.
public enum GuardChatRole: String, Codable, Sendable, CaseIterable, Equatable {
    case system
    case user
    case assistant
    case tool
}

/// Single chat message in a harmonized guard request.
public struct GuardChatMessage: Codable, Sendable, Equatable {
    public let role: GuardChatRole
    public let content: String
    public let toolCallId: String?
    public let name: String?

    public init(
        role: GuardChatRole,
        content: String,
        toolCallId: String? = nil,
        name: String? = nil
    ) {
        self.role = role
        self.content = content
        self.toolCallId = toolCallId
        self.name = name
    }
}

/// Normalized chat request accepted by `POST /v1/guard/chat` and
/// `ProviderHarmonizer`.
public struct GuardChatRequest: Codable, Sendable, Equatable {
    public let provider: GuardProviderID
    public let model: String
    public let messages: [GuardChatMessage]
    public let temperature: Double?
    public let maxTokens: Int?
    public let stream: Bool
    public let endpointURL: String?
    public let workloadClass: GPUWorkloadClass?
    public let requestId: String?

    public init(
        provider: GuardProviderID,
        model: String,
        messages: [GuardChatMessage],
        temperature: Double? = nil,
        maxTokens: Int? = nil,
        stream: Bool = false,
        endpointURL: String? = nil,
        workloadClass: GPUWorkloadClass? = nil,
        requestId: String? = nil
    ) {
        self.provider = provider
        self.model = model
        self.messages = messages
        self.temperature = temperature
        self.maxTokens = maxTokens
        self.stream = stream
        self.endpointURL = endpointURL
        self.workloadClass = workloadClass
        self.requestId = requestId
    }
}

/// Normalized terminal reason for a guard completion or stream.
public enum GuardFinishReason: String, Codable, Sendable, CaseIterable, Equatable {
    case stop
    case length
    case cancelled
    case blocked
}

/// Normalized token accounting returned across providers.
public struct GuardTokenUsage: Codable, Sendable, Equatable {
    public let promptTokens: Int
    public let completionTokens: Int
    public let totalTokens: Int

    public init(promptTokens: Int, completionTokens: Int, totalTokens: Int) {
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.totalTokens = totalTokens
    }
}

/// Deterministic audit metadata emitted after zero-trust secret scrubbing.
/// Never contains raw secret values.
public struct GuardRedactionSummary: Codable, Sendable, Equatable {
    public let redactionCount: Int
    public let kinds: [String]
    public let passesRun: Int
    public let payloadDigestSHA256: String

    public init(
        redactionCount: Int,
        kinds: [String],
        passesRun: Int,
        payloadDigestSHA256: String
    ) {
        self.redactionCount = redactionCount
        self.kinds = kinds
        self.passesRun = passesRun
        self.payloadDigestSHA256 = payloadDigestSHA256
    }
}

/// Event discriminator for harmonized provider streams.
public enum GuardStreamEventKind: String, Codable, Sendable, CaseIterable, Equatable {
    case delta
    case usage
    case done
    case error
}

/// Single event emitted by `ProviderHarmonizer.stream(_:)`.
public struct GuardStreamEvent: Codable, Sendable, Equatable {
    public let kind: GuardStreamEventKind
    public let delta: String?
    public let finishReason: GuardFinishReason?
    public let usage: GuardTokenUsage?
    public let errorCode: String?
    public let errorMessage: String?
    public let redaction: GuardRedactionSummary?

    public init(
        kind: GuardStreamEventKind,
        delta: String? = nil,
        finishReason: GuardFinishReason? = nil,
        usage: GuardTokenUsage? = nil,
        errorCode: String? = nil,
        errorMessage: String? = nil,
        redaction: GuardRedactionSummary? = nil
    ) {
        self.kind = kind
        self.delta = delta
        self.finishReason = finishReason
        self.usage = usage
        self.errorCode = errorCode
        self.errorMessage = errorMessage
        self.redaction = redaction
    }
}

/// Non-streaming response body for `POST /v1/guard/chat`.
public struct GuardChatResponse: Codable, Sendable, Equatable {
    public let provider: GuardProviderID
    public let model: String
    public let text: String
    public let finishReason: GuardFinishReason
    public let usage: GuardTokenUsage?
    public let redaction: GuardRedactionSummary
    public let processingTimeMs: Int?

    public init(
        provider: GuardProviderID,
        model: String,
        text: String,
        finishReason: GuardFinishReason,
        usage: GuardTokenUsage? = nil,
        redaction: GuardRedactionSummary,
        processingTimeMs: Int? = nil
    ) {
        self.provider = provider
        self.model = model
        self.text = text
        self.finishReason = finishReason
        self.usage = usage
        self.redaction = redaction
        self.processingTimeMs = processingTimeMs
    }
}

/// Request body for `POST /v1/guard/scrub`.
public struct GuardScrubRequest: Codable, Sendable, Equatable {
    public let text: String

    public init(text: String) {
        self.text = text
    }
}

/// Response body for `POST /v1/guard/scrub`.
public struct GuardScrubResponse: Codable, Sendable, Equatable {
    public let scrubbedText: String
    public let redaction: GuardRedactionSummary

    public init(scrubbedText: String, redaction: GuardRedactionSummary) {
        self.scrubbedText = scrubbedText
        self.redaction = redaction
    }
}

/// Response body for `GET /v1/guard/status`.
public struct GuardStatusResponse: Codable, Sendable, Equatable {
    public let approvedCloudProviders: [GuardProviderID]
    public let cloudEgressEnabled: Bool
    public let maxInputBytes: Int
    public let maxPasses: Int
    public let localScrubbingEnforced: Bool

    public init(
        approvedCloudProviders: [GuardProviderID],
        cloudEgressEnabled: Bool,
        maxInputBytes: Int,
        maxPasses: Int,
        localScrubbingEnforced: Bool = true
    ) {
        self.approvedCloudProviders = approvedCloudProviders
        self.cloudEgressEnabled = cloudEgressEnabled
        self.maxInputBytes = maxInputBytes
        self.maxPasses = maxPasses
        self.localScrubbingEnforced = localScrubbingEnforced
    }
}
