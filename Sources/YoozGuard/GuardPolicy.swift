// GuardPolicy.swift
// YoozGuard
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import YoozEngineWire

/// Zero-trust policy controlling `SecretScrubber` bounds and outbound cloud
/// provider approval.
///
/// Secret scrubbing is unconditionally enforced for both cloud providers and
/// local MLX models; this type intentionally exposes zero bypass or disable
/// switches.
public struct GuardPolicy: Sendable, Equatable {
    /// Hard upper bound on multi-pass redaction iterations.
    public static let defaultMaxPasses = 8
    /// Hard upper bound on payload size accepted for scrubbing (4 MiB).
    public static let defaultMaxInputBytes = 4 * 1024 * 1024

    /// Default strict policy: cloud egress is OFF, local scrubbing is ON.
    public static let `default` = GuardPolicy()

    /// Maximum scrubbing passes (`1...8`).
    public let maxPasses: Int
    /// Maximum UTF-8 input byte count (`1...4 MiB`).
    public let maxInputBytes: Int
    /// Cloud providers explicitly approved for egress by caller configuration.
    /// Defaults to empty (all cloud egress disabled / fail-closed).
    public let approvedCloudProviders: Set<GuardProviderID>
    /// Allows approved providers to route to explicit loopback endpoints
    /// (`127.0.0.1`, `::1`, `localhost`) for local gateways or integration tests.
    /// Does NOT waive `approvedCloudProviders` membership for cloud providers.
    public let allowLoopbackEndpoints: Bool
    /// Explicit per-provider allowlist of non-canonical HTTPS hosts permitted
    /// when a caller supplies a custom `endpointURL` (e.g. a private enterprise
    /// gateway). Defaults to empty so arbitrary caller-supplied hosts cannot
    /// steal injected credentials.
    public let allowedCustomHosts: [GuardProviderID: Set<String>]

    public init(
        maxPasses: Int = GuardPolicy.defaultMaxPasses,
        maxInputBytes: Int = GuardPolicy.defaultMaxInputBytes,
        approvedCloudProviders: Set<GuardProviderID> = [],
        allowLoopbackEndpoints: Bool = false,
        allowedCustomHosts: [GuardProviderID: Set<String>] = [:]
    ) {
        self.maxPasses = min(max(1, maxPasses), GuardPolicy.defaultMaxPasses)
        self.maxInputBytes = min(max(1, maxInputBytes), GuardPolicy.defaultMaxInputBytes)
        self.approvedCloudProviders = approvedCloudProviders.filter(\.isCloud)
        self.allowLoopbackEndpoints = allowLoopbackEndpoints
        var normalizedHosts: [GuardProviderID: Set<String>] = [:]
        for (provider, hosts) in allowedCustomHosts where provider.isCloud {
            normalizedHosts[provider] = Set(hosts.map { $0.lowercased() })
        }
        self.allowedCustomHosts = normalizedHosts
    }

    /// True if at least one cloud provider is explicitly approved.
    public var cloudEgressEnabled: Bool {
        !approvedCloudProviders.isEmpty
    }

    /// Validate that dispatching to `profile` is permitted by this policy.
    /// Fails closed (`providerNotApproved` / `invalidEndpoint`) before any
    /// socket or credential lookup occurs.
    public func validateEgress(for profile: ProviderProfile) throws {
        if profile.provider == .localMLX {
            if let overrideURL = profile.customEndpointURL, !ProviderProfile.isLoopbackURL(overrideURL) {
                throw GuardError.providerNotApproved(.localMLX)
            }
            return
        }

        guard approvedCloudProviders.contains(profile.provider) else {
            throw GuardError.providerNotApproved(profile.provider)
        }

        if let overrideURL = profile.customEndpointURL {
            if ProviderProfile.isLoopbackURL(overrideURL) {
                guard allowLoopbackEndpoints else {
                    throw GuardError.invalidEndpoint(
                        "Loopback endpoint override is disabled by GuardPolicy"
                    )
                }
            } else {
                guard overrideURL.scheme?.lowercased() == "https" else {
                    throw GuardError.invalidEndpoint(
                        "Cloud provider endpoints must use HTTPS"
                    )
                }
                guard let host = overrideURL.host?.lowercased(), !host.isEmpty else {
                    throw GuardError.invalidEndpoint("Cloud provider endpoint missing host")
                }
                let allowedForProvider = allowedCustomHosts[profile.provider] ?? []
                guard profile.isCanonicalHost(host) || allowedForProvider.contains(host) else {
                    throw GuardError.invalidEndpoint(
                        "Host '\(host)' is not allowlisted for provider '\(profile.provider.rawValue)'"
                    )
                }
            }
        }
    }

    /// Validate that required credentials exist before opening any outbound
    /// cloud connection. Fails closed with `missingCredentials` and 0 bytes sent.
    public func validateCredentials(
        _ credentials: ProviderCredentials?,
        for provider: GuardProviderID
    ) throws {
        guard provider.isCloud else { return }
        guard let credentials, credentials.hasRequiredAuth(for: provider) else {
            throw GuardError.missingCredentials(provider)
        }
    }
}

/// Typed errors emitted by `YoozGuard` with stable wire codes and HTTP statuses.
public enum GuardError: Error, LocalizedError, Sendable, Equatable {
    case secretBlocked(kinds: [SecretKind], reason: String)
    case payloadTooLarge(byteCount: Int, limitBytes: Int)
    case providerNotApproved(GuardProviderID)
    case missingCredentials(GuardProviderID)
    case invalidEndpoint(String)
    case upstreamFailed(provider: GuardProviderID, statusCode: Int?, message: String)
    case bridgeFailed(String)
    case cancelled

    /// Stable machine-readable wire error code.
    public var wireCode: String {
        switch self {
        case .secretBlocked:
            return "guard_secret_blocked"
        case .payloadTooLarge:
            return "guard_payload_too_large"
        case .providerNotApproved:
            return "provider_not_approved"
        case .missingCredentials:
            return "guard_credentials_missing"
        case .invalidEndpoint:
            return "guard_invalid_endpoint"
        case .upstreamFailed:
            return "guard_upstream_failed"
        case .bridgeFailed:
            return "guard_bridge_failed"
        case .cancelled:
            return "guard_cancelled"
        }
    }

    /// Canonical HTTP status code corresponding to this error.
    public var httpStatus: Int {
        switch self {
        case .secretBlocked:
            return 422
        case .payloadTooLarge:
            return 413
        case .providerNotApproved:
            return 403
        case .missingCredentials:
            return 401
        case .invalidEndpoint:
            return 400
        case .upstreamFailed, .bridgeFailed:
            return 502
        case .cancelled:
            return 499
        }
    }

    public var errorDescription: String? {
        switch self {
        case .secretBlocked(let kinds, let reason):
            let names = kinds.map(\.rawValue).joined(separator: ", ")
            return "Yooz Guard blocked dispatch due to residual secret (\(names)): \(reason)"
        case .payloadTooLarge(let byteCount, let limitBytes):
            return "Payload size \(byteCount) bytes exceeds Yooz Guard limit of \(limitBytes) bytes"
        case .providerNotApproved(let provider):
            return "Cloud provider '\(provider.rawValue)' is not approved by GuardPolicy"
        case .missingCredentials(let provider):
            return "Missing credentials for approved provider '\(provider.rawValue)'"
        case .invalidEndpoint(let message):
            return "Invalid guard endpoint: \(message)"
        case .upstreamFailed(let provider, let statusCode, let message):
            if let statusCode {
                return "Provider '\(provider.rawValue)' returned HTTP \(statusCode): \(message)"
            }
            return "Provider '\(provider.rawValue)' failed: \(message)"
        case .bridgeFailed(let message):
            return "Guard bridge failed: \(message)"
        case .cancelled:
            return "Guard request cancelled"
        }
    }
}
