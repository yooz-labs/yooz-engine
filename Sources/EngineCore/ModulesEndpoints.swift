// ModulesEndpoints.swift
// EngineCore
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Table endpoints whose dependencies live entirely in `EngineCore`
/// (`GET /v1/modules` and the transport-parameterized `GET /v1/health`).
public enum ModulesEndpoints {
    /// `GET /v1/modules` — full per-module health + build variant, encoded
    /// with `.sortedKeys` for deterministic client consumption on both
    /// loopback and in-process transports.
    public static func modulesEndpoint() -> Endpoint {
        Endpoint(EndpointSpecs.modules) { _ in
            let modules = await ModuleRegistry.shared.all()
            let response = await ModulesResponse.build(
                from: modules,
                engineVersion: EngineConfig.version,
                buildVariant: BuildVariant.current.rawValue
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = .sortedKeys
            let data = try encoder.encode(response)
            return WireResponse(status: 200, body: data)
        }
    }

    /// `GET /v1/health` — bound via transport-supplied health handler (loopback
    /// includes `ModuleEagerLoader` `detail` map; in-process returns the subset
    /// `HealthStatus` shape).
    public static func healthEndpoint(
        handler: @escaping WireHandler
    ) -> Endpoint {
        Endpoint(EndpointSpecs.health, handler: handler)
    }
}

/// `POST /v1/stt/engine` decode shim preserving legacy `{"engine": "..."}`
/// tolerance alongside canonical `{"id": "...", "preload": true}` for older
/// clients (Crisp / SuperYooz). Shared by `STTEndpoints` (`STTModule`) and
/// `AppleSTTEndpoints` (`AppleSTTModule` on Lite).
public struct LegacySTTSetBackendRequest: Codable, Sendable {
    public let id: String?
    public let preload: Bool?
    public let engine: String?

    public init(id: String? = nil, preload: Bool? = nil, engine: String? = nil) {
        self.id = id
        self.preload = preload
        self.engine = engine
    }

    /// Resolve the requested backend id, rejecting conflicting `id` + `engine`
    /// fields or a body missing both.
    public func resolveBackendID() throws -> String {
        if let id, let legacy = engine, id != legacy {
            throw WireError(
                status: 400,
                code: "invalid_request",
                message:
                    "Both 'id' and legacy 'engine' set with conflicting values "
                    + "('\(id)' vs '\(legacy)'); use 'id' only."
            )
        }
        guard let resolved = id ?? engine else {
            throw WireError(
                status: 400,
                code: "invalid_request",
                message: "Missing 'id' (or legacy 'engine') field"
            )
        }
        return resolved
    }
}
