// GuardClient.swift
// YoozEngineClient
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import YoozEngineWire

/// Thin-client SDK surface for the Yooz Guard API (`/v1/guard/*`).
public struct GuardClient: Sendable {
    private let engine: YoozEngineClient

    init(engine: YoozEngineClient) {
        self.engine = engine
    }

    /// Execute a zero-trust scrubbed chat request through the provider harmonizer.
    public func chat(_ request: GuardChatRequest) async throws -> GuardChatResponse {
        let body = try JSONEncoder().encode(request)
        let data = try await engine.post("/v1/guard/chat", body: body)
        return try JSONDecoder().decode(GuardChatResponse.self, from: data)
    }

    /// Scrub arbitrary text via `POST /v1/guard/scrub`.
    public func scrub(_ text: String) async throws -> GuardScrubResponse {
        let body = try JSONEncoder().encode(GuardScrubRequest(text: text))
        let data = try await engine.post("/v1/guard/scrub", body: body)
        return try JSONDecoder().decode(GuardScrubResponse.self, from: data)
    }

    /// Query active Yooz Guard policy and egress posture via `GET /v1/guard/status`.
    public func status() async throws -> GuardStatusResponse {
        let data = try await engine.get("/v1/guard/status")
        return try JSONDecoder().decode(GuardStatusResponse.self, from: data)
    }
}
