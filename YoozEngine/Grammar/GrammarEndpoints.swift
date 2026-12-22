// GrammarEndpoints.swift
// GrammarModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation

/// Table endpoints for the `/v1/grammar/*` family (engine#225 Phase B).
///
/// Shared by both `APIServer` and `InProcessTransport`, unifying the
/// `ModuleRegistry.isBundled("grammar")` and `GrammarEngine.shared.isAvailable`
/// guards across transports.
public enum GrammarEndpoints {
    public static func endpoints() -> [Endpoint] {
        [
            Endpoint(EndpointSpecs.grammarCheck) { request in
                guard await ModuleRegistry.shared.isBundled("grammar") else {
                    return try WireResponse.moduleNotBundled("grammar")
                }
                let body: GrammarCheckRequest
                do {
                    body = try JSONDecoder().decode(GrammarCheckRequest.self, from: request.body)
                } catch {
                    throw WireError.invalidRequest(error)
                }
                guard GrammarEngine.shared.isAvailable else {
                    throw WireError(
                        status: 503,
                        code: "grammar_not_available",
                        message: "Grammar rules not loaded"
                    )
                }
                let result = await GrammarEngine.shared.check(
                    text: body.text,
                    categories: body.categories,
                    usePOS: body.usePOS ?? true
                )
                return try WireResponse.json(GrammarCheckResponse(
                    result: result.result,
                    correctionsApplied: result.correctionsApplied,
                    ruleCount: GrammarEngine.shared.ruleCount
                ))
            },
        ]
    }
}
