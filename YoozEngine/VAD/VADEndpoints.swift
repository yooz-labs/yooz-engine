// VADEndpoints.swift
// VADModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation

/// Table endpoints for the `/v1/vad/*` family (engine#225 Phase B).
///
/// Shared by both `APIServer` and `InProcessTransport`, unifying the
/// `ModuleRegistry.isBundled("vad")`, `VADEngine.shared.isLoaded` (`503
/// vad_not_loaded`), and `VADEngine.windowSize` (`400 samples_too_short`)
/// guards across transports.
public enum VADEndpoints {
    public static func endpoints() -> [Endpoint] {
        [
            Endpoint(EndpointSpecs.vadDetect) { request in
                guard await ModuleRegistry.shared.isBundled("vad") else {
                    return try WireResponse.moduleNotBundled("vad")
                }
                let body: VADRequest
                do {
                    body = try JSONDecoder().decode(VADRequest.self, from: request.body)
                } catch {
                    throw WireError.invalidRequest(error)
                }
                guard await VADEngine.shared.isLoaded else {
                    throw WireError(
                        status: 503,
                        code: "vad_not_loaded",
                        message: "VAD model not loaded"
                    )
                }
                guard body.samples.count >= VADEngine.windowSize else {
                    throw WireError(
                        status: 400,
                        code: "samples_too_short",
                        message: "Samples too short; need at least \(VADEngine.windowSize) (32ms at 16kHz)"
                    )
                }
                do {
                    let segments = try await VADEngine.shared.detect(
                        samples: body.samples,
                        resetState: body.reset ?? true
                    )
                    let wireSegments = segments.map {
                        SpeechSegment(
                            startMs: $0.startMs,
                            endMs: $0.endMs,
                            probability: $0.probability
                        )
                    }
                    return try WireResponse.json(VADResponse(segments: wireSegments))
                } catch {
                    throw WireError(
                        status: 500,
                        code: "vad_detection_failed",
                        message: error.localizedDescription
                    )
                }
            },
        ]
    }
}
