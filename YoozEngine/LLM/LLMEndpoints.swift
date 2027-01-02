// LLMEndpoints.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import YoozEngineWire
import YoozGuard

/// `POST /v1/llm/generate` decode-only shim accepting both canonical camelCase
/// `systemPrompt` and legacy snake_case `system_prompt` spellings for older
/// clients (Crisp / SuperYooz). Shared across both loopback and in-process
/// transports.
public struct LegacyLLMGenerateRequest: Decodable, Sendable {
    public let prompt: String
    public let model: String?
    public let systemPrompt: String?
    public let workloadClass: MLXWorkloadClass?

    private enum CodingKeys: String, CodingKey {
        case prompt, model, systemPrompt, system_prompt, workloadClass
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.prompt = try container.decode(String.self, forKey: .prompt)
        self.model = try container.decodeIfPresent(String.self, forKey: .model)
        self.systemPrompt = try container.decodeIfPresent(String.self, forKey: .systemPrompt)
            ?? container.decodeIfPresent(String.self, forKey: .system_prompt)
        self.workloadClass = try container.decodeIfPresent(
            MLXWorkloadClass.self, forKey: .workloadClass
        )
    }
}

/// Default `LocalMLXExecutor` routing local guard chat requests to
/// `TouchUpEngine.shared`.
public struct TouchUpLocalMLXExecutor: LocalMLXExecutor {
    public init() {}

    public func generate(
        prompt: String,
        systemPrompt: String,
        model: String,
        workloadClass: GPUWorkloadClass?
    ) async throws -> String {
        let resolvedModel = try LLMEndpoints.resolveModel(model)
        return try await TouchUpEngine.shared.generate(
            prompt: prompt,
            systemPrompt: systemPrompt,
            modelType: resolvedModel,
            workloadClass: workloadClass ?? .background
        )
    }
}

/// Table endpoints for the `/v1/llm/*` and `/v1/guard/*` families.
///
/// Unifies `POST /v1/llm/generate`, `GET /v1/llm/models`, `GET /v1/llm/status`,
/// `POST /v1/llm/model`, `POST /v1/llm/preload`, `POST /v1/llm/unload`,
/// `POST /v1/llm/clear-cache`, and `/v1/guard/*` across `APIServer` and
/// `InProcessTransport`. Every local MLX and cloud LLM call passes through
/// `YoozGuardMiddleware` before inference.
public enum LLMEndpoints {
    /// Default process-wide `ProviderHarmonizer` (cloud egress OFF by default,
    /// zero-trust scrubbing unconditionally ON for local MLX and cloud calls).
    public static let sharedHarmonizer = ProviderHarmonizer(
        policy: .default,
        localMLXExecutor: TouchUpLocalMLXExecutor()
    )

    public static func endpoints() -> [Endpoint] {
        [
            generateEndpoint(),
            modelsEndpoint(),
            statusEndpoint(),
            setModelEndpoint(),
            preloadEndpoint(),
            unloadEndpoint(),
            clearCacheEndpoint(),
        ]
    }

    public static func guardEndpoints(
        harmonizer: ProviderHarmonizer = sharedHarmonizer
    ) -> [Endpoint] {
        [
            guardChatEndpoint(harmonizer: harmonizer),
            guardScrubEndpoint(),
            guardStatusEndpoint(harmonizer: harmonizer),
        ]
    }

    /// Translate `GuardError` to a canonical `WireError`.
    public static func mapGuardError(_ error: GuardError) -> WireError {
        WireError(
            status: error.httpStatus,
            code: error.wireCode,
            message: error.localizedDescription
        )
    }

    private static func guardChatEndpoint(harmonizer: ProviderHarmonizer) -> Endpoint {
        Endpoint(EndpointSpecs.guardChat) { request in
            let body: GuardChatRequest
            do {
                body = try JSONDecoder().decode(GuardChatRequest.self, from: request.body)
            } catch {
                throw WireError.invalidRequest(error)
            }

            let hasCustomEndpoint = !(body.endpointURL?
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .isEmpty ?? true)
            if body.provider == .localMLX && !hasCustomEndpoint {
                guard await ModuleRegistry.shared.isBundled("llm") else {
                    return try WireResponse.moduleNotBundled("llm")
                }
            }

            do {
                let response = try await harmonizer.complete(body)
                return try WireResponse.json(response)
            } catch let error as GuardError {
                throw mapGuardError(error)
            } catch let error as WireError {
                throw error
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                throw WireError(
                    status: 500,
                    code: "guard_chat_failed",
                    message: error.localizedDescription
                )
            }
        }
    }

    private static func guardScrubEndpoint() -> Endpoint {
        Endpoint(EndpointSpecs.guardScrub) { request in
            let body: GuardScrubRequest
            do {
                body = try JSONDecoder().decode(GuardScrubRequest.self, from: request.body)
            } catch {
                throw WireError.invalidRequest(error)
            }

            do {
                let outcome = try YoozGuardMiddleware.scrubText(body.text)
                return try WireResponse.json(GuardScrubResponse(
                    scrubbedText: outcome.scrubbedText,
                    redaction: outcome.summary
                ))
            } catch let error as GuardError {
                throw mapGuardError(error)
            }
        }
    }

    private static func guardStatusEndpoint(harmonizer: ProviderHarmonizer) -> Endpoint {
        Endpoint(EndpointSpecs.guardStatus) { _ in
            let status = await harmonizer.status()
            return try WireResponse.json(status)
        }
    }

    private static func generateEndpoint() -> Endpoint {
        Endpoint(EndpointSpecs.llmGenerate) { request in
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return try WireResponse.moduleNotBundled("llm")
            }
            let body: LegacyLLMGenerateRequest
            do {
                body = try JSONDecoder().decode(LegacyLLMGenerateRequest.self, from: request.body)
            } catch {
                throw WireError.invalidRequest(error)
            }

            let modelType: LLMModelType
            if let modelName = body.model, !modelName.isEmpty {
                modelType = try resolveModel(modelName)
            } else {
                modelType = .yoozLight
            }

            // Unconditional zero-trust Yooz Guard scrubbing before local MLX inference.
            let scrubbedPrompt: String
            let scrubbedSystemPrompt: String
            do {
                let scrubbed = try YoozGuardMiddleware.scrubLocalLLM(
                    prompt: body.prompt,
                    systemPrompt: body.systemPrompt ?? ""
                )
                scrubbedPrompt = scrubbed.prompt
                scrubbedSystemPrompt = scrubbed.systemPrompt
            } catch let error as GuardError {
                throw mapGuardError(error)
            }

            let start = ContinuousClock.now
            do {
                let result = try await TouchUpEngine.shared.generate(
                    prompt: scrubbedPrompt,
                    systemPrompt: scrubbedSystemPrompt,
                    modelType: modelType,
                    workloadClass: body.workloadClass ?? .background
                )
                let timeMs = Int(start.duration(to: .now).millisecondsDouble)
                return try WireResponse.json(LLMGenerateResponse(
                    text: result,
                    model: modelType.rawValue,
                    tokensGenerated: nil,
                    processingTimeMs: timeMs
                ))
            } catch let error as GuardError {
                throw mapGuardError(error)
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                throw WireError(
                    status: 500,
                    code: "generation_failed",
                    message: error.localizedDescription
                )
            }
        }
    }

    private static func modelsEndpoint() -> Endpoint {
        Endpoint(EndpointSpecs.llmModels) { _ in
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return try WireResponse.moduleNotBundled("llm")
            }
            return try WireResponse.json(await buildModelsResponse())
        }
    }

    private static func statusEndpoint() -> Endpoint {
        Endpoint(EndpointSpecs.llmStatus) { _ in
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return try WireResponse.moduleNotBundled("llm")
            }
            let engine = TouchUpEngine.shared
            let active = await engine.activeModel
            let loaded: Bool
            let progress: Double?
            let loadStateValue: LoadState
            let lastError: String?

            switch active {
            case .yoozLight:
                loaded = await engine.isLightModelLoaded
                if loaded {
                    progress = nil
                } else {
                    let fraction = await engine.downloadProgress(for: .yoozLight) ?? 0
                    progress = (fraction > 0 && fraction < 1) ? fraction : nil
                }
                loadStateValue = await engine.loadState(for: .yoozLight)
                lastError = await engine.lastLoadError(for: .yoozLight)
            case .yoozQuality:
                loaded = await engine.isQualityModelLoaded
                if loaded {
                    progress = nil
                } else {
                    let fraction = await engine.downloadProgress(for: .yoozQuality) ?? 0
                    progress = (fraction > 0 && fraction < 1) ? fraction : nil
                }
                loadStateValue = await engine.loadState(for: .yoozQuality)
                lastError = await engine.lastLoadError(for: .yoozQuality)
            case .foundationModels:
                loaded = await engine.isFoundationModelsLoaded
                progress = nil
                loadStateValue = loaded ? .ready : .idle
                lastError = nil
            }

            return try WireResponse.json(LLMStatus(
                loaded: loaded,
                modelId: active.rawValue,
                progress: progress,
                state: loadStateValue,
                lastError: lastError
            ))
        }
    }

    private static func setModelEndpoint() -> Endpoint {
        Endpoint(EndpointSpecs.llmSetModel) { request in
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return try WireResponse.moduleNotBundled("llm")
            }
            let body: LLMModelSelection
            do {
                body = try JSONDecoder().decode(LLMModelSelection.self, from: request.body)
            } catch {
                throw WireError.invalidRequest(error)
            }
            let modelType = try resolveModel(body.model)
            await TouchUpEngine.shared.setPreferredModel(modelType)
            return try WireResponse.json(await buildModelsResponse())
        }
    }

    private static func preloadEndpoint() -> Endpoint {
        Endpoint(EndpointSpecs.llmPreload) { request in
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return try WireResponse.moduleNotBundled("llm")
            }
            let body: LLMModelSelection
            do {
                body = try JSONDecoder().decode(LLMModelSelection.self, from: request.body)
            } catch {
                throw WireError.invalidRequest(error)
            }
            let modelType = try resolveModel(body.model)
            let wait = request.waitQueryFlag
            let task = await TouchUpEngine.shared.enqueueLoad(modelType)

            if wait {
                do {
                    try await task.value
                } catch {
                    throw WireError(
                        status: 500,
                        code: "preload_failed",
                        message: error.localizedDescription
                    )
                }
                return try WireResponse.json(infoEntry(for: modelType, loaded: true))
            }

            return try WireResponse.json(
                infoEntry(for: modelType, loaded: false),
                status: 202
            )
        }
    }

    private static func unloadEndpoint() -> Endpoint {
        Endpoint(EndpointSpecs.llmUnload) { request in
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return try WireResponse.moduleNotBundled("llm")
            }
            let body: LLMModelSelection
            do {
                body = try JSONDecoder().decode(LLMModelSelection.self, from: request.body)
            } catch {
                throw WireError.invalidRequest(error)
            }
            let modelType = try resolveModel(body.model)
            await TouchUpEngine.shared.unload(modelType)
            return try WireResponse.json(infoEntry(for: modelType, loaded: false))
        }
    }

    private static func clearCacheEndpoint() -> Endpoint {
        Endpoint(EndpointSpecs.llmClearCache) { request in
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return try WireResponse.moduleNotBundled("llm")
            }
            let body: LLMClearCacheRequest
            if request.body.isEmpty {
                body = LLMClearCacheRequest(model: nil)
            } else {
                do {
                    body = try JSONDecoder().decode(LLMClearCacheRequest.self, from: request.body)
                } catch {
                    throw WireError.invalidRequest(error)
                }
            }
            let modelType: LLMModelType?
            if let modelID = body.model {
                modelType = try resolveModel(modelID)
            } else {
                modelType = nil
            }
            let cleared = await TouchUpEngine.shared.clearCache(modelType)
            return try WireResponse.json(LLMClearCacheResponse(cleared: cleared.map(\.rawValue)))
        }
    }

    // MARK: - Helpers

    static func resolveModel(_ id: String) throws -> LLMModelType {
        guard let modelType = LLMModelType(rawValue: id) else {
            let available = LLMModelType.allCases.map(\.rawValue).joined(separator: ", ")
            throw WireError(
                status: 400,
                code: "invalid_model",
                message: "Unknown model: \(id). Available: \(available)"
            )
        }
        return modelType
    }

    public static func infoEntry(
        for modelType: LLMModelType,
        loaded: Bool
    ) -> YoozEngineWire.LLMModelInfo {
        YoozEngineWire.LLMModelInfo(
            id: modelType.rawValue,
            displayName: modelType.displayName,
            sizeBytes: modelType.estimatedSize,
            loaded: loaded,
            latencyHintMs: modelType.latencyHintMs,
            purpose: modelType.purpose,
            huggingFaceID: modelType.huggingFaceID
        )
    }

    public static func buildModelsResponse() async -> LLMModelsResponse {
        let engine = TouchUpEngine.shared
        let info = await engine.getModelInfo()
        let current = await engine.preferredModel
        let available = info.map { entry in
            infoEntry(for: entry.type, loaded: entry.isLoaded)
        }
        return LLMModelsResponse(current: current.rawValue, available: available)
    }
}
