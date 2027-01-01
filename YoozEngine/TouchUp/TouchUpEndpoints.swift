// TouchUpEndpoints.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import YoozGuard

/// Table endpoints for the TouchUp picker family (engine#225 Phase B).
///
/// Lives in LLMModule — the module that owns `TouchUpEngine` — so the single
/// handler body compiles into every product that links the module: the
/// loopback app targets bind it through `APIServer`'s table registration and
/// `YoozEngineInProcess` binds it through `InProcessTransport`'s dispatch
/// table. Before the table, the two transports hand-mirrored this logic and
/// had already drifted: the in-process copy propagated raw `setActiveModel`
/// errors where the loopback mapped them onto the canonical picker wire
/// codes (AGENTS.md "Wire codes"). Both now speak the loopback's mapping.
/// Fully-resolved arguments for one `/v1/touchup` call (engine#280 review
/// item 4), built by `TouchUpEndpoints.resolvedCallArguments(from:)`.
public struct TouchUpCallArguments: Equatable, Sendable {
    public let text: String
    public let mode: TouchUpMode
    public let workloadClass: MLXWorkloadClass
    public let contextVocabulary: [String]?
    public let contextAppName: String?
    public let contextScenario: String?
    public let structureMode: String?
    public let bulletStyle: String?
    public let isPushToTalk: Bool?
    public let enableLegacySpokenPunctuation: Bool?

    public init(
        text: String,
        mode: TouchUpMode,
        workloadClass: MLXWorkloadClass,
        contextVocabulary: [String]?,
        contextAppName: String?,
        contextScenario: String? = nil,
        structureMode: String? = nil,
        bulletStyle: String? = nil,
        isPushToTalk: Bool? = nil,
        enableLegacySpokenPunctuation: Bool? = nil
    ) {
        self.text = text
        self.mode = mode
        self.workloadClass = workloadClass
        self.contextVocabulary = contextVocabulary
        self.contextAppName = contextAppName
        self.contextScenario = contextScenario
        self.structureMode = structureMode
        self.bulletStyle = bulletStyle
        self.isPushToTalk = isPushToTalk
        self.enableLegacySpokenPunctuation = enableLegacySpokenPunctuation
    }
}

private struct TouchUpWireBody: Decodable {
    let text: String
    let mode: String
    let workloadClass: String?
    let contextVocabulary: [String]?
    let contextAppName: String?
    let contextScenario: String?
    let structureMode: String?
    let bulletStyle: String?
    let isPushToTalk: Bool?
    let enableLegacySpokenPunctuation: Bool?
}

public enum TouchUpEndpoints {
    /// Decode `body` for `POST /v1/touchup` into validated call arguments.
    public static func resolvedCallArguments(from body: Data) throws -> TouchUpCallArguments {
        let request: TouchUpWireBody
        do {
            request = try JSONDecoder().decode(TouchUpWireBody.self, from: body)
        } catch {
            throw WireError.invalidRequest(error)
        }
        guard let mode = TouchUpMode(rawValue: request.mode) else {
            throw WireError(
                status: 400,
                code: "invalid_mode",
                message: "Unknown TouchUp mode '\(request.mode)'"
            )
        }
        let workloadClass: MLXWorkloadClass
        if let raw = request.workloadClass, !raw.isEmpty {
            guard let resolved = MLXWorkloadClass(rawValue: raw) else {
                throw WireError(
                    status: 400,
                    code: "invalid_request",
                    message: "Unknown workloadClass '\(raw)'"
                )
            }
            workloadClass = resolved
        } else {
            workloadClass = .background
        }
        return TouchUpCallArguments(
            text: request.text,
            mode: mode,
            workloadClass: workloadClass,
            contextVocabulary: request.contextVocabulary,
            contextAppName: request.contextAppName,
            contextScenario: request.contextScenario,
            structureMode: request.structureMode,
            bulletStyle: request.bulletStyle,
            isPushToTalk: request.isPushToTalk,
            enableLegacySpokenPunctuation: request.enableLegacySpokenPunctuation
        )
    }

    public static func pickerEndpoints() -> [Endpoint] {
        [
            // `POST /v1/touchup` — process text through the active TouchUp model.
            Endpoint(EndpointSpecs.touchUp) { request in
                guard await ModuleRegistry.shared.isBundled("llm") else {
                    return try WireResponse.moduleNotBundled("llm")
                }
                let arguments = try Self.resolvedCallArguments(from: request.body)
                let result: TouchUpProcessor.ProcessResult
                do {
                    result = try await TouchUpEngine.shared.processWithActiveModelGuarded(
                        text: arguments.text,
                        mode: arguments.mode,
                        workloadClass: arguments.workloadClass,
                        contextVocabulary: arguments.contextVocabulary,
                        contextAppName: arguments.contextAppName,
                        contextScenario: arguments.contextScenario,
                        structureMode: arguments.structureMode,
                        bulletStyle: arguments.bulletStyle,
                        isPushToTalk: arguments.isPushToTalk,
                        enableLegacySpokenPunctuation: arguments.enableLegacySpokenPunctuation
                    )
                } catch let error as GuardError {
                    throw LLMEndpoints.mapGuardError(error)
                }
                return try WireResponse.json(TouchUpResponse(
                    result: result.text,
                    mode: arguments.mode,
                    processingTimeMs: Int(result.latencyMs),
                    modelUsed: result.modelUsed.rawValue,
                    warnings: result.fallbackReason.map { [$0] },
                    structureKind: result.structureKind,
                    structureItemCount: result.structureItemCount,
                    stage1Used: result.stage1Used
                ))
            },
            // `GET /v1/touchup/models` — canonical picker list. Exactly one
            // row has `isActive == true` (precondition'd in
            // `availableModels()`).
            Endpoint(EndpointSpecs.touchUpModels) { _ in
                let models = await TouchUpEngine.shared.availableModels()
                let activeId = await TouchUpEngine.shared.activeModel.rawValue
                return try WireResponse.json(
                    TouchUpModelsResponse(models: models, activeId: activeId)
                )
            },
            // `POST /v1/touchup/model` — set the active model. `preload`
            // defaults to true so a one-shot picker change warms the model
            // before the next `/v1/touchup` call. Returns the new active row
            // so clients don't need a follow-up GET.
            //
            // Non-blocking (engine#226): routes through
            // `setActiveModelAsync`, which records + persists the selection
            // and returns immediately — a multi-GB download never holds the
            // HTTP/in-process request open (the pre-#226 contract, which
            // timed out on slow links; engine#125 deferred fixing this for
            // the analogous STT picker). Progress and the eventual
            // loaded/failed outcome arrive via `/v1/events`, not this
            // response.
            Endpoint(EndpointSpecs.touchUpSetModel) { request in
                let body: TouchUpSetModelRequest
                do {
                    body = try JSONDecoder().decode(TouchUpSetModelRequest.self, from: request.body)
                } catch {
                    throw WireError.invalidRequest(error)
                }

                guard let selection = TouchUpModelSelection(rawValue: body.id) else {
                    let known = TouchUpModelSelection.allCases.map(\.rawValue)
                        .joined(separator: ", ")
                    throw WireError(
                        status: 400,
                        code: "invalid_model",
                        message: "Unknown TouchUp model id '\(body.id)'. Known: \(known)."
                    )
                }

                do {
                    let active = try await TouchUpEngine.shared.setActiveModelAsync(
                        selection,
                        preload: body.preload ?? true
                    )
                    return try WireResponse.json(active)
                } catch let error as LLMError {
                    // `notAvailable` is the FoundationModels-on-pre-26 case —
                    // surface as 501 so the picker UI can render "not
                    // supported on this Mac" cleanly. Any other load failure
                    // (network, OOM) is 500.
                    switch error {
                    case .notAvailable(let detail):
                        throw WireError(
                            status: 501, code: "model_unavailable", message: detail
                        )
                    default:
                        throw WireError(
                            status: 500,
                            code: "model_set_failed",
                            message: error.localizedDescription
                        )
                    }
                } catch {
                    throw WireError(
                        status: 500,
                        code: "model_set_failed",
                        message: error.localizedDescription
                    )
                }
            },
            // `POST /v1/touchup/download` — explicit download, decoupled
            // from the active selection (engine#288 slice 2; generalized
            // from the 3-case picker onto the full LLM catalogue in
            // engine#306, so e.g. `yooz-instruct-4b` and its HuggingFace
            // alias are downloadable too, not just the two TouchUp picker
            // tiers). Returns the model's current row immediately; progress
            // + terminal outcome arrive via `/v1/events`, exactly like a
            // preloading switch.
            Endpoint(EndpointSpecs.touchUpDownload) { request in
                let modelType = try Self.downloadableModel(from: request.body)
                guard let row = await TouchUpEngine.shared.requestDownload(modelType) else {
                    throw WireError(
                        status: 500, code: "model_set_failed",
                        message: "no picker row for '\(modelType.rawValue)'"
                    )
                }
                return try WireResponse.json(row)
            },
            // `POST /v1/touchup/download/cancel` — abort an in-flight
            // download. No-op (200 with the current row) when the model
            // isn't downloading; never unloads a resident model.
            Endpoint(EndpointSpecs.touchUpCancelDownload) { request in
                let modelType = try Self.downloadableModel(from: request.body)
                guard let row = await TouchUpEngine.shared.cancelDownload(modelType) else {
                    throw WireError(
                        status: 500, code: "model_set_failed",
                        message: "no picker row for '\(modelType.rawValue)'"
                    )
                }
                return try WireResponse.json(row)
            },
            // `POST /v1/touchup/prewarm` — pre-warm prefix KV cache for the
            // active TouchUp model without triggering an HF download (ENG-602).
            Endpoint(EndpointSpecs.touchUpPrewarm) { request in
                let body: TouchUpPrewarmRequest
                do {
                    body = try JSONDecoder().decode(TouchUpPrewarmRequest.self, from: request.body)
                } catch {
                    throw WireError.invalidRequest(error)
                }
                let workloadClass: MLXWorkloadClass = body.workloadClass ?? .background
                let response = await TouchUpEngine.shared.prewarmPrefix(
                    mode: body.mode,
                    workloadClass: workloadClass,
                    contextVocabulary: body.contextVocabulary,
                    contextAppName: body.contextAppName,
                    contextScenario: body.contextScenario
                )
                return try WireResponse.json(response)
            },
        ]
    }

    /// Shared body validation for the download/cancel pair: decode
    /// `TouchUpDownloadRequest` and resolve `id` against the full LLM
    /// catalogue (engine#306) rather than the 3-case TouchUp picker.
    /// `LLMModelType(rawValue:)` accepts both the canonical wire id and
    /// the model's HuggingFace repo alias, so a caller naming either one
    /// keeps working. `foundation-models` IS a real TouchUp picker id, so
    /// it is rejected explicitly with a message that names why (OS-resident,
    /// nothing to fetch) rather than falling through to the generic
    /// unknown-id message below.
    private static func downloadableModel(
        from body: Data
    ) throws -> LLMModelType {
        let request: TouchUpDownloadRequest
        do {
            request = try JSONDecoder().decode(TouchUpDownloadRequest.self, from: body)
        } catch {
            throw WireError.invalidRequest(error)
        }
        guard request.id != TouchUpModelSelection.foundationModels.rawValue else {
            throw WireError(
                status: 400,
                code: "invalid_model",
                message: "'\(request.id)' is not a downloadable model id: Apple Intelligence is OS-resident and has no weights to fetch."
            )
        }
        guard let modelType = LLMModelType(rawValue: request.id) else {
            let known = LLMModelType.allCases.map(\.rawValue).joined(separator: ", ")
            throw WireError(
                status: 400,
                code: "invalid_model",
                message: "'\(request.id)' is not a downloadable model id. Known: \(known)."
            )
        }
        return modelType
    }
}
