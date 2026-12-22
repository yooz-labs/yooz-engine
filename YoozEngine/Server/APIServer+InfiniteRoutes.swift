// APIServer+InfiniteRoutes.swift
// YoozEngine
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import Hummingbird
#if canImport(InfiniteModule)
import InfiniteModule
#endif
import YoozEngineWire

extension APIServer {
    #if canImport(InfiniteModule)
    /// Maps each `InfiniteError` to its HTTP status + stable machine `code`
    /// (the SDK surfaces `code` via `YoozEngineError.serverError`): invalid
    /// model → 400 `invalid_model`, unavailable → 501 `model_unavailable`,
    /// set-failed → 500 `model_set_failed`, not-found → 404 `session_not_found`,
    /// invalid input → 400 `invalid_session_input`, limit → 409
    /// `session_limit_exceeded`, generation → 501 `generation_unavailable`.
    private nonisolated func infiniteErrorResponse(_ error: InfiniteError) -> Response {
        switch error {
        case .invalidModel:
            return errorResponse(
                status: .badRequest,
                message: error.localizedDescription,
                code: "invalid_model"
            )
        case .modelUnavailable:
            return errorResponse(
                status: .notImplemented,
                message: error.localizedDescription,
                code: "model_unavailable"
            )
        case .modelSetFailed:
            return errorResponse(
                status: .internalServerError,
                message: error.localizedDescription,
                code: "model_set_failed"
            )
        case .sessionNotFound:
            return errorResponse(
                status: .notFound,
                message: error.localizedDescription,
                code: "session_not_found"
            )
        case .invalidSessionInput:
            return errorResponse(
                status: .badRequest,
                message: error.localizedDescription,
                code: "invalid_session_input"
            )
        case .sessionLimitExceeded:
            return errorResponse(
                status: .conflict,
                message: error.localizedDescription,
                code: "session_limit_exceeded"
            )
        case .generationUnavailable:
            return errorResponse(
                status: .notImplemented,
                message: error.localizedDescription,
                code: "generation_unavailable"
            )
        case .generationFailed:
            return errorResponse(
                status: .internalServerError,
                message: error.localizedDescription,
                code: "generation_failed"
            )
        case .checkpointNotFound:
            return errorResponse(
                status: .notFound,
                message: error.localizedDescription,
                code: "checkpoint_not_found"
            )
        case .checkpointIntegrity:
            return errorResponse(
                status: .conflict,
                message: error.localizedDescription,
                code: "checkpoint_integrity"
            )
        case .sessionBusy:
            return errorResponse(
                status: .conflict,
                message: error.localizedDescription,
                code: "session_busy"
            )
        }
    }
    #endif

    func registerInfiniteRoutes(on router: Router<YoozEngineRequestContext>) {
        #if canImport(InfiniteModule)
        // Infinite: List available long-context models/modes.
        // Follows the canonical picker shape from AGENTS.md:
        // id / displayName / description / tier / sizeBytes /
        // loadState / isActive, plus optional Infinite metadata.
        router.get("/v1/infinite/models") { [self] _, _ -> Response in
            guard await ModuleRegistry.shared.isBundled("infinite") else {
                return moduleNotBundled("infinite")
            }
            let models = await InfiniteEngine.shared.availableModels()
            let activeId = await InfiniteEngine.shared.activeModel.rawValue
            return try jsonResponse(InfiniteModelsResponse(models: models, activeId: activeId))
        }

        // Infinite: Set active model/mode. Phase 1 supports selecting
        // rows without preloading; real backend loading is Phase 2.
        router.post("/v1/infinite/model") { [self] request, context in
            guard await ModuleRegistry.shared.isBundled("infinite") else {
                return moduleNotBundled("infinite")
            }
            let body: InfiniteSetModelRequest
            do {
                body = try await request.decode(
                    as: InfiniteSetModelRequest.self,
                    context: context
                )
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }

            guard let selection = InfiniteModelSelection(rawValue: body.id) else {
                let known = InfiniteModelSelection.allCases.map(\.rawValue).joined(separator: ", ")
                return errorResponse(
                    status: .badRequest,
                    message: "Unknown Infinite model id '\(body.id)'. Known: \(known).",
                    code: "invalid_model"
                )
            }

            do {
                let active = try await InfiniteEngine.shared.setActiveModel(
                    selection,
                    preload: body.preload ?? true
                )
                return try jsonResponse(active)
            } catch let error as InfiniteError {
                return infiniteErrorResponse(error)
            } catch {
                return errorResponse(
                    status: .internalServerError,
                    message: error.localizedDescription,
                    code: "model_set_failed"
                )
            }
        }

        // Infinite: Status for the active long-context model/mode.
        router.get("/v1/infinite/status") { [self] _, _ -> Response in
            guard await ModuleRegistry.shared.isBundled("infinite") else {
                return moduleNotBundled("infinite")
            }
            let status = await InfiniteEngine.shared.status()
            return try jsonResponse(status)
        }

        // Infinite: Engine-owned long-context sessions. These are distinct
        // from /v1/session/begin recording boundaries; generic recording
        // resets must not delete durable Infinite context.
        router.get("/v1/infinite/sessions") { [self] _, _ -> Response in
            guard await ModuleRegistry.shared.isBundled("infinite") else {
                return moduleNotBundled("infinite")
            }
            let sessions = await InfiniteEngine.shared.listSessions()
            return try jsonResponse(InfiniteSessionsResponse(sessions: sessions))
        }

        router.post("/v1/infinite/sessions") { [self] request, context -> Response in
            guard await ModuleRegistry.shared.isBundled("infinite") else {
                return moduleNotBundled("infinite")
            }
            let body: InfiniteCreateSessionRequest
            do {
                body = try await request.decode(
                    as: InfiniteCreateSessionRequest.self,
                    context: context
                )
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }

            do {
                let session = try await InfiniteEngine.shared.createSession(request: body)
                return try jsonResponse(session)
            } catch let error as InfiniteError {
                return infiniteErrorResponse(error)
            }
        }

        router.get("/v1/infinite/sessions/:sessionID") { [self] _, context -> Response in
            guard await ModuleRegistry.shared.isBundled("infinite") else {
                return moduleNotBundled("infinite")
            }
            do {
                let sessionID = try context.parameters.require("sessionID")
                let session = try await InfiniteEngine.shared.session(id: sessionID)
                return try jsonResponse(session)
            } catch let error as InfiniteError {
                return infiniteErrorResponse(error)
            }
        }

        router.post("/v1/infinite/sessions/:sessionID/append") { [self] request, context -> Response in
            guard await ModuleRegistry.shared.isBundled("infinite") else {
                return moduleNotBundled("infinite")
            }
            let body: InfiniteAppendSessionRequest
            do {
                body = try await request.decode(
                    as: InfiniteAppendSessionRequest.self,
                    context: context
                )
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }

            do {
                let sessionID = try context.parameters.require("sessionID")
                let response = try await InfiniteEngine.shared.append(
                    sessionID: sessionID,
                    request: body
                )
                return try jsonResponse(response)
            } catch let error as InfiniteError {
                return infiniteErrorResponse(error)
            }
        }

        router.post("/v1/infinite/sessions/:sessionID/generate") { [self] request, context -> Response in
            guard await ModuleRegistry.shared.isBundled("infinite") else {
                return moduleNotBundled("infinite")
            }
            let body: InfiniteGenerateSessionRequest
            do {
                body = try await request.decode(
                    as: InfiniteGenerateSessionRequest.self,
                    context: context
                )
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }

            do {
                let sessionID = try context.parameters.require("sessionID")
                let response = try await InfiniteEngine.shared.generate(
                    sessionID: sessionID,
                    request: body
                )
                return try jsonResponse(response)
            } catch let error as InfiniteError {
                return infiniteErrorResponse(error)
            }
        }

        router.post("/v1/infinite/sessions/:sessionID/checkpoint") { [self] request, context -> Response in
            guard await ModuleRegistry.shared.isBundled("infinite") else {
                return moduleNotBundled("infinite")
            }
            let body: InfiniteCheckpointSessionRequest
            do {
                body = try await request.decode(
                    as: InfiniteCheckpointSessionRequest.self,
                    context: context
                )
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }

            do {
                let sessionID = try context.parameters.require("sessionID")
                let response = try await InfiniteEngine.shared.checkpoint(
                    sessionID: sessionID,
                    request: body
                )
                return try jsonResponse(response)
            } catch let error as InfiniteError {
                return infiniteErrorResponse(error)
            }
        }

        // Infinite: Resume a session from a checkpoint (defaults to the
        // latest); a no-op success on an already-open session with no
        // explicit checkpointId (engine#266).
        router.post("/v1/infinite/sessions/:sessionID/resume") { [self] request, context -> Response in
            guard await ModuleRegistry.shared.isBundled("infinite") else {
                return moduleNotBundled("infinite")
            }
            let body: InfiniteResumeSessionRequest
            do {
                body = try await request.decode(
                    as: InfiniteResumeSessionRequest.self,
                    context: context
                )
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }

            do {
                let sessionID = try context.parameters.require("sessionID")
                let response = try await InfiniteEngine.shared.resume(sessionID: sessionID, request: body)
                return try jsonResponse(response)
            } catch let error as InfiniteError {
                return infiniteErrorResponse(error)
            }
        }

        // Infinite: Fork a checkpoint (defaults to the source session's
        // latest) into a brand-new, independent session. Does not
        // auto-resume the fork (engine#266).
        router.post("/v1/infinite/sessions/:sessionID/fork") { [self] request, context -> Response in
            guard await ModuleRegistry.shared.isBundled("infinite") else {
                return moduleNotBundled("infinite")
            }
            let body: InfiniteForkSessionRequest
            do {
                body = try await request.decode(
                    as: InfiniteForkSessionRequest.self,
                    context: context
                )
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }

            do {
                let sessionID = try context.parameters.require("sessionID")
                let response = try await InfiniteEngine.shared.fork(sessionID: sessionID, request: body)
                return try jsonResponse(response)
            } catch let error as InfiniteError {
                return infiniteErrorResponse(error)
            }
        }

        router.delete("/v1/infinite/sessions/:sessionID") { [self] _, context -> Response in
            guard await ModuleRegistry.shared.isBundled("infinite") else {
                return moduleNotBundled("infinite")
            }
            do {
                let sessionID = try context.parameters.require("sessionID")
                let response = try await InfiniteEngine.shared.deleteSession(id: sessionID)
                return try jsonResponse(response)
            } catch let error as InfiniteError {
                return infiniteErrorResponse(error)
            }
        }
        #endif
    }
}
