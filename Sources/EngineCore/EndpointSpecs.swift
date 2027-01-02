// EndpointSpecs.swift
// EngineCore
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// The single declaration of every REST route's wire location (engine#225
/// Phase B). `RouteManifest.all` is a projection of this catalog (plus the
/// one WebSocket route, which is not REST-dispatchable — see
/// `RouteManifest`), so adding, removing, or renaming a route happens HERE
/// and nowhere else.
///
/// Split into `converted` (routes whose handler is also declared once, as a
/// table `Endpoint` both transports derive from) and `legacy` (routes still
/// hand-implemented per transport — `APIServer` registration + the
/// `InProcessTransport` switch). The Phase B conversion moves specs from
/// `legacy` to `converted` family by family; the remaining-work list lives
/// on engine#225.
public enum EndpointSpecs {
    // MARK: - Converted (table-dispatched on both transports)

    // Health & module manifest — handlers in `ModulesEndpoints` (EngineCore).
    public static let health = EndpointSpec(.get, "/v1/health")
    public static let modules = EndpointSpec(.get, "/v1/modules")

    // Session family — handlers in `SessionEndpoints` (EngineCore).
    public static let sessionBegin = EndpointSpec(.post, "/v1/session/begin")
    public static let sessionEnd = EndpointSpec(.post, "/v1/session/end")

    // LLM family — handlers in `LLMEndpoints` (LLMModule).
    public static let llmGenerate = EndpointSpec(.post, "/v1/llm/generate")
    public static let llmModels = EndpointSpec(.get, "/v1/llm/models")
    public static let llmStatus = EndpointSpec(.get, "/v1/llm/status")
    public static let llmSetModel = EndpointSpec(.post, "/v1/llm/model")
    public static let llmPreload = EndpointSpec(.post, "/v1/llm/preload")
    public static let llmUnload = EndpointSpec(.post, "/v1/llm/unload")
    public static let llmClearCache = EndpointSpec(.post, "/v1/llm/clear-cache")

    // TouchUp family — handlers in `TouchUpEndpoints` (LLMModule).
    public static let touchUp = EndpointSpec(.post, "/v1/touchup")
    public static let touchUpModels = EndpointSpec(.get, "/v1/touchup/models")
    public static let touchUpSetModel = EndpointSpec(.post, "/v1/touchup/model")
    // Explicit download / cancel, decoupled from the active selection
    // (engine#288 slice 2): a consumer's Download button fetches weights
    // without switching models; Cancel aborts an in-flight download.
    public static let touchUpDownload = EndpointSpec(.post, "/v1/touchup/download")
    public static let touchUpCancelDownload = EndpointSpec(.post, "/v1/touchup/download/cancel")
    // TouchUp prefix KV prewarm (ENG-602).
    public static let touchUpPrewarm = EndpointSpec(.post, "/v1/touchup/prewarm")

    // Grammar & VAD families — handlers in `GrammarEndpoints` / `VADEndpoints`.
    public static let grammarCheck = EndpointSpec(.post, "/v1/grammar/check")
    public static let vadDetect = EndpointSpec(.post, "/v1/vad/detect")

    // STT family — handlers in `STTEndpoints` / `STTDownloadEndpoints` (STTModule)
    // and `AppleSTTEndpoints` (AppleSTTModule fallback on Lite).
    public static let sttEngine = EndpointSpec(.get, "/v1/stt/engine")
    public static let sttSetEngine = EndpointSpec(.post, "/v1/stt/engine")
    public static let sttLanguages = EndpointSpec(.get, "/v1/stt/languages")
    public static let sttStatus = EndpointSpec(.get, "/v1/stt/status")
    public static let sttLoad = EndpointSpec(.post, "/v1/stt/load")
    public static let sttBatch = EndpointSpec(.post, "/v1/stt/batch")
    // STT explicit download / cancel (engine#291), the speech-side twin of
    // the touch-up pair above. Table-registered so BOTH transports carry
    // them — a hand-registered APIServer route would be loopback-only and
    // silently missing in an XPC-packaged consumer app.
    public static let sttDownload = EndpointSpec(.post, "/v1/stt/download")
    public static let sttCancelDownload = EndpointSpec(.post, "/v1/stt/download/cancel")

    // Model-management family — handlers in `ModelManagementEndpoints`
    // (LLMModule; the one STT-owned input is injected).
    public static let modelsInventory = EndpointSpec(.get, "/v1/models")
    public static let modelsDelete = EndpointSpec(.delete, "/v1/models/:id")
    public static let modelsCleanup = EndpointSpec(.post, "/v1/models/cleanup")

    // Engine state family (engine#226) — handlers in `EngineStateEndpoints`
    // (LLMModule; today's only contributor is the TouchUp picker). `/v1/events`
    // is NOT here: it is a WebSocket upgrade, not a REST body, so it is not
    // table-dispatchable — see `RouteManifest`'s manual entry, mirroring
    // `/v1/stt/stream`.
    public static let engineState = EndpointSpec(.get, "/v1/state")

    // Yooz Guard family — zero-trust secret scrubber + harmonized provider chat.
    public static let guardChat = EndpointSpec(.post, "/v1/guard/chat")
    public static let guardScrub = EndpointSpec(.post, "/v1/guard/scrub")
    public static let guardStatus = EndpointSpec(.get, "/v1/guard/status")

    /// Every converted spec. Transport bindings (`APIServer.buildRouter`,
    /// `InProcessTransport`'s table) must cover exactly this set —
    /// `EndpointTableTests` pins the table side.
    public static let converted: [EndpointSpec] = [
        health, modules,
        sessionBegin, sessionEnd,
        llmGenerate, llmModels, llmStatus, llmSetModel, llmPreload, llmUnload, llmClearCache,
        touchUp, touchUpModels, touchUpSetModel,
        touchUpDownload, touchUpCancelDownload,
        touchUpPrewarm,
        grammarCheck, vadDetect,
        sttEngine, sttSetEngine, sttLanguages, sttStatus, sttLoad, sttBatch,
        sttDownload, sttCancelDownload,
        modelsInventory, modelsDelete, modelsCleanup,
        engineState,
        guardChat, guardScrub, guardStatus,
    ]

    // MARK: - Legacy (loopback-only Infinite routes)

    // Internal: `legacy` and `all` are read only inside EngineCore (the
    // `RouteManifest` projection) and by `EngineCoreTests` via `@testable`;
    // only `converted` is a cross-module contract (the transport bindings).
    static let legacy: [EndpointSpec] = [
        EndpointSpec(.get, "/v1/infinite/models"),
        EndpointSpec(.post, "/v1/infinite/model"),
        EndpointSpec(.get, "/v1/infinite/status"),
        EndpointSpec(.get, "/v1/infinite/sessions"),
        EndpointSpec(.post, "/v1/infinite/sessions"),
        EndpointSpec(.get, "/v1/infinite/sessions/:sessionID"),
        EndpointSpec(.post, "/v1/infinite/sessions/:sessionID/append"),
        EndpointSpec(.post, "/v1/infinite/sessions/:sessionID/generate"),
        EndpointSpec(.post, "/v1/infinite/sessions/:sessionID/checkpoint"),
        EndpointSpec(.post, "/v1/infinite/sessions/:sessionID/resume"),
        EndpointSpec(.post, "/v1/infinite/sessions/:sessionID/fork"),
        EndpointSpec(.delete, "/v1/infinite/sessions/:sessionID"),
    ]

    /// The full REST surface, converted + legacy.
    static let all: [EndpointSpec] = converted + legacy
}
