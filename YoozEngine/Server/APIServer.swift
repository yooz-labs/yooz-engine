#if canImport(AppleSTTModule)
import AppleSTTModule
#endif
import EngineCore
import Foundation
#if canImport(GrammarModule)
import GrammarModule
#endif
import Hummingbird
import HummingbirdWebSocket
#if canImport(InfiniteModule)
import InfiniteModule
#endif
#if canImport(LLMModule)
import LLMModule
#endif
import Logging
import NIOCore
#if canImport(STTModule)
import STTModule
#endif
#if canImport(VADModule)
import VADModule
#endif
// Explicit import needed only to spell the qualified
// `YoozEngineWire.LLMModelInfo` / `YoozEngineWire.TranscriptionResult` below
// — `LLMModule` has its own internal `LLMModelInfo` domain type and
// `STTModule` has its own internal `TranscriptionResult` domain type, so the
// bare names are ambiguous once those modules are imported alongside the
// wire types (`EngineCore`'s re-export). Unconditional (not gated behind
// `#if canImport(...)`) because `YoozEngineWire` has no build-variant
// exclusions, unlike `LLMModule`/`STTModule`.
import YoozEngineWire
import YoozGuard

/// Request context used by the HTTP router. The only material difference
/// from `BasicRequestContext` is the body-size limit: Hummingbird 2's
/// default is 2 MiB, which is below the JSON-encoded size of medium-long
/// audio chunks coming through `/v1/stt/batch`. Whisper sends Float
/// sample arrays serialized to JSON; ~17 s of 16 kHz audio is already
/// over 2 MiB, so the default rejected long recordings with 400
/// `invalid_request` before the handler ever ran (engine #111,
/// yooz-whisper #176). 64 MiB covers roughly 5 minutes of audio with
/// headroom for the alignment-token response payload.
///
/// A binary wire format would shrink the payload ~5× and remove the
/// JSON cost, but that's a coordinated protocol change deferred to a
/// later epic. For now we raise the ceiling.
struct YoozEngineRequestContext: RequestContext {
    /// Per-request upload ceiling, in bytes. Exposed as a constant so
    /// tests and clients can reason about the limit without hard-coding
    /// the number. See the type doc for the audio-duration rationale.
    static let maxUploadBytes: Int = 64 * 1024 * 1024

    var coreContext: CoreRequestContextStorage

    init(source: ApplicationRequestContextSource) {
        self.coreContext = .init(source: source)
    }

    var maxUploadSize: Int { Self.maxUploadBytes }
}

@MainActor
final class APIServer: ObservableObject {
    enum State: Equatable {
        case stopped
        case starting
        case running
        case stopping
        /// The server task terminated unexpectedly (non-cancellation error).
        /// UI may offer a "Restart Engine" affordance when in this state.
        case crashed
    }

    @Published var state: State = .stopped
    @Published var lastError: String?

    var isRunning: Bool { state == .running }

    var app: (any ApplicationProtocol)?
    var serverTask: Task<Void, any Error>?
    let logger = Logging.Logger(label: "live.yooz.engine.server")

    /// Active STT backend selection. Defaulted lazily from the bundled modules
    /// when the server starts: full/whisper → `.parakeet`, lite → `.appleSTT`.
    /// `POST /v1/stt/engine` updates this; `/v1/stt/batch` and the WebSocket
    /// router consult it to route requests. See `AppleSTT + Lite Variant`
    /// section of `.context/phase5_epic.md`.
    var currentSTTEngine: STTEngineCode = APIServer.defaultSTTEngine()

    /// Cancels the currently-running WebSocket STT session, if any. The WS
    /// handler stores a cancel closure here on config; a `POST /v1/stt/engine`
    /// switch invokes it to close the socket before the new engine takes over.
    var sttStreamCancel: (@Sendable () -> Void)?

    /// Posted when the running server task terminates with a non-cancellation
    /// error. The `userInfo` carries the localized error string under
    /// `APIServer.crashErrorKey`.
    static let crashedNotification = Notification.Name("live.yooz.engine.server.crashed")
    static let crashErrorKey = "error"

    /// Module teardown watchdog: if module unloads don't complete in this
    /// interval we log, cancel the task, and force the state to `.stopped`
    /// so the user isn't stuck in `.stopping` forever.
    let stopWatchdogSeconds: UInt64 = 5

    // MARK: - Helpers

    nonisolated func errorResponse(
        status: HTTPResponse.Status,
        message: String,
        code: String
    ) -> Response {
        let body = (try? JSONEncoder().encode(ErrorResponse(error: message, code: code))) ?? Data()
        return Response(
            status: status,
            headers: [.contentType: "application/json"],
            body: .init(byteBuffer: ByteBuffer(data: body))
        )
    }

    /// HTTP 501 response for routes whose backing module isn't linked into
    /// this build variant. See A4 / #28.
    ///
    /// The body follows `ModuleNotBundledResponse`: `error`, `code`, `module`.
    /// Clients switch on `code == "module_not_bundled"` and use `module` to
    /// identify which capability is missing; the `error` string carries the
    /// build-variant name for humans.
    nonisolated func moduleNotBundled(_ module: String) -> Response {
        let payload = ModuleNotBundledResponse(
            module: module,
            buildVariant: BuildVariant.current.rawValue
        )
        let body = (try? JSONEncoder().encode(payload)) ?? Data()
        return Response(
            status: .notImplemented,
            headers: [.contentType: "application/json"],
            body: .init(byteBuffer: ByteBuffer(data: body))
        )
    }

    /// Register every entry of a typed endpoint table (engine#225 Phase B)
    /// on the Hummingbird router through one generic adapter: collect the
    /// body, capture the spec's `:name` path parameters, invoke the shared
    /// `WireHandler`, and map the `WireResponse` / `WireError` back onto the
    /// HTTP surface. `WireError` renders as the standard
    /// `{"error": message, "code": code}` body — byte-identical to what the
    /// hand-written registrations these replace produced via
    /// `errorResponse`.
    private nonisolated func register(
        _ table: EndpointTable,
        on router: Router<YoozEngineRequestContext>
    ) {
        for endpoint in table.endpoints {
            let spec = endpoint.spec
            let handler = endpoint.handler
            let adapter: @Sendable (
                Request, YoozEngineRequestContext
            ) async throws -> Response = { [self] request, context in
                // Body collection and parameter extraction get their own
                // catch: a failure here (oversized body past
                // `maxUploadSize` — `NIOTooManyBytesError`, the engine#111
                // bug class — or a router/parameter mismatch) must render
                // as the structured 400 `invalid_request` body the
                // pre-table routes produced via their decode catch, never
                // as a bare framework error. Kept separate from the
                // handler's own errors below so a handler-internal failure
                // is not mislabeled as a bad request.
                let buffer: ByteBuffer
                do {
                    buffer = try await request.body.collect(
                        upTo: context.maxUploadSize
                    )
                } catch {
                    return errorResponse(
                        status: .badRequest,
                        message: "Invalid request body: \(error.localizedDescription)",
                        code: "invalid_request"
                    )
                }
                var parameters: [String: String] = [:]
                do {
                    for name in spec.parameterNames {
                        parameters[name] = try context.parameters.require(name)
                    }
                } catch {
                    return errorResponse(
                        status: .badRequest,
                        message: "Invalid request: \(error.localizedDescription)",
                        code: "invalid_request"
                    )
                }
                do {
                    let wire = try await handler(WireRequest(
                        body: Data(buffer: buffer),
                        pathParameters: parameters,
                        query: request.uri.query
                    ))
                    // Only a 204 is status-only by contract
                    // (`WireResponse.noContent`); every other wire response
                    // carries a JSON body, so it always gets the
                    // content-type header.
                    guard wire.status != 204 else {
                        return Response(status: .noContent)
                    }
                    return Response(
                        status: .init(code: wire.status),
                        headers: [.contentType: "application/json"],
                        body: .init(byteBuffer: ByteBuffer(data: wire.body))
                    )
                } catch let error as WireError {
                    return errorResponse(
                        status: .init(code: error.status),
                        message: error.message,
                        code: error.code
                    )
                } catch let error as GuardError {
                    return errorResponse(
                        status: .init(code: error.httpStatus),
                        message: error.localizedDescription,
                        code: error.wireCode
                    )
                }
            }
            let path = RouterPath(spec.path)
            switch spec.method {
            case .get:
                router.get(path, use: adapter)
            case .post:
                router.post(path, use: adapter)
            case .delete:
                router.delete(path, use: adapter)
            case .websocket:
                preconditionFailure(
                    "WebSocket routes are not table-dispatchable: \(spec.key)"
                )
            }
        }
    }

    nonisolated func jsonResponse<T: Encodable>(
        _ value: T,
        status: HTTPResponse.Status = .ok
    ) throws -> Response {
        let data = try JSONEncoder().encode(value)
        return Response(
            status: status,
            headers: [.contentType: "application/json"],
            body: .init(byteBuffer: ByteBuffer(data: data))
        )
    }

    // MARK: - Variant-aware EndpointTable builders

    private func llmTableEndpoints() -> [Endpoint] {
        #if canImport(LLMModule)
        var endpoints: [Endpoint] = LLMEndpoints.endpoints()
        endpoints += LLMEndpoints.guardEndpoints()
        endpoints += TouchUpEndpoints.pickerEndpoints()
        endpoints += ModelManagementEndpoints.endpoints(
            activeSTTRepoDirName: { Self.activeSTTRepoDirName() }
        )
        endpoints += EngineStateEndpoints.endpoints()
        return endpoints
        #else
        return EndpointTable.moduleNotBundledEndpoints([
            EndpointSpecs.llmGenerate,
            EndpointSpecs.llmModels,
            EndpointSpecs.llmStatus,
            EndpointSpecs.llmSetModel,
            EndpointSpecs.llmPreload,
            EndpointSpecs.llmUnload,
            EndpointSpecs.llmClearCache,
            EndpointSpecs.touchUp,
            EndpointSpecs.touchUpModels,
            EndpointSpecs.touchUpSetModel,
            EndpointSpecs.touchUpDownload,
            EndpointSpecs.touchUpCancelDownload,
            EndpointSpecs.touchUpPrewarm,
            EndpointSpecs.modelsInventory,
            EndpointSpecs.modelsDelete,
            EndpointSpecs.modelsCleanup,
            EndpointSpecs.engineState,
            EndpointSpecs.guardChat,
            EndpointSpecs.guardScrub,
            EndpointSpecs.guardStatus,
        ], module: "llm")
        #endif
    }

    private func grammarTableEndpoints() -> [Endpoint] {
        #if canImport(GrammarModule)
        return GrammarEndpoints.endpoints()
        #else
        return EndpointTable.moduleNotBundledEndpoints(
            [EndpointSpecs.grammarCheck], module: "grammar"
        )
        #endif
    }

    private func vadTableEndpoints() -> [Endpoint] {
        #if canImport(VADModule)
        return VADEndpoints.endpoints()
        #else
        return EndpointTable.moduleNotBundledEndpoints(
            [EndpointSpecs.vadDetect], module: "vad"
        )
        #endif
    }

    private func sttTableEndpoints() -> [Endpoint] {
        #if canImport(STTModule)
        let appleBridge: AppleSTTBridge?
        #if canImport(AppleSTTModule)
        appleBridge = AppleSTTBridge(
            status: { try await AppleSTTEndpoints.status() },
            load: { try await AppleSTTEndpoints.load(languageCode: $0) },
            batch: { samples, languageCode, aligned, context in
                try await AppleSTTEndpoints.batch(
                    samples: samples,
                    languageCode: languageCode,
                    aligned: aligned,
                    context: context
                )
            }
        )
        #else
        appleBridge = nil
        #endif

        var endpoints = STTEndpoints.endpoints(
            appleSTT: appleBridge,
            onBackendChanged: { [weak self] backend in
                await MainActor.run {
                    switch backend {
                    case .parakeet, .qwen3ASRPreview:
                        self?.currentSTTEngine = .parakeet
                    case .fastConformer:
                        self?.currentSTTEngine = .fastConformer
                    case .appleSTT:
                        self?.currentSTTEngine = .appleSTT
                    }
                    self?.sttStreamCancel?()
                }
            }
        )
        endpoints += STTDownloadEndpoints.endpoints()
        return endpoints
        #elseif canImport(AppleSTTModule)
        var endpoints = AppleSTTEndpoints.liteEndpoints(
            onBackendSelected: { [weak self] in
                await MainActor.run {
                    self?.currentSTTEngine = .appleSTT
                    self?.sttStreamCancel?()
                }
            }
        )
        endpoints += EndpointTable.moduleNotBundledEndpoints(
            [EndpointSpecs.sttDownload, EndpointSpecs.sttCancelDownload],
            module: "stt"
        )
        return endpoints
        #else
        return EndpointTable.moduleNotBundledEndpoints([
            EndpointSpecs.sttEngine,
            EndpointSpecs.sttSetEngine,
            EndpointSpecs.sttLanguages,
            EndpointSpecs.sttStatus,
            EndpointSpecs.sttLoad,
            EndpointSpecs.sttBatch,
            EndpointSpecs.sttDownload,
            EndpointSpecs.sttCancelDownload,
        ], module: "stt")
        #endif
    }

    private nonisolated func healthWireResponse() async throws -> WireResponse {
        let detail = await ModuleEagerLoader.shared.snapshot()
        #if canImport(LLMModule)
        let llmLoaded = await TouchUpEngine.shared.isLightModelLoaded
        let touchupReady = await TouchUpEngine.shared.isPreloaded
        #else
        let llmLoaded = false
        let touchupReady = false
        #endif
        #if canImport(GrammarModule)
        let grammarAvailable = GrammarEngine.shared.isAvailable
        #else
        let grammarAvailable = false
        #endif
        #if canImport(VADModule)
        let vadLoaded = await VADEngine.shared.isLoaded
        #else
        let vadLoaded = false
        #endif
        #if canImport(STTModule)
        let sttLoaded = YoozSTTEngine.shared.isRunning
        #elseif canImport(AppleSTTModule)
        let sttLoaded = await AppleSTTEngine.shared.isLoaded
        #else
        let sttLoaded = false
        #endif
        #if canImport(InfiniteModule)
        let infiniteLoaded = await InfiniteEngine.shared.isLoaded
        #else
        let infiniteLoaded = false
        #endif

        func isReady(_ id: ModuleID, fallback: Bool) -> Bool {
            if detail[id.rawValue]?.state == .ready { return true }
            return fallback
        }

        return try WireResponse.json(HealthResponse(
            status: "ok",
            version: EngineConfig.version,
            modules: EngineModules(
                stt: isReady(.stt, fallback: sttLoaded),
                llm: isReady(.llm, fallback: llmLoaded),
                touchup: isReady(.touchup, fallback: touchupReady),
                grammar: isReady(.grammar, fallback: grammarAvailable),
                vad: isReady(.vad, fallback: vadLoaded),
                tts: isReady(.tts, fallback: false),
                infinite: infiniteLoaded,
                detail: detail
            )
        ))
    }

    // MARK: - HTTP Router

    /// Build a router for testing without spinning up the full server
    /// task. Used by HTTP integration tests that exercise the route
    /// handlers via `Application.test(.router) { ... }`.
    func makeTestRouter() -> Router<YoozEngineRequestContext> {
        buildRouter()
    }

    /// Build a WebSocket router for testing.
    func makeTestWebSocketRouter() -> Router<BasicWebSocketRequestContext> {
        buildWebSocketRouter()
    }

    // Route-parity comment contract (#223): every `router.get/post/delete(...)`
    // registration below, plus `wsRouter.ws(...)` in `buildWebSocketRouter()`,
    // MUST have a matching entry in `RouteManifest.all` (EngineCore,
    // `Sources/EngineCore/RouteManifest.swift`). That manifest is what
    // `RouteParityTests` (Tests/YoozEngineInProcessTests) walks to assert every
    // non-allowlisted route is reachable through `InProcessTransport` — so a
    // route added here without a manifest entry silently escapes that check.
    // This is a hand-kept contract, not an automated one: the app-target half
    // (asserting this router's registrations against the manifest) needs the
    // app-hosted Xcode test target and is blocked on #105 / #202. Keep the two
    // lists in sync by hand until that lands.
    func buildRouter() -> Router<YoozEngineRequestContext> {
        let router = Router(context: YoozEngineRequestContext.self)

        // All non-Infinite REST routes dispatch through the shared typed
        // `EndpointTable` (engine#225 Phase B), accumulated with explicit `+=`
        // steps so Swift type-checking stays fast across every build variant.
        var trustedEndpoints: [Endpoint] = [
            ModulesEndpoints.healthEndpoint { [self] _ in
                try await self.healthWireResponse()
            },
            ModulesEndpoints.modulesEndpoint(),
        ]
        trustedEndpoints += SessionEndpoints.endpoints()
        trustedEndpoints += llmTableEndpoints()
        trustedEndpoints += grammarTableEndpoints()
        trustedEndpoints += vadTableEndpoints()
        trustedEndpoints += sttTableEndpoints()
        register(EndpointTable.trusted(trustedEndpoints), on: router)

        registerInfiniteRoutes(on: router)

        return router
    }
}

// MARK: - STT Engine selector

/// Server-side mirror of `STTEngineType` in the client SDK. Kept separate so
/// the server target doesn't import `YoozEngineClient` (client depends on
/// server, not the other way around). Raw values match the SDK so JSON
/// encode/decode is round-trip compatible.
enum STTEngineCode: String, Codable, Sendable {
    case parakeet
    case fastConformer = "fast_conformer"
    case appleSTT = "apple_stt"

    var isMLXBacked: Bool {
        switch self {
        case .parakeet, .fastConformer: return true
        case .appleSTT: return false
        }
    }

    /// `true` when the backend performs its own endpointing. Pure — kept off
    /// `APIServer` so the `@MainActor`-isolated router helpers don't need to
    /// `await` just to read a capability flag.
    var hasBuiltInVAD: Bool {
        switch self {
        case .parakeet, .fastConformer: return false
        case .appleSTT: return true
        }
    }
}

/// Wire body for `POST /v1/stt/engine`.
struct STTEngineSwitchServerRequest: Decodable, Sendable {
    let engine: STTEngineCode
}

/// Wire body for `GET /v1/stt/engine`.
struct STTEngineServerResponse: Encodable, Sendable {
    let current: STTEngineCode
    let available: [STTEngineCode]
    let hasBuiltInVAD: Bool
}

extension APIServer {
    /// Default backend for a fresh server. Preference order:
    /// 1. `.parakeet` when MLX STT is linked (full/whisper),
    /// 2. `.appleSTT` when the Apple module is linked but MLX isn't (lite).
    /// 3. `.parakeet` as a last resort (will 501 at call time — caller will
    ///    see the module_not_bundled response from the route handler).
    nonisolated static func defaultSTTEngine() -> STTEngineCode {
        #if canImport(STTModule)
        return .parakeet
        #elseif canImport(AppleSTTModule)
        return .appleSTT
        #else
        return .parakeet
        #endif
    }

    /// STT backends linked into this build variant, in a stable order.
    nonisolated static func availableSTTEngines() -> [STTEngineCode] {
        var out: [STTEngineCode] = []
        #if canImport(STTModule)
        out.append(.parakeet)
        out.append(.fastConformer)
        #endif
        #if canImport(AppleSTTModule)
        out.append(.appleSTT)
        #endif
        return out
    }

    /// Hub directory name of the currently-active STT model, or `nil` when the
    /// active backend has no HuggingFace footprint (Apple Speech) or STT isn't
    /// bundled. The only HF-backed STT family is Parakeet TDT; deriving the dir
    /// from the active language's `huggingFaceID` keeps this in lockstep with the
    /// downloader without a second mapping. Used to protect the active model from
    /// deletion and to flag it `isActive` in the inventory.
    nonisolated static func activeSTTRepoDirName() -> String? {
        #if canImport(STTModule)
        let engine = YoozSTTEngine.shared
        guard engine.currentBackend != .appleSTT,
              let hfID = engine.currentLanguage.huggingFaceID
        else { return nil }
        return ModelCacheDescriptor.hubRepoDirName(forHuggingFaceID: hfID)
        #else
        return nil
        #endif
    }

    #if canImport(LLMModule)
    nonisolated static func infoEntry(
        for modelType: LLMModelType,
        loaded: Bool
    ) -> YoozEngineWire.LLMModelInfo {
        LLMEndpoints.infoEntry(for: modelType, loaded: loaded)
    }

    nonisolated static func buildLLMModelsResponse() async -> LLMModelsResponse {
        await LLMEndpoints.buildModelsResponse()
    }
    #endif
}
