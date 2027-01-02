import AppleSTTModule
import EngineCore
import Foundation
import GrammarModule
import LLMModule
import OSLog
#if canImport(Qwen3ASR)
import Qwen3ASR
#endif
import STTModule
import VADModule
import YoozEngineClient
import YoozGuard

/// `EngineTransport` that serves the `YoozEngineClient` SDK surface by calling
/// the engine module actors directly — no loopback socket (epic #192 Phase 2).
///
/// Every non-Infinite REST route dispatches through the shared `EndpointTable`
/// (engine#225 Phase B), binding the exact same handler closures that
/// `APIServer` registers on the loopback router so both transports share one
/// implementation and cannot drift.
///
/// Reported as `unsupportedOperation`:
///   - **Streaming qwen3 preview** — non-causal encoder; use `/v1/stt/batch`.
///   - **Infinite** (`/v1/infinite/*`) — loopback-only (see `RouteParityAllowlist`).
public final class InProcessTransport: EngineTransport {
    /// Non-routable placeholder — there is no socket.
    public let baseURL = URL(string: "inprocess://engine")!
    public let port = 0

    private let host: EngineInProcessHost
    private let table: EndpointTable
    private let streamBackendFactory: (@Sendable (STTModule.STTLanguage, STTModule.AudioMode, STTContext?) -> InProcessSTTStreamSession.Backend)?
    private let logSink: (@Sendable (String) -> Void)?

    private static let sttLogger = Logger(subsystem: "live.yooz.engine", category: "xpc")

    /// Production endpoint table covering every converted spec in
    /// `EndpointSpecs.converted`. Pinned by `RouteParityTests`.
    static let endpointTable = makeEndpointTable(hooks: .none)

    private static let appleSTTBridge = AppleSTTBridge(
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

    private static func makeEndpointTable(hooks: STTBatchHooks) -> EndpointTable {
        var endpoints: [Endpoint] = [
            ModulesEndpoints.healthEndpoint { _ in
                let grammarReady = GrammarEngine.shared.isAvailable
                let llmReady = await TouchUpEngine.shared.isPreloaded
                let vadReady = await VADEngine.shared.isLoaded
                let sttReady = await YoozSTTEngine.shared.isCurrentBackendLoaded()
                return try WireResponse.json(HealthStatus(
                    status: "ok",
                    version: EngineConfig.version,
                    modules: ModuleStatus(
                        stt: sttReady,
                        llm: llmReady,
                        touchup: llmReady,
                        grammar: grammarReady,
                        vad: vadReady,
                        tts: false,
                        infinite: nil
                    )
                ))
            },
            ModulesEndpoints.modulesEndpoint(),
        ]
        endpoints += SessionEndpoints.endpoints()
        endpoints += LLMEndpoints.endpoints()
        endpoints += LLMEndpoints.guardEndpoints()
        endpoints += TouchUpEndpoints.pickerEndpoints()
        endpoints += GrammarEndpoints.endpoints()
        endpoints += VADEndpoints.endpoints()
        endpoints += STTEndpoints.endpoints(appleSTT: appleSTTBridge, hooks: hooks)
        endpoints += STTDownloadEndpoints.endpoints()
        endpoints += ModelManagementEndpoints.endpoints(
            activeSTTRepoDirName: { InProcessTransport.activeSTTRepoDirName() }
        )
        endpoints += EngineStateEndpoints.endpoints()
        return EndpointTable.trusted(endpoints)
    }

    public init(host: EngineInProcessHost = .shared) {
        self.host = host
        self.table = Self.endpointTable
        self.streamBackendFactory = nil
        self.logSink = nil
    }

    init(
        host: EngineInProcessHost = .shared,
        qwen3BatchRunner: (@Sendable ([Float], STTModule.STTLanguage) async throws -> ParakeetResult)? = nil,
        batchContextObserver: (@Sendable (BatchSTTCallArguments) async -> Void)? = nil,
        batchRunner: (@Sendable (BatchSTTCallArguments) async throws -> SDKTranscriptionResult)? = nil,
        streamBackendFactory: (@Sendable (STTModule.STTLanguage, STTModule.AudioMode, STTContext?) -> InProcessSTTStreamSession.Backend)? = nil,
        logSink: (@Sendable (String) -> Void)? = nil
    ) {
        self.host = host
        self.streamBackendFactory = streamBackendFactory
        self.logSink = logSink
        if qwen3BatchRunner == nil && batchContextObserver == nil && batchRunner == nil && logSink == nil {
            self.table = Self.endpointTable
        } else {
            self.table = Self.makeEndpointTable(hooks: STTBatchHooks(
                qwen3BatchRunner: qwen3BatchRunner,
                batchContextObserver: batchContextObserver,
                batchRunner: batchRunner,
                logSink: logSink
            ))
        }
    }

    private func emitSTTLog(_ message: String) {
        Self.sttLogger.log("\(message, privacy: .public)")
        logSink?(message)
    }

    /// Dispatch a request through the shared endpoint table, translating
    /// `WireError` to `YoozEngineError.serverError`.
    private func dispatchViaTable(
        _ method: RouteMethod, _ path: String, body: Data = Data()
    ) async throws -> Data? {
        guard let (endpoint, params) = table.match(
            method: method, path: route(path)
        ) else { return nil }
        do {
            let response = try await endpoint.handler(
                WireRequest(body: body, pathParameters: params, query: Self.query(of: path))
            )
            return response.body
        } catch let error as WireError {
            throw YoozEngineError.serverError(
                statusCode: error.status, code: error.code, message: error.message
            )
        } catch let error as GuardError {
            throw YoozEngineError.serverError(
                statusCode: error.httpStatus,
                code: error.wireCode,
                message: error.localizedDescription
            )
        }
    }

    private static func query(of path: String) -> String? {
        guard let q = path.firstIndex(of: "?") else { return nil }
        return String(path[path.index(after: q)...])
    }

    private func route(_ path: String) -> String {
        if let q = path.firstIndex(of: "?") {
            return String(path[..<q])
        }
        return path
    }

    /// Parse the `?wait` query flag from a concrete request path. Delegates to
    /// the single shared `EndpointTable.parseWaitQuery` implementation.
    static func parseWaitQuery(_ path: String) -> Bool {
        EndpointTable.parseWaitQuery(query(of: path))
    }

    /// Await `task`, converting `LoadDeadlineExceeded` into a typed
    /// `YoozEngineError` (`504 load_deadline_exceeded`).
    func awaitLoadOrTypedDeadline(
        _ task: Task<Void, Error>, deadlineSeconds: Double
    ) async throws {
        do {
            try await awaitLoadTask(task, deadlineSeconds: deadlineSeconds)
        } catch is LoadDeadlineExceeded {
            throw YoozEngineError.serverError(
                statusCode: 504, code: "load_deadline_exceeded",
                message: "STT model load did not complete within \(Int(deadlineSeconds))s"
            )
        }
    }

    public func connect() async throws {
        await host.bootstrap()
    }

    public func isReachable() async throws -> Bool {
        await host.bootstrap()
        return true
    }

    public func get(_ path: String) async throws -> Data {
        try await connect()
        if let tableResponse = try await dispatchViaTable(.get, path) {
            return tableResponse
        }
        throw YoozEngineError.unsupportedOperation(operation: "GET \(route(path))")
    }

    public func post(_ path: String, body: Data) async throws -> Data {
        try await connect()
        if let tableResponse = try await dispatchViaTable(.post, path, body: body) {
            return tableResponse
        }
        throw YoozEngineError.unsupportedOperation(operation: "POST \(route(path))")
    }

    public func delete(_ path: String) async throws -> Data {
        try await connect()
        if let tableResponse = try await dispatchViaTable(.delete, path) {
            return tableResponse
        }
        throw YoozEngineError.unsupportedOperation(operation: "DELETE \(route(path))")
    }

    @available(macOS 14.0, iOS 17.0, *)
    public func openEvents() async throws -> AsyncStream<EngineEvent> {
        try await connect()
        return await EngineEventBus.shared.subscribe()
    }

    @available(macOS 14.0, iOS 17.0, *)
    public func openSTTStream(language: String, mode: String) async throws -> any STTStreamSession {
        try await openSTTStream(language: language, mode: mode, context: nil)
    }

    @available(macOS 14.0, iOS 17.0, *)
    public func openSTTStream(
        language: String,
        mode: String,
        context: STTContext?
    ) async throws -> any STTStreamSession {
        try await connect()
        guard let lang = STTModule.STTLanguage.fromCode(language) else {
            throw YoozEngineError.serverError(
                statusCode: 400,
                code: "invalid_language",
                message: "Unknown STT language '\(language)'"
            )
        }
        let audioMode = STTModule.AudioMode(rawValue: mode) ?? .normal
        let validatedContext = context?.validated()
        emitSTTLog(
            Self.formatStreamOpenLogMessage(
                language: language,
                mode: audioMode,
                context: validatedContext
            )
        )

        if YoozSTTEngine.shared.currentBackend == .qwen3ASRPreview {
            throw YoozEngineError.unsupportedOperation(
                operation: "streaming qwen3 preview (non-causal encoder)"
            )
        }

        if let streamBackendFactory {
            return InProcessSTTStreamSession(
                backend: streamBackendFactory(lang, audioMode, validatedContext),
                initialContext: validatedContext,
                logSink: logSink
            )
        }

        switch YoozSTTEngine.shared.currentBackend {
        case .appleSTT:
            guard let appleLang = AppleSTTLanguage.from(rawCode: language) else {
                throw YoozEngineError.serverError(
                    statusCode: 400, code: "invalid_language",
                    message: "Language '\(language)' is not supported by Apple STT"
                )
            }
            do {
                try await AppleSTTEngine.shared.start(language: appleLang)
            } catch {
                throw Self.typedAppleSTTError(error)
            }
            return InProcessSTTStreamSession(
                backend: .apple(AppleSTTEngine.shared),
                initialContext: validatedContext,
                logSink: logSink
            )

        case .qwen3ASRPreview:
            throw YoozEngineError.unsupportedOperation(
                operation: "streaming qwen3 preview (non-causal encoder)"
            )

        case .parakeet, .fastConformer:
            await YoozSTTEngine.shared.awaitWarmupIfNeeded(
                deadlineSeconds: EngineConfig.modelLoadDeadlineSeconds
            )
            let task = await YoozSTTEngine.shared.enqueueLoad(language: lang) {
                try await YoozSTTEngine.shared.start(language: lang)
            }
            try await awaitLoadOrTypedDeadline(
                task, deadlineSeconds: EngineConfig.modelLoadDeadlineSeconds
            )
            guard let transcriber = YoozSTTEngine.shared.createBatchTranscriber(mode: audioMode) else {
                throw YoozEngineError.serverError(
                    statusCode: 503,
                    code: "stt_not_loaded",
                    message: "STT model failed to load for language '\(language)'"
                )
            }
            return InProcessSTTStreamSession(
                backend: .parakeet(transcriber),
                initialContext: validatedContext,
                logSink: logSink
            )
        }
    }

    // MARK: - Internal forwarding seams for tests

    static func resolvedBatchSTTCallArguments(from body: Data) throws -> BatchSTTCallArguments {
        do {
            return try STTEndpoints.resolvedBatchCallArguments(from: body)
        } catch let error as WireError {
            throw YoozEngineError.serverError(
                statusCode: error.status, code: error.code, message: error.message
            )
        } catch let error as GuardError {
            throw YoozEngineError.serverError(
                statusCode: error.httpStatus,
                code: error.wireCode,
                message: error.localizedDescription
            )
        }
    }

    static func resolvedTouchUpCallArguments(from body: Data) throws -> TouchUpCallArguments {
        do {
            return try TouchUpEndpoints.resolvedCallArguments(from: body)
        } catch let error as WireError {
            throw YoozEngineError.serverError(
                statusCode: error.status, code: error.code, message: error.message
            )
        } catch let error as GuardError {
            throw YoozEngineError.serverError(
                statusCode: error.httpStatus,
                code: error.wireCode,
                message: error.localizedDescription
            )
        }
    }

    static func formatBatchEnterLogMessage(
        samplesCount: Int,
        mode: STTModule.AudioMode,
        languageCode: String,
        aligned: Bool,
        context: STTContext?,
        biasingIntent: String? = nil
    ) -> String {
        STTEndpoints.formatBatchEnterLogMessage(
            samplesCount: samplesCount,
            mode: mode,
            languageCode: languageCode,
            aligned: aligned,
            context: context,
            biasingIntent: biasingIntent
        )
    }

    static func formatStreamOpenLogMessage(
        language: String,
        mode: STTModule.AudioMode,
        context: STTContext?
    ) -> String {
        let redactedContext = context?.description ?? "none"
        return "stt.stream.open language=\(language) mode=\(mode.rawValue) context=\(redactedContext)"
    }

    static func mapQwen3Error(_ error: Error) -> Error {
        if let engineError = error as? YoozEngineError {
            return engineError
        }
        let wire = STTEndpoints.mapSTTError(error, fallbackCode: "stt_qwen3_failed")
        return YoozEngineError.serverError(
            statusCode: wire.status, code: wire.code, message: wire.message
        )
    }

    /// The on-device refusal as a typed `serverError`, so its code survives the
    /// XPC boundary; any other error unchanged.
    static func typedAppleSTTError(_ error: Error) -> Error {
        guard let wire = AppleSTTEndpoints.onDeviceRefusal(for: error) else { return error }
        return YoozEngineError.serverError(
            statusCode: wire.status, code: wire.code, message: wire.message
        )
    }

    private static func activeSTTRepoDirName() -> String? {
        let engine = YoozSTTEngine.shared
        guard engine.currentBackend != .appleSTT,
              let hfID = engine.currentLanguage.huggingFaceID
        else { return nil }
        return ModelCacheDescriptor.hubRepoDirName(forHuggingFaceID: hfID)
    }
}

typealias BatchSTTCallArguments = STTModule.BatchSTTCallArguments
typealias TouchUpCallArguments = LLMModule.TouchUpCallArguments
