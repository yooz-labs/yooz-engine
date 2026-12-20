#if canImport(AppleSTTModule)
import AppleSTTModule
#endif
import EngineCore
import Foundation
#if canImport(GrammarModule)
import GrammarModule
#endif
import HuggingFace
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
import os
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

private let cadenceLogger = os.Logger(subsystem: "live.yooz.engine", category: "stt-cadence")
private let loadEndpointLogger = os.Logger(
    subsystem: "live.yooz.engine", category: "load-endpoints"
)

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

    private var app: (any ApplicationProtocol)?
    private var serverTask: Task<Void, any Error>?
    let logger = Logging.Logger(label: "live.yooz.engine.server")

    /// Active STT backend selection. Defaulted lazily from the bundled modules
    /// when the server starts: full/whisper → `.parakeet`, lite → `.appleSTT`.
    /// `POST /v1/stt/engine` updates this; `/v1/stt/batch` and the WebSocket
    /// router consult it to route requests. See `AppleSTT + Lite Variant`
    /// section of `.context/phase5_epic.md`.
    private var currentSTTEngine: STTEngineCode = APIServer.defaultSTTEngine()

    /// Cancels the currently-running WebSocket STT session, if any. The WS
    /// handler stores a cancel closure here on config; a `POST /v1/stt/engine`
    /// switch invokes it to close the socket before the new engine takes over.
    private var sttStreamCancel: (@Sendable () -> Void)?

    /// Posted when the running server task terminates with a non-cancellation
    /// error. The `userInfo` carries the localized error string under
    /// `APIServer.crashErrorKey`.
    static let crashedNotification = Notification.Name("live.yooz.engine.server.crashed")
    static let crashErrorKey = "error"

    /// Module teardown watchdog: if module unloads don't complete in this
    /// interval we log, cancel the task, and force the state to `.stopped`
    /// so the user isn't stuck in `.stopping` forever.
    private let stopWatchdogSeconds: UInt64 = 5

    // MARK: - Lifecycle

    func start() async throws {
        // Allow starting from `.stopped` OR `.crashed` (recovery path).
        guard state == .stopped || state == .crashed else { return }
        state = .starting
        lastError = nil

        let port = EngineConfig.port
        let host = EngineConfig.host

        // Pre-check the port. A `bind()` + catch-EADDRINUSE probe is
        // cheaper, has no race with a task-group (which previously
        // dead-locked on `task.value` since Hummingbird's `run()` never
        // returns on the happy path), and gives us a distinct error
        // before we spend the cost of spinning up the router.
        //
        // There's a TOCTOU window between this check and Hummingbird
        // binding the port — but the failure mode we care about (a
        // stale engine from a previous run still holding the port) is
        // persistent, not transient, so the race in practice is a
        // non-issue.
        if PortDiagnostics.isPortInUse(port) {
            let pid = PortDiagnostics.pidHoldingPort(port)
            state = .stopped
            let startError = ServerStartError.portInUse(port: port, pid: pid)
            lastError = startError.errorDescription
            logger.error("Cannot start: port \(port) already in use (pid=\(pid.map(String.init) ?? "unknown"))")
            throw startError
        }

        let httpRouter = buildRouter()
        let wsRouter = buildWebSocketRouter()

        let app = Application(
            router: httpRouter,
            server: .http1WebSocketUpgrade(webSocketRouter: wsRouter),
            configuration: .init(
                address: .hostname(host, port: port),
                serverName: "YoozEngine/\(EngineConfig.version)"
            ),
            logger: logger
        )

        self.app = app

        let task: Task<Void, any Error> = Task { [weak self] in
            do {
                try await app.run()
            } catch is CancellationError {
                // Expected during stop(). Swallow + return normally.
                return
            } catch {
                // Propagate everything else; the crash watcher reads
                // this via `await task.value`.
                throw error
            }
        }
        self.serverTask = task

        // Verify Hummingbird actually came up. A short probe loop of
        // `/v1/health`; per-attempt timeout of 0.5s, up to ~2s total.
        do {
            try await APIServer.waitForHealthy(host: host, port: port)
        } catch {
            // Health probe failed. Cancel the task (it'll exit on the
            // next NIO event) and surface the most informative error.
            task.cancel()
            serverTask = nil
            self.app = nil
            state = .stopped

            // If the task died with a bind-error during our wait we
            // can still surface EADDRINUSE here. `Task.result` is
            // awaited with a brief deadline to avoid hanging if the
            // server is still coming up — we've already cancelled it.
            let observedError = await Self.observeTaskExit(task, deadlineMs: 500)
            if let observed = observedError, PortDiagnostics.isAddressInUse(observed) {
                let pid = PortDiagnostics.pidHoldingPort(port)
                let startError = ServerStartError.portInUse(port: port, pid: pid)
                lastError = startError.errorDescription
                throw startError
            }

            if let startError = error as? ServerStartError {
                lastError = startError.errorDescription
                throw startError
            }
            let wrapped = ServerStartError.failedToBind(error.localizedDescription)
            lastError = wrapped.errorDescription
            throw wrapped
        }

        // Watch the running task for unexpected termination.
        installCrashWatcher(for: task)

        state = .running
        logger.info("Yooz Engine started on \(EngineConfig.host):\(EngineConfig.port)")

        // Always apply variant gating so the snapshot reflects the
        // active build variant (e.g. VAD `unavailable` on whisper)
        // even when eager-load is disabled in tests. This is cheap
        // (touches the readiness map only); no module loads run.
        await ModuleEagerLoader.shared.markVariantUnavailableModules(
            variant: EngineConfig.variant
        )

        // Kick off the variant-aware module eager-load so modules
        // are primed by the time thin clients hit them. The kickoff
        // itself is non-blocking — it spawns a background TaskGroup
        // and returns immediately, so the server is fully responsive
        // while loads run.
        //
        // Tying this to `start()` (rather than only to the app's
        // `applicationDidFinishLaunching` hook) makes the menu Stop
        // -> Start path symmetric: `stop()` resets the loader,
        // `start()` re-kicks. Without this, a second `start()`
        // would leave every module in the previous run's terminal
        // state while the underlying engines are unloaded.
        //
        // Disabled in test runs (`EngineConfig.eagerLoadOnLaunch`
        // checks for XCTest env vars) so route tests boot fast and
        // don't pay the model-fetch cost.
        if EngineConfig.eagerLoadOnLaunch {
            await ModuleEagerLoader.shared.kickoff(
                variant: EngineConfig.variant
            )
        }
    }

    func stop() async {
        guard state == .running || state == .crashed else { return }
        state = .stopping

        // Run module teardown as a detached task. Structured-concurrency
        // task groups don't help here because the module unloads
        // (`YoozSTTEngine.stop`, `TouchUpEngine.unload`, etc.) don't
        // check for Task cancellation — calling `group.cancelAll()`
        // would not unblock them, so `stop()` would still be pinned
        // waiting for the teardown child to return. Instead we signal
        // completion through an actor flag and poll with a bounded
        // deadline. If the deadline passes first we log and move on;
        // the detached task keeps running until it completes or the
        // process exits.
        let completionFlag = TeardownCompletionFlag()
        let logger = self.logger
        Task.detached {
            await Self.performTeardown(logger: logger)
            await completionFlag.markDone()
        }

        let deadlineNs = stopWatchdogSeconds * 1_000_000_000
        let pollNs: UInt64 = 100_000_000  // 100 ms
        var elapsedNs: UInt64 = 0
        while elapsedNs < deadlineNs {
            if await completionFlag.isDone { break }
            try? await Task.sleep(nanoseconds: pollNs)
            elapsedNs += pollNs
        }
        if await !completionFlag.isDone {
            logger.error(
                "Module teardown exceeded \(stopWatchdogSeconds)s watchdog; forcing server shutdown"
            )
        }

        // Reset the eager loader so a subsequent `start()` (e.g. the
        // user toggled Stop -> Start from the menu bar) re-runs the
        // load policy against the now-unloaded modules. Without this
        // reset, the second start would leave the loader thinking
        // every module is `ready` (its last terminal state) while
        // the underlying modules are actually unloaded — health
        // would lie until the user hit each route.
        await ModuleEagerLoader.shared.reset()

        serverTask?.cancel()
        _ = await serverTask?.result
        serverTask = nil
        app = nil

        state = .stopped
        logger.info("Yooz Engine stopped")
    }

    /// One-shot "done" flag consumed by the stop() watchdog. The
    /// detached teardown task sets it; `stop()` polls it.
    private actor TeardownCompletionFlag {
        private(set) var isDone: Bool = false
        func markDone() { isDone = true }
    }

    /// Tear down the engine and start it again. Used by the "Restart
    /// Engine" menu item after a crash, or by operators in response to
    /// a stuck server. Idempotent: if already running it stops first.
    func restart() async throws {
        if state == .running || state == .crashed {
            await stop()
        }
        try await start()
    }

    // MARK: - Lifecycle helpers

    /// Module teardown in a well-defined order: STT → AppleSTT → LLM → VAD.
    /// Each step is independently isolated so one module failing cannot
    /// starve the others. The `canImport` guards let slim variants (e.g.
    /// Lite, which drops MLX STT) compile without pulling the absent module.
    ///
    /// `static` + `nonisolated` so `Task.detached` in `stop()` can call
    /// it without capturing the MainActor-isolated instance. Logger is
    /// `Sendable` (swift-log) and is the only state required.
    nonisolated private static func performTeardown(logger: Logging.Logger) async {
        // Stop the MLX STT engine to free GPU memory
        #if canImport(STTModule)
        YoozSTTEngine.shared.stop()
        #endif

        // Release the Apple STT backend reference (no model weights to free)
        #if canImport(AppleSTTModule)
        await AppleSTTEngine.shared.stop()
        #endif

        // Unload LLM models to free GPU memory
        await TouchUpEngine.shared.unload()

        // Reset VAD hidden/cell state to free memory
        #if canImport(VADModule)
        do {
            try await VADEngine.shared.reset()
        } catch {
            logger.error("Failed to reset VAD state: \(error)")
        }
        #endif
    }

    /// Spawn a background watcher that waits for `task` to terminate.
    /// If termination is due to a non-cancellation error and the server
    /// was in `.running`, flip to `.crashed` and post the notification.
    private func installCrashWatcher(for task: Task<Void, any Error>) {
        Task { [weak self] in
            do {
                _ = try await task.value
                // Task returned cleanly (cancelled via stop() or similar).
                // No crash bookkeeping required.
                return
            } catch is CancellationError {
                return
            } catch {
                await MainActor.run {
                    guard let self = self else { return }
                    // Only escalate to .crashed if we were actually
                    // running. A start() failure path takes care of its
                    // own state transitions.
                    guard self.state == .running else { return }
                    self.logger.error("Server terminated unexpectedly: \(error)")
                    self.state = .crashed
                    self.lastError = error.localizedDescription
                    NotificationCenter.default.post(
                        name: APIServer.crashedNotification,
                        object: self,
                        userInfo: [APIServer.crashErrorKey: error.localizedDescription]
                    )
                }
            }
        }
    }

    /// Poll `/v1/health` until a 200 OK arrives, or ~2s has elapsed.
    /// Uses a short per-attempt timeout so a single failed probe cannot
    /// swallow the whole budget. Throws `ServerStartError.healthCheckFailed`
    /// when the budget is exhausted.
    nonisolated private static func waitForHealthy(host: String, port: Int) async throws {
        let url = URL(string: "http://\(host):\(port)/v1/health")!
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 0.5
        config.timeoutIntervalForResource = 2.0
        let session = URLSession(configuration: config)
        defer { session.invalidateAndCancel() }

        // Up to 10 attempts × 200ms ≈ 2s budget. Larger than the old
        // 200ms sleep so a slow cold-start bind doesn't false-negative.
        for _ in 0..<10 {
            try Task.checkCancellation()
            do {
                let (_, response) = try await session.data(from: url)
                if let http = response as? HTTPURLResponse, http.statusCode == 200 {
                    return
                }
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                // Connection refused / timeout — loop and retry.
            }
            try? await Task.sleep(nanoseconds: 200_000_000)
        }
        throw ServerStartError.healthCheckFailed
    }

    /// Briefly wait for the server task to surface its exit error (if
    /// any). Returns nil when the task has not finished within
    /// `deadlineMs` or exited cleanly. Used by `start()` to upgrade a
    /// generic health-check timeout into the more informative
    /// `portInUse` branch when Hummingbird already failed to bind.
    ///
    /// Callers must have `task.cancel()`ed before invoking this so
    /// Hummingbird is guaranteed to unwind within the deadline —
    /// without the cancel, the task's `app.run()` never returns and
    /// `task.value` would block indefinitely.
    ///
    /// Implementation uses an actor-backed one-shot slot polled from
    /// a single await loop. Avoids structured-concurrency group
    /// semantics that would otherwise wait for BOTH children before
    /// the group body returns.
    nonisolated private static func observeTaskExit(
        _ task: Task<Void, any Error>,
        deadlineMs: UInt64
    ) async -> Error? {
        let slot = ExitSlot()
        Task.detached {
            do {
                _ = try await task.value
                await slot.set(nil)
            } catch {
                await slot.set(error)
            }
        }

        let pollNs: UInt64 = 25_000_000  // 25 ms
        let deadlineNs = deadlineMs * 1_000_000
        var elapsed: UInt64 = 0
        while elapsed < deadlineNs {
            if await slot.isSet { return await slot.value }
            try? await Task.sleep(nanoseconds: pollNs)
            elapsed += pollNs
        }
        return nil
    }

    /// Single-assignment storage for `observeTaskExit`.
    private actor ExitSlot {
        private(set) var isSet: Bool = false
        private(set) var value: Error?
        func set(_ error: Error?) {
            guard !isSet else { return }
            value = error
            isSet = true
        }
    }

    // MARK: - Helpers

    private nonisolated func errorResponse(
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

    private nonisolated func jsonResponse<T: Encodable>(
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

    /// Parse the `?wait=true` query param honored by the fire-and-
    /// forget load endpoints (engine#125). Treats `true` / `1` / `yes`
    /// (case-insensitive) as true; recognized false-y values
    /// (`false` / `0` / `no`) are explicitly false; everything else
    /// (including the param's absence and an unrecognized value)
    /// also returns false but logs a warning so an operator typo
    /// like `?wait=lol` doesn't silently degrade to async without
    /// signal. Older whisper builds that need the pre-#125 blocking
    /// behavior pass `?wait=true`.
    ///
    /// Accepts the raw query string rather than Hummingbird's
    /// `FlatDictionary` directly to keep this helper free of the
    /// HummingbirdCore type dependency at the helper signature.
    private nonisolated func parseWaitQuery(_ query: String?) -> Bool {
        guard let query, !query.isEmpty else { return false }
        for pair in query.split(separator: "&") {
            let kv = pair.split(separator: "=", maxSplits: 1)
            guard kv.count == 2, kv[0] == "wait" else { continue }
            let value = String(kv[1]).lowercased()
            switch value {
            case "true", "1", "yes":
                return true
            case "false", "0", "no", "":
                return false
            default:
                loadEndpointLogger.warning(
                    """
                    Unrecognized ?wait query value: "\(value, privacy: .public)". Treating as ?wait=false (fire-and-forget); \
                    use 'true'/'1'/'yes' for blocking semantics.
                    """
                )
                return false
            }
        }
        return false
    }

    /// STT download/cancel table entries (engine#291), gated on the STT
    /// module being linked: the Lite variant ships without it, and the
    /// endpoint table must not reference symbols that aren't there.
    ///
    /// Deliberately OUTSIDE the `#if canImport(STTModule)` region below. It
    /// used to live inside it, which meant the whole function disappeared on a
    /// variant without STT — so its own `#else return []` branch, the entire
    /// point of the helper, was unreachable dead code and the endpoint-table
    /// call site failed to compile with `cannot find 'sttDownloadEndpoints' in
    /// scope`. A gate-inside-a-gate reads as belt-and-braces and is in fact the
    /// opposite: the inner one only runs when the outer one already passed.
    private func sttDownloadEndpoints() -> [Endpoint] {
        #if canImport(STTModule)
        return STTDownloadEndpoints.endpoints()
        #else
        return []
        #endif
    }

    #if canImport(STTModule)
    /// Dispatch a Qwen3-ASR batch or aligned route through `YoozSTTEngine` and map backend errors to HTTP.
    private nonisolated func handleQwen3BatchRoute(
        engine: YoozSTTEngine,
        request: BatchSTTRequest,
        language: STTLanguage,
        context: STTContext?,
        aligned: Bool
    ) async throws -> Response {
        let result: ParakeetResult
        do {
            result = try await engine.batchTranscribeQwen3Throwing(
                samples: request.samples,
                language: language,
                context: context,
                biasingIntent: request.biasingIntent
            )
        } catch let asrError as Qwen3ASRError {
            return mapQwen3BatchError(asrError)
        } catch {
            return errorResponse(
                status: .internalServerError,
                message: error.localizedDescription,
                code: aligned ? "stt_aligned_failed" : "stt_batch_failed"
            )
        }
        return try jsonResponse(YoozEngineWire.TranscriptionResult(
            text: result.text,
            finalized: result.finalized,
            draft: result.draft,
            language: language.rawValue,
            tokens: aligned ? [] : nil
        ))
    }

    /// Map a Qwen3-ASR backend error to the right HTTP error
    /// response. Mirrors the parakeet/fast_conformer error mapping
    /// so clients get a consistent shape across backends.
    ///
    /// `FetchFailure` payloads are demuxed into distinct HTTP codes
    /// so clients can branch on root cause: 401 for auth, 404 for
    /// repo missing, 502 for transient transport, 422 for local
    /// integrity violations (size/checksum mismatch), 500 for
    /// programmer error (`.other`, manifest decode bugs).
    nonisolated func mapQwen3BatchError(
        _ error: Qwen3ASRError
    ) -> Response {
        switch error {
        case .invalidInput(let detail):
            return errorResponse(
                status: .badRequest,
                message: detail,
                code: "invalid_input"
            )
        case .invalidConfig(let detail):
            return errorResponse(
                status: .internalServerError,
                message: "Qwen3 config invalid: \(detail)",
                code: "model_config_invalid"
            )
        case .pipelineNotLoaded:
            return errorResponse(
                status: .serviceUnavailable,
                message:
                    "Qwen3 pipeline is not loaded; call /v1/stt/load "
                    + "before /v1/stt/batch.",
                code: "pipeline_not_loaded"
            )
        case .fileNotFound, .noAudioTowerWeights:
            return errorResponse(
                status: .serviceUnavailable,
                message: error.description,
                code: "model_not_loaded"
            )
        case .malformedSafetensors,
             .missingTensor,
             .shapeMismatch,
             .dtypeMismatch,
             .unexpectedTensor:
            return errorResponse(
                status: .internalServerError,
                message: error.description,
                code: "model_load_failed"
            )
        case .fetchFailed(let failure):
            return mapFetchFailure(failure, message: error.description)
        case .tokenizerValidationFailed(let detail):
            return errorResponse(
                status: .internalServerError,
                message: detail,
                code: "tokenizer_validation_failed"
            )
        }
    }

    /// Demux a structured `FetchFailure` payload into its HTTP code.
    /// Shared between `/v1/stt/batch` and `/v1/stt/load` so clients
    /// see a single mapping regardless of which endpoint surfaced
    /// the failure.
    nonisolated func mapFetchFailure(
        _ failure: FetchFailure,
        message: String? = nil
    ) -> Response {
        let body = message ?? failure.description
        switch failure {
        case .httpStatus(let code, _):
            switch code {
            case 401:
                return errorResponse(
                    status: .unauthorized,
                    message: body,
                    code: "model_fetch_unauthorized"
                )
            case 404:
                return errorResponse(
                    status: .notFound,
                    message: body,
                    code: "model_fetch_not_found"
                )
            case 500..<600:
                return errorResponse(
                    status: .badGateway,
                    message: body,
                    code: "model_fetch_upstream_5xx"
                )
            default:
                return errorResponse(
                    status: .badGateway,
                    message: body,
                    code: "model_fetch_failed"
                )
            }
        case .checksumMismatch, .sizeMismatch:
            // Local integrity violation. Not a transient gateway
            // problem; retrying the same gateway will likely
            // surface the same bytes. Surface as 422 with a
            // dedicated code so retry policy doesn't spin.
            return errorResponse(
                status: .unprocessableContent,
                message: body,
                code: "model_corruption_detected"
            )
        case .rangeIgnored:
            return errorResponse(
                status: .conflict,
                message: body,
                code: "model_fetch_resume_failed"
            )
        case .manifestDecode:
            return errorResponse(
                status: .badGateway,
                message: body,
                code: "model_manifest_invalid"
            )
        case .other:
            // Internal contract violation (typo'd repo URL, etc.) —
            // not a gateway problem. 500 so it surfaces as a server
            // bug rather than an upstream blame.
            return errorResponse(
                status: .internalServerError,
                message: body,
                code: "model_fetch_internal_error"
            )
        case .transport:
            return errorResponse(
                status: .badGateway,
                message: body,
                code: "model_fetch_failed"
            )
        }
    }

    #if canImport(STTModule)
    /// Run the actual STT load pipeline for the active backend.
    /// Extracted so both the synchronous (`?wait=true`) and the
    /// background-Task (`?wait=false`, the new fire-and-forget
    /// default in engine#125) paths can share one implementation
    /// without duplicating the qwen3 fetcher logic.
    ///
    /// For qwen3 backends: materializes the model dir on disk
    /// (downloading from HF if necessary, gated by `allowFetch`)
    /// and runs tokenizer prep before handing off to
    /// `sttEngine.start(language:allowFetch:)`. Throws
    /// `Qwen3ASRError` / `FetchFailure` / generic Error — the
    /// caller maps to HTTP per the existing error-mapper helpers.
    /// For parakeet / fast_conformer: delegates straight to
    /// `sttEngine.start(...)` which handles the HF snapshot
    /// resolution itself.
    nonisolated func runSTTLoad(
        language: STTLanguage,
        allowFetch: Bool
    ) async throws {
        let engine = YoozSTTEngine.shared
        if await engine.currentBackend == .qwen3ASRPreview {
            let modelDir = Qwen3ASRModelFetcher.defaultModelDir
            let fetcher = Qwen3ASRModelFetcher.shared
            let ready = await fetcher.isModelDirReady(modelDir)
            if !ready {
                if !allowFetch {
                    // Match the pre-#125 wire shape: 404 with
                    // `model_not_found` code via the YoozSTTError
                    // demux in `mapSTTLoadError`.
                    throw YoozSTTError.modelNotFound(
                        "Qwen3-ASR model not on disk and "
                        + "allow_fetch=false; bring the model "
                        + "directory into place first."
                    )
                }
                // Reset published progress at the start of a fresh
                // fetch so a stale 1.0 from a prior run (or a
                // previously-loaded backend) does not mislead the
                // /v1/stt/status banner (engine#144).
                await engine.setDownloadProgress(0)
                let stream = await fetcher.download(into: modelDir)
                var totalBytes: Int64 = 0
                var perFileWritten: [String: Int64] = [:]
                // Throttle MainActor publishes — `downloadFile` emits
                // one progress event per 64 KB chunk, so a 2.5 GB
                // pull would schedule ~40k hops if we republished on
                // every event. Only push when the fraction has
                // advanced by ≥ 0.5% (or on the terminal 1.0 pin
                // below) so the banner animates smoothly without
                // flooding the MainActor or SwiftUI subscribers.
                var lastPublished: Double = 0
                let publishStep: Double = 0.005
                for try await event in stream {
                    // Translate the fetcher's per-file events into a
                    // single rolling fraction so the consumer banner
                    // has something to render (engine#144). Tokenizer
                    // prep events are intentionally ignored — they
                    // fire after every byte has landed and the banner
                    // is already pinned near 1.0.
                    switch event {
                    case .manifestResolved(let total, _):
                        totalBytes = total
                    case .fileStarted(let path, _):
                        if perFileWritten[path] == nil {
                            perFileWritten[path] = 0
                        }
                    case .fileBytes(let path, let completed, _):
                        perFileWritten[path] = completed
                    case .fileFinished(let path, let bytes):
                        perFileWritten[path] = bytes
                    case .tokenizerPrepStarted,
                         .tokenizerPrepFinished,
                         .done:
                        break
                    }
                    if totalBytes > 0 {
                        let sumBytes = perFileWritten.values.reduce(0, +)
                        let fraction = min(
                            Double(sumBytes) / Double(totalBytes),
                            1.0
                        )
                        if fraction - lastPublished >= publishStep {
                            lastPublished = fraction
                            await engine.setDownloadProgress(fraction)
                        }
                    }
                }
                // Pin to 1.0 once the stream completes — engine.start
                // below will succeed (engine#145 filter collapses
                // progress to nil once `loaded == true`) or throw
                // (the engine#125 enqueueLoad catch path resets
                // downloadProgress alongside loadState).
                await engine.setDownloadProgress(1.0)
            } else {
                // Idempotent tokenizer prep — covers operator pre-
                // staged dirs that skipped the integrity sentinel.
                try await Qwen3ASRTokenizerPrep.prepare(modelDir: modelDir)
            }
        }
        try await engine.start(language: language, allowFetch: allowFetch)
    }
    #endif

    /// Demux a `/v1/stt/load` failure into a structured wire response.
    /// Mirrors `mapFetchFailure`'s code surface so a Parakeet/HF-cache
    /// failure looks identical on the wire to a Qwen3 fetch failure
    /// of the same root cause. Codes are stable contract — adding a
    /// new one is fine, renaming an existing one is a breaking change.
    nonisolated func mapSTTLoadError(_ error: any Error) -> Response {
        // Cooperative cancellation. 499 (client-closed-request) is a
        // de-facto convention for "the awaiter went away"; falling
        // back to 503 would conflate it with server unavailability.
        if error is CancellationError {
            return errorResponse(
                status: .init(code: 499, reasonPhrase: "Client Closed Request"),
                message: "Load cancelled",
                code: "cancelled"
            )
        }

        // No HF mirror wired for this language family. 501 is the
        // right code: the request was well-formed and the language
        // is recognised, but the server has no implementation path
        // for it on this build.
        if let download = error as? STTHFDownloadError {
            switch download {
            case .unsupportedLanguage(let language):
                return errorResponse(
                    status: .notImplemented,
                    message: download.errorDescription ?? "Language unmirrored: \(language.rawValue)",
                    code: "language_unmirrored"
                )
            }
        }

        // Offline-mode cache miss (`HubClient.downloadSnapshot` with
        // `localFilesOnly: true` and no cached snapshot). Distinct
        // from a generic "not found" — the client retries with
        // `allow_fetch=true` to recover.
        if let cacheError = error as? HubCacheError {
            switch cacheError {
            case .cachedPathResolutionFailed:
                return errorResponse(
                    status: .notFound,
                    message: cacheError.errorDescription ?? "STT model not in HF cache; retry with allow_fetch=true.",
                    code: "model_not_cached"
                )
            default:
                return errorResponse(
                    status: .internalServerError,
                    message: cacheError.errorDescription ?? "HF cache error",
                    code: "model_cache_error"
                )
            }
        }

        // HTTP-layer failures from the HF download. Demux on status
        // code so callers can distinguish auth-required from gone
        // from upstream-5xx; the codes match `mapFetchFailure` so
        // the Qwen3 and Parakeet paths look the same on the wire.
        if let httpError = error as? HTTPClientError {
            switch httpError {
            case .responseError(let response, let detail):
                let body = "\(detail) (HTTP \(response.statusCode) for \(response.url?.absoluteString ?? "unknown"))"
                switch response.statusCode {
                case 401:
                    return errorResponse(
                        status: .unauthorized,
                        message: body,
                        code: "model_fetch_unauthorized"
                    )
                case 404:
                    return errorResponse(
                        status: .notFound,
                        message: body,
                        code: "model_fetch_not_found"
                    )
                case 500..<600:
                    return errorResponse(
                        status: .badGateway,
                        message: body,
                        code: "model_fetch_upstream_5xx"
                    )
                default:
                    return errorResponse(
                        status: .badGateway,
                        message: body,
                        code: "model_fetch_failed"
                    )
                }
            case .requestError(let detail), .unexpectedError(let detail):
                return errorResponse(
                    status: .badGateway,
                    message: detail,
                    code: "model_fetch_failed"
                )
            case .decodingError(let response, let detail):
                return errorResponse(
                    status: .badGateway,
                    message: "\(detail) (HTTP \(response.statusCode))",
                    code: "model_fetch_failed"
                )
            }
        }

        // Network-layer failures (offline, DNS, timeout) — caller
        // should retry; not a server bug.
        if let urlError = error as? URLError {
            return errorResponse(
                status: .badGateway,
                message: urlError.localizedDescription,
                code: "model_fetch_network_error"
            )
        }

        // Engine-side validation. `languageNotSupported` is a 400
        // (the client sent a code we don't implement); any other
        // YoozSTTError surfaces as a generic load failure.
        if let sttError = error as? YoozSTTError {
            switch sttError {
            case .languageNotSupported:
                return errorResponse(
                    status: .badRequest,
                    message: sttError.errorDescription ?? "Language not supported",
                    code: "language_not_supported"
                )
            case .modelNotFound(let message):
                return errorResponse(
                    status: .notFound,
                    message: message,
                    code: "model_not_found"
                )
            default:
                return errorResponse(
                    status: .internalServerError,
                    message: sttError.errorDescription ?? "Load failed",
                    code: "load_failed"
                )
            }
        }

        return errorResponse(
            status: .internalServerError,
            message: error.localizedDescription,
            code: "load_failed"
        )
    }

    /// Build the canonical picker row for an STT backend. Mirrors
    /// `TouchUpEngine.row(for:loadState:)` so the two pickers
    /// produce identical wire shapes (modulo the STT-specific
    /// capability extensions).
    ///
    /// `activeLoaded` must be the result of
    /// `await sttEngine.isCurrentBackendLoaded()` resolved on the
    /// caller's side — `nonisolated` helpers can't reach the
    /// MainActor-bound `sttEngine` property. The active row reports
    /// `.loaded` when that flag is true, `.available` otherwise;
    /// non-active rows always report `.available` (lazy loading).
    nonisolated func sttBackendInfo(
        for backend: STTBackendID,
        active: STTBackendID,
        activeLoaded: Bool,
        downloadedIds: Set<String> = [],
        downloadFractions: [String: Double] = [:]
    ) -> STTBackendInfo {
        let isActive = backend == active
        // `.cached` for a backend whose weights are on disk but which is not
        // the loaded active one (engine#291). Before this, every non-active
        // row reported `.available`, so a consumer could not tell "already
        // downloaded" from "needs a multi-GB fetch" and would offer Download
        // for models the user already has.
        let loadState: ModelLoadState
        if isActive, activeLoaded {
            loadState = .loaded
        } else if downloadedIds.contains(backend.rawValue) {
            loadState = .cached
        } else {
            loadState = .available
        }
        return STTBackendInfo(
            id: backend.rawValue,
            displayName: backend.displayName,
            description: backend.pickerDescription,
            tier: backend.pickerTier,
            sizeBytes: backend.estimatedDownloadMB
                .map { Int64($0) * 1_048_576 },
            loadState: loadState,
            isActive: isActive,
            downloadProgress: downloadFractions[backend.rawValue],
            supportsBatch: backend.supportsBatch,
            supportsStreaming: backend.supportsStreaming,
            supportedLanguages: backend.supportedLanguages.map(\.rawValue)
        )
    }

    #endif

    /// Build the canonical picker row for a server-level STT engine selector.
    /// Used by Lite, where `STTModule` is intentionally absent but Apple STT
    /// still needs the same `/v1/stt/engine` response shape.
    nonisolated func sttEngineInfo(
        for backend: STTEngineCode,
        active: STTEngineCode,
        activeLoaded: Bool
    ) -> STTBackendInfo {
        let isActive = backend == active
        let loadState: ModelLoadState =
            (isActive && activeLoaded) ? .loaded : .available

        let displayName: String
        let description: String
        let tier: ModelTier
        let sizeBytes: Int64?
        let supportsBatch: Bool
        let supportsStreaming: Bool
        let supportedLanguages: [String]

        switch backend {
        case .parakeet:
            displayName = "Parakeet (Recommended)"
            description = "Multilingual Latin / European"
            tier = .quality
            sizeBytes = nil
            supportsBatch = true
            supportsStreaming = true
            supportedLanguages = ["en"]
        case .fastConformer:
            displayName = "FastConformer (Arabic / Persian / Hebrew)"
            description = "Optimised for Arabic / Persian / Hebrew"
            tier = .quality
            sizeBytes = nil
            supportsBatch = true
            supportsStreaming = true
            supportedLanguages = ["ar", "fa", "he"]
        case .appleSTT:
            displayName = "Apple Speech (On-device)"
            description = "On-device, no download"
            tier = .premium
            sizeBytes = nil
            supportsBatch = true
            supportsStreaming = false
            #if canImport(AppleSTTModule)
            supportedLanguages = AppleSTTLanguage.allCases.map(\.rawValue)
            #else
            supportedLanguages = ["en"]
            #endif
        }

        return STTBackendInfo(
            id: backend.rawValue,
            displayName: displayName,
            description: description,
            tier: tier,
            sizeBytes: sizeBytes,
            loadState: loadState,
            isActive: isActive,
            supportsBatch: supportsBatch,
            supportsStreaming: supportsStreaming,
            supportedLanguages: supportedLanguages
        )
    }

    #if canImport(STTModule)
    private nonisolated func parseLanguage(_ code: String?) throws -> STTLanguage {
        let languageCode = code ?? "en"
        guard let language = STTLanguage.fromCode(languageCode) else {
            throw STTRequestError.invalidLanguage(languageCode)
        }
        guard language.isImplemented else {
            throw STTRequestError.notImplemented(language.displayName)
        }
        return language
    }
    #endif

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
    private func buildRouter() -> Router<YoozEngineRequestContext> {
        let router = Router(context: YoozEngineRequestContext.self)
        #if canImport(STTModule)
        let sttEngine = YoozSTTEngine.shared
        // Hoist the metrics sink + preview fallback hook so they
        // share lifecycle with the router (one engine `start()` call
        // = one sink + one hook, surviving across requests). The
        // hook's cold-start state machine relies on this — a
        // per-request hook would treat every request as a new
        // cold-start.
        let metricsSink: any STTMetricsSink = makeSTTMetricsSink(
            optedIn: EngineConfig.telemetryOptedIn,
            fileURL: EngineConfig.sttMetricsFileURL
        )
        let previewFallbackHook = PreviewFallbackHook(
            fetcher: Qwen3ASRPreviewFetcherAdapter(),
            preview: Qwen3ASRPreviewBackendAdapter(),
            fallback: ParakeetFallbackAdapter(),
            sink: metricsSink
        )
        #endif

        // Health
        router.get("/v1/health") { _, _ in
            // Pull the variant-aware readiness map from the eager
            // loader. The map is the source of truth for the new
            // `loading` / `error` / `unavailable` states; the legacy
            // bool fields stay for SDK back-compat (true iff the
            // module reports `.ready`).
            //
            // We also OR in the engines' current "is loaded" flags
            // so a thin client that called `/v1/stt/load` or
            // `/v1/llm/generate` and bypassed the eager loader still
            // sees `true` here. The eager loader only writes its
            // own state; it does not poll the engines after kickoff.
            let detail = await ModuleEagerLoader.shared.snapshot()
            let llmLoaded = await TouchUpEngine.shared.isLightModelLoaded
            let touchupReady = await TouchUpEngine.shared.isPreloaded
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

            return HealthResponse(
                status: "ok",
                version: EngineConfig.version,
                modules: EngineModules(
                    stt: isReady(.stt, fallback: sttLoaded),
                    llm: isReady(.llm, fallback: llmLoaded),
                    touchup: isReady(.touchup, fallback: touchupReady),
                    grammar: isReady(
                        .grammar,
                        fallback: grammarAvailable
                    ),
                    vad: isReady(.vad, fallback: vadLoaded),
                    tts: isReady(.tts, fallback: false),
                    infinite: infiniteLoaded,
                    detail: detail
                )
            )
        }

        // Modules manifest: full per-module health + build variant.
        // Uses a local sorted-keys encoder so `detail` dictionaries (and all
        // JSON field names) come out in stable order for deterministic client
        // consumption. `/v1/health` stays unchanged.
        router.get("/v1/modules") { _, _ in
            let modules = await ModuleRegistry.shared.all()
            let response = await ModulesResponse.build(
                from: modules,
                engineVersion: EngineConfig.version,
                buildVariant: BuildVariant.current.rawValue
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = .sortedKeys
            let data = try encoder.encode(response)
            return Response(
                status: .ok,
                headers: [.contentType: "application/json"],
                body: .init(byteBuffer: ByteBuffer(data: data))
            )
        }

        // Converted route families (engine#225 Phase B): session,
        // TouchUp picker, and model management dispatch through the typed
        // endpoint table — the same handler closures `InProcessTransport`
        // binds (`SessionEndpoints`, `TouchUpEndpoints`,
        // `ModelManagementEndpoints`), registered on the Hummingbird router
        // by the generic adapter in `register(_:on:)`. Route identity comes
        // from `EndpointSpecs`; the hand-written registrations these replace
        // are gone, so a converted route cannot drift between transports.
        // Accumulated with explicitly-typed `+=` steps rather than one `+`
        // chain. The chained form made the Swift type-checker give up
        // ("unable to type-check this expression in reasonable time"), and its
        // second, misleading symptom was `cannot find 'sttDownloadEndpoints' in
        // scope` — a downstream artifact of abandoning the whole expression,
        // not a real symbol problem. It reproduced only on variants that omit
        // a module (`YoozEngineLite`), because the `#if`-gated member makes the
        // expression's shape differ per variant, so the merge gate's
        // build-all-variants rule was failing on a formatting property of one
        // expression. Keeping the type annotated and each step separate makes
        // it cheap to check and stops the cost growing as variants are added.
        var trustedEndpoints: [Endpoint] = SessionEndpoints.endpoints()
        trustedEndpoints += TouchUpEndpoints.pickerEndpoints()
        trustedEndpoints += ModelManagementEndpoints.endpoints(
            activeSTTRepoDirName: { Self.activeSTTRepoDirName() }
        )
        trustedEndpoints += EngineStateEndpoints.endpoints()
        trustedEndpoints += sttDownloadEndpoints()
        register(EndpointTable.trusted(trustedEndpoints), on: router)

        // LLM: Generate
        router.post("/v1/llm/generate") { [self] request, context in
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return moduleNotBundled("llm")
            }
            let body: LegacyLLMGenerateRequest
            do {
                body = try await request.decode(as: LegacyLLMGenerateRequest.self, context: context)
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }

            // Resolve model type from name (default to light)
            let modelType: LLMModelType
            if let modelName = body.model {
                guard let resolved = LLMModelType(rawValue: modelName) else {
                    return errorResponse(
                        status: .badRequest,
                        message: "Unknown model: \(modelName). Available: \(LLMModelType.allCases.map(\.rawValue).joined(separator: ", "))",
                        code: "invalid_model"
                    )
                }
                modelType = resolved
            } else {
                modelType = .yoozLight
            }

            let startTime = CFAbsoluteTimeGetCurrent()
            do {
                let result = try await TouchUpEngine.shared.generate(
                    prompt: body.prompt,
                    systemPrompt: body.systemPrompt ?? "",
                    modelType: modelType,
                    workloadClass: body.workloadClass ?? .background
                )
                let timeMs = Int((CFAbsoluteTimeGetCurrent() - startTime) * 1000)
                return try jsonResponse(LLMGenerateResponse(
                    text: result,
                    model: modelType.rawValue,
                    tokensGenerated: nil,
                    processingTimeMs: timeMs
                ))
            } catch is CancellationError {
                // The request's Task was cancelled (client disconnect, or
                // cancelled while queued at the GPU admission gate,
                // engine#228). Rethrow instead of mapping to
                // `generation_failed`: there is no client waiting for the
                // 500, and mislabeling cancellations as generation failures
                // corrupts the error-rate signal used to catch real
                // regressions.
                throw CancellationError()
            } catch {
                return errorResponse(
                    status: .internalServerError,
                    message: error.localizedDescription,
                    code: "generation_failed"
                )
            }
        }

        // LLM: List + manage models (catalogue + preferred model +
        // per-model preload / unload). Added for whisper's AI tab
        // dropdown; see `.context/llm_sdk_handoff.md`. All routes guard
        // on the `llm` module registry entry so slim variants return a
        // uniform 501 instead of 404.

        router.get("/v1/llm/models") { [self] _, _ -> Response in
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return moduleNotBundled("llm")
            }
            let response = await Self.buildLLMModelsResponse()
            return try jsonResponse(response)
        }

        // Status + HF download progress for the picker's active LLM
        // tier. Mirrors `/v1/stt/status` so the consumer-side progress
        // banner can poll either endpoint with the same shape.
        //
        // `progress` is nil when:
        // - the active tier is already loaded (no download to track), or
        // - the active tier is Apple Intelligence (no HF download), or
        // - the backend has not yet been instantiated and no progress
        //   has been observed.
        // Otherwise `progress` is the live fraction the
        // `loadModelContainer` callback last reported (including 1.0
        // when the snapshot has finished streaming but `isLoaded`
        // hasn't flipped yet — consumers treat that as "almost done").
        router.get("/v1/llm/status") { [self] _, _ -> Response in
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return moduleNotBundled("llm")
            }
            let engine = TouchUpEngine.shared
            // `activeModel` is what the picker (`POST /v1/touchup/model`)
            // mutates; `preferredModel` only tracks `POST /v1/llm/model`.
            // Reading the active selection ensures the banner follows
            // the user's pick across picker swaps.
            let active = await engine.activeModel
            let loaded: Bool
            let progress: Double?
            // engine#125: also surface the per-tier lifecycle state +
            // last-load error for the active picker selection. The
            // `loadStateValue` is only meaningful for tiers that ride
            // through `enqueueLoad`; Foundation Models has no fetcher
            // path so it stays at the inferred `loaded` boolean.
            let loadStateValue: LoadState?
            let lastError: String?
            switch active {
            case .yoozLight:
                loaded = await engine.isLightModelLoaded
                if loaded {
                    progress = nil
                } else {
                    let fraction = await engine.downloadProgress(for: .yoozLight) ?? 0
                    progress = fraction > 0 ? fraction : nil
                }
                loadStateValue = await engine.loadState(for: .yoozLight)
                lastError = await engine.lastLoadError(for: .yoozLight)
            case .yoozQuality:
                loaded = await engine.isQualityModelLoaded
                if loaded {
                    progress = nil
                } else {
                    let fraction = await engine.downloadProgress(for: .yoozQuality) ?? 0
                    progress = fraction > 0 ? fraction : nil
                }
                loadStateValue = await engine.loadState(for: .yoozQuality)
                lastError = await engine.lastLoadError(for: .yoozQuality)
            case .foundationModels:
                loaded = await engine.isFoundationModelsLoaded
                progress = nil
                loadStateValue = loaded ? .ready : .idle
                lastError = nil
            }
            let payload = LLMStatus(
                loaded: loaded,
                modelId: active.rawValue,
                progress: progress,
                state: loadStateValue,
                lastError: lastError
            )
            return try jsonResponse(payload)
        }

        router.post("/v1/llm/model") { [self] request, context in
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return moduleNotBundled("llm")
            }
            let body: LLMModelSelection
            do {
                body = try await request.decode(
                    as: LLMModelSelection.self,
                    context: context
                )
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }
            guard let modelType = LLMModelType(rawValue: body.model) else {
                return errorResponse(
                    status: .badRequest,
                    message: "Unknown model: \(body.model). Available: \(LLMModelType.allCases.map(\.rawValue).joined(separator: ", "))",
                    code: "invalid_model"
                )
            }
            await TouchUpEngine.shared.setPreferredModel(modelType)
            // Mirror GET's shape so whisper can reuse the decoder; the
            // `current` field reflects the new selection.
            let response = await Self.buildLLMModelsResponse()
            return try jsonResponse(response)
        }

        router.post("/v1/llm/preload") { [self] request, context in
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return moduleNotBundled("llm")
            }
            let body: LLMModelSelection
            do {
                body = try await request.decode(
                    as: LLMModelSelection.self,
                    context: context
                )
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }
            guard let modelType = LLMModelType(rawValue: body.model) else {
                return errorResponse(
                    status: .badRequest,
                    message: "Unknown model: \(body.model)",
                    code: "invalid_model"
                )
            }

            // engine#125: default to fire-and-forget. Caller polls
            // `/v1/llm/status` for completion. `?wait=true` opts
            // into the pre-#125 blocking behavior for back-compat
            // with whisper builds that haven't migrated to the
            // polling-aware SDK yet.
            let wait = parseWaitQuery(request.uri.query)
            let engine = TouchUpEngine.shared
            let task = await engine.enqueueLoad(modelType)

            if wait {
                // Back-compat path: await the load and return the
                // legacy 200 + loaded info entry.
                do {
                    try await task.value
                } catch {
                    return errorResponse(
                        status: .internalServerError,
                        message: error.localizedDescription,
                        code: "preload_failed"
                    )
                }
                return try jsonResponse(
                    Self.infoEntry(for: modelType, loaded: true)
                )
            }

            // Fire-and-forget: return 202 with the picker entry in
            // its current (loading) state. Consumers poll
            // `/v1/llm/status` to observe the .ready / .failed
            // transition. We do NOT await the task — the route
            // returns while it runs in the background.
            return try jsonResponse(
                Self.infoEntry(for: modelType, loaded: false),
                status: .accepted
            )
        }

        router.post("/v1/llm/unload") { [self] request, context in
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return moduleNotBundled("llm")
            }
            let body: LLMModelSelection
            do {
                body = try await request.decode(
                    as: LLMModelSelection.self,
                    context: context
                )
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }
            guard let modelType = LLMModelType(rawValue: body.model) else {
                return errorResponse(
                    status: .badRequest,
                    message: "Unknown model: \(body.model)",
                    code: "invalid_model"
                )
            }
            await TouchUpEngine.shared.unload(modelType)
            return try jsonResponse(Self.infoEntry(for: modelType, loaded: false))
        }

        router.post("/v1/llm/clear-cache") { [self] request, context in
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return moduleNotBundled("llm")
            }
            // `model` is optional here, unlike every other `/v1/llm/*`
            // body (engine#299) — omitting it clears every loaded tier.
            // `request.decode` fails on a genuinely empty body (zero
            // bytes is not valid JSON, even though `{}` decodes fine to
            // `model: nil`), so the empty-body case is collected and
            // special-cased to the same "no model" request `{}` already
            // produces, rather than being rejected as `invalid_request`.
            let buffer: ByteBuffer
            do {
                buffer = try await request.body.collect(upTo: context.maxUploadSize)
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }
            let body: LLMClearCacheRequest
            if buffer.readableBytes == 0 {
                body = LLMClearCacheRequest(model: nil)
            } else {
                do {
                    body = try JSONDecoder().decode(LLMClearCacheRequest.self, from: Data(buffer: buffer))
                } catch {
                    return errorResponse(
                        status: .badRequest,
                        message: "Invalid request body: \(error.localizedDescription)",
                        code: "invalid_request"
                    )
                }
            }
            let modelType: LLMModelType?
            if let modelID = body.model {
                guard let resolved = LLMModelType(rawValue: modelID) else {
                    return errorResponse(
                        status: .badRequest,
                        message: "Unknown model: \(modelID). Available: \(LLMModelType.allCases.map(\.rawValue).joined(separator: ", "))",
                        code: "invalid_model"
                    )
                }
                modelType = resolved
            } else {
                modelType = nil
            }
            let cleared = await TouchUpEngine.shared.clearCache(modelType)
            return try jsonResponse(LLMClearCacheResponse(cleared: cleared.map(\.rawValue)))
        }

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

        // TouchUp: Process text
        router.post("/v1/touchup") { [self] request, context in
            // TouchUp lives in LLMModule; gate by the LLM registry entry.
            guard await ModuleRegistry.shared.isBundled("llm") else {
                return moduleNotBundled("llm")
            }
            let body: TouchUpRequest
            do {
                body = try await request.decode(as: TouchUpRequest.self, context: context)
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }

            if body.mode == .off {
                // Off mode: regex-only processing (no LLM)
                let result = await TouchUpEngine.shared.processRegexOnly(text: body.text)
                return try jsonResponse(TouchUpResponse(
                    result: result.text,
                    mode: .off,
                    processingTimeMs: Int(result.latencyMs),
                    modelUsed: result.modelUsed.rawValue,
                    warnings: nil
                ))
            }

            // Route through the picker-aware path so the model the
            // user picked via `POST /v1/touchup/model` is honored.
            // For callers that never set a model, this is identical
            // to the legacy `process(...)` path (default
            // `activeModel == .yoozLight`).
            let result = await TouchUpEngine.shared.processWithActiveModel(
                text: body.text,
                mode: body.mode,
                workloadClass: body.workloadClass ?? .background,
                contextVocabulary: body.contextVocabulary,
                contextAppName: body.contextAppName,
                contextScenario: body.contextScenario,
                structureMode: body.structureMode,
                bulletStyle: body.bulletStyle,
                isPushToTalk: body.isPushToTalk,
                enableLegacySpokenPunctuation: body.enableLegacySpokenPunctuation
            )

            var warnings: [String]?
            if let reason = result.fallbackReason {
                warnings = [reason]
            }

            return try jsonResponse(TouchUpResponse(
                result: result.text,
                mode: body.mode,
                processingTimeMs: Int(result.latencyMs),
                modelUsed: result.modelUsed.rawValue,
                warnings: warnings,
                structureKind: result.structureKind,
                structureItemCount: result.structureItemCount,
                stage1Used: result.stage1Used
            ))
        }

        // TouchUp picker routes (`GET /v1/touchup/models`,
        // `POST /v1/touchup/model`) are table-registered above
        // (`TouchUpEndpoints`, engine#225 Phase B).

        // Grammar: Check text
        router.post("/v1/grammar/check") { [self] request, context in
            guard await ModuleRegistry.shared.isBundled("grammar") else {
                return moduleNotBundled("grammar")
            }
            let body: GrammarCheckRequest
            do {
                body = try await request.decode(as: GrammarCheckRequest.self, context: context)
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }

            #if canImport(GrammarModule)
            guard GrammarEngine.shared.isAvailable else {
                return errorResponse(
                    status: .serviceUnavailable,
                    message: "Grammar rules not loaded",
                    code: "grammar_not_available"
                )
            }

            let usePOS = body.usePOS ?? true
            let result = await GrammarEngine.shared.check(
                text: body.text,
                categories: body.categories,
                usePOS: usePOS
            )
            return try jsonResponse(GrammarCheckResponse(
                result: result.result,
                correctionsApplied: result.correctionsApplied,
                ruleCount: GrammarEngine.shared.ruleCount
            ))
            #else
            // Unreachable: the registry guard above returns before we get
            // here in a variant that omits GrammarModule. Kept for
            // exhaustive compilation in the slim variant (see the
            // equivalent `/v1/vad/detect` comment).
            return moduleNotBundled("grammar")
            #endif
        }

        // VAD: Detect speech segments
        //
        // The route itself is always registered so that in slim variants
        // (e.g. whisper, which embeds its own local VAD) clients get a
        // uniform HTTP 501 `module_not_bundled` response from A4 / #28
        // rather than Hummingbird's default 404. `VADRequest`/`VADResponse`
        // live in `YoozEngineWire` (always linked), but `VADEngine` only
        // exists when `VADModule` is linked, so the handler body needs the
        // `#if canImport(VADModule)` gate around the engine call sites.
        router.post("/v1/vad/detect") { [self] request, context in
            guard await ModuleRegistry.shared.isBundled("vad") else {
                return moduleNotBundled("vad")
            }
            #if canImport(VADModule)
            let body: VADRequest
            do {
                body = try await request.decode(as: VADRequest.self, context: context)
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }

            guard await VADEngine.shared.isLoaded else {
                return errorResponse(
                    status: .serviceUnavailable,
                    message: "VAD model not loaded",
                    code: "vad_not_loaded"
                )
            }

            guard body.samples.count >= VADEngine.windowSize else {
                return errorResponse(
                    status: .badRequest,
                    message: "Samples too short; need at least \(VADEngine.windowSize) (32ms at 16kHz)",
                    code: "samples_too_short"
                )
            }

            do {
                let shouldReset = body.reset ?? true
                let segments = try await VADEngine.shared.detect(
                    samples: body.samples,
                    resetState: shouldReset
                )
                let responseSegments = segments.map { seg in
                    SpeechSegment(startMs: seg.startMs, endMs: seg.endMs, probability: seg.probability)
                }
                return try jsonResponse(VADResponse(segments: responseSegments))
            } catch {
                return errorResponse(
                    status: .internalServerError,
                    message: error.localizedDescription,
                    code: "vad_detection_failed"
                )
            }
            #else
            // Unreachable: the registry guard above returns before we get
            // here in a variant that omits VADModule. Kept for exhaustive
            // compilation in the slim variant.
            return moduleNotBundled("vad")
            #endif
        }

        // STT: Backend picker (canonical pattern, second adopter
        // of #97). Same `models / activeId` shape as
        // `/v1/touchup/models` so consumer apps can template a
        // single ModelPickerStore<T> across pickers. STT-specific
        // capability flags ride along as optional extensions. The
        // legacy `STTEngineServerResponse` (current/available/
        // hasBuiltInVAD) shape is intentionally dropped here — the
        // capability bits live on `STTBackendInfo` so the SDK does
        // not need a parallel codepath per shape.
        router.get("/v1/stt/engine") { [self] _, _ in
            #if canImport(STTModule)
            let active = sttEngine.currentBackend
            let activeLoaded = await sttEngine.isCurrentBackendLoaded()
            let downloadedIds = await STTDownloadCoordinator.shared
                .downloadedBackendIds(language: sttEngine.currentLanguage)
            let fractions = await STTDownloadCoordinator.shared.inFlightFractions()
            let backends = STTBackendID.allCases.map { backend in
                self.sttBackendInfo(
                    for: backend,
                    active: active,
                    activeLoaded: activeLoaded,
                    downloadedIds: downloadedIds,
                    downloadFractions: fractions
                )
            }
            return STTBackendsResponse(
                backends: backends,
                activeId: active.rawValue
            )
            #elseif canImport(AppleSTTModule)
            let active = await MainActor.run { currentSTTEngine }
            let activeLoaded = await AppleSTTEngine.shared.isLoaded
            let backends = APIServer.availableSTTEngines().map { backend in
                self.sttEngineInfo(
                    for: backend,
                    active: active,
                    activeLoaded: activeLoaded
                )
            }
            return STTBackendsResponse(
                backends: backends,
                activeId: active.rawValue
            )
            #else
            return moduleNotBundled("stt")
            #endif
        }

        router.post("/v1/stt/engine") { [self] request, context in
            #if canImport(STTModule)
            let body: LegacySTTSetBackendRequest
            do {
                body = try await request.decode(
                    as: LegacySTTSetBackendRequest.self, context: context
                )
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }

            // Accept canonical `id` first; fall back to legacy
            // `engine` so a one-week-old SDK that posts
            // `{ "engine": "parakeet" }` still works through one
            // release. New clients post
            // `{ "id": "parakeet", "preload": true }`.
            //
            // Reject conflicting values up-front — silently
            // dropping `engine` when the client posts both
            // `{"id":"parakeet","engine":"apple_stt"}` would
            // mid-migration eat half a build script's intent
            // with no diagnostic. 400 makes the bug observable.
            if let id = body.id, let legacy = body.engine, id != legacy {
                return errorResponse(
                    status: .badRequest,
                    message:
                        "Both 'id' and legacy 'engine' set with conflicting values "
                        + "('\(id)' vs '\(legacy)'); use 'id' only.",
                    code: "invalid_request"
                )
            }
            let rawId = body.id ?? body.engine
            guard let resolvedId = rawId else {
                return errorResponse(
                    status: .badRequest,
                    message: "Missing 'id' (or legacy 'engine') field",
                    code: "invalid_request"
                )
            }
            guard let backend = STTBackendID(rawValue: resolvedId) else {
                return errorResponse(
                    status: .badRequest,
                    message: "Unknown engine '\(resolvedId)'. Available: "
                        + STTBackendID.allCases.map(\.rawValue).joined(separator: ", "),
                    code: "invalid_model"
                )
            }

            await sttEngine.setBackend(backend)
            await MainActor.run {
                switch backend {
                case .parakeet, .qwen3ASRPreview:
                    currentSTTEngine = .parakeet
                case .fastConformer:
                    currentSTTEngine = .fastConformer
                case .appleSTT:
                    currentSTTEngine = .appleSTT
                }
                sttStreamCancel?()
            }
            // Note: `preload` is accepted on the wire for shape
            // parity with `/v1/touchup/model`, but actual STT
            // model loading happens lazily on the first
            // `/v1/stt/load` or `/v1/stt/batch` call. Eager
            // preload on backend switch is a future enhancement
            // that requires routing the call through the
            // current language — punt for now, document via the
            // `preload` field's no-op behavior.
            let activeLoaded = await sttEngine.isCurrentBackendLoaded()
            let info = sttBackendInfo(
                for: sttEngine.currentBackend,
                active: sttEngine.currentBackend,
                activeLoaded: activeLoaded
            )
            return try jsonResponse(info)
            #elseif canImport(AppleSTTModule)
            let body: LegacySTTSetBackendRequest
            do {
                body = try await request.decode(
                    as: LegacySTTSetBackendRequest.self, context: context
                )
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }
            if let id = body.id, let legacy = body.engine, id != legacy {
                return errorResponse(
                    status: .badRequest,
                    message:
                        "Both 'id' and legacy 'engine' set with conflicting values "
                        + "('\(id)' vs '\(legacy)'); use 'id' only.",
                    code: "invalid_request"
                )
            }
            let rawId = body.id ?? body.engine
            guard let resolvedId = rawId else {
                return errorResponse(
                    status: .badRequest,
                    message: "Missing 'id' (or legacy 'engine') field",
                    code: "invalid_request"
                )
            }
            guard resolvedId == STTEngineCode.appleSTT.rawValue else {
                return errorResponse(
                    status: .badRequest,
                    message: "Unknown engine '\(resolvedId)'. Available: apple_stt",
                    code: "invalid_model"
                )
            }
            await MainActor.run {
                currentSTTEngine = .appleSTT
                sttStreamCancel?()
            }
            let activeLoaded = await AppleSTTEngine.shared.isLoaded
            let info = sttEngineInfo(
                for: .appleSTT,
                active: .appleSTT,
                activeLoaded: activeLoaded
            )
            return try jsonResponse(info)
            #else
            return moduleNotBundled("stt")
            #endif
        }

        // STT: Available languages
        router.get("/v1/stt/languages") { [self] _, _ -> Response in
            #if canImport(STTModule)
            let sttBundled = await ModuleRegistry.shared.isBundled("stt")
            let appleBundled = await ModuleRegistry.shared.isBundled("apple_stt")
            guard sttBundled || appleBundled else {
                return moduleNotBundled("stt")
            }
            let payload = STTLanguagesResponse(languages: STTLanguage.allCases.map { lang in
                STTLanguageInfo(
                    code: lang.rawValue,
                    name: lang.displayName,
                    implemented: lang.isImplemented,
                    family: lang.modelFamily.rawValue
                )
            })
            return try jsonResponse(payload)
            #elseif canImport(AppleSTTModule)
            // Lite variant: surface the Apple STT language list without
            // pulling STTModule's STTLanguage type.
            guard await ModuleRegistry.shared.isBundled("apple_stt") else {
                return moduleNotBundled("apple_stt")
            }
            let payload = STTLanguagesResponse(languages: AppleSTTLanguage.allCases.map { lang in
                STTLanguageInfo(
                    code: lang.rawValue,
                    name: lang.rawValue.uppercased(),
                    implemented: AppleSTTBackend.isAvailable(localeIdentifier: lang.bcp47),
                    family: "apple"
                )
            })
            return try jsonResponse(payload)
            #else
            return moduleNotBundled("stt")
            #endif
        }

        // STT: Status — variant-aware dispatch between MLX and
        // Apple STT engines. Main's unified `isCurrentBackendLoaded()`
        // doesn't apply on the modular tree because AppleSTTEngine is
        // a separate actor from YoozSTTEngine.
        router.get("/v1/stt/status") { [self] _, _ -> Response in
            let active = await MainActor.run { currentSTTEngine }
            switch active {
            case .parakeet, .fastConformer:
                #if canImport(STTModule)
                guard await ModuleRegistry.shared.isBundled("stt") else {
                    return moduleNotBundled("stt")
                }
                let engine = YoozSTTEngine.shared
                let running = engine.isRunning
                // Mirror the `/v1/llm/status` filter (engine#143): nil
                // when the model is loaded (banner hides) and nil when
                // the residual fraction is 0 (cold engine, no download
                // ever started). `engine.downloadProgress` is sticky —
                // it ticks 0 -> 1.0 during the HF pull and is reset
                // to 0 only at the start of the next `start()` or on
                // `stop()`.
                let progress: Double?
                if running {
                    progress = nil
                } else {
                    let fraction = engine.downloadProgress
                    progress = fraction > 0 ? fraction : nil
                }
                // engine#125: also surface the lifecycle state +
                // last error so consumers can distinguish
                // "downloading" from "idle, no load started" from
                // "previous load failed."
                let stateValue = await MainActor.run { engine.loadState }
                let errorValue = await MainActor.run { engine.lastLoadError }
                let payload = STTStatus(
                    loaded: running,
                    language: running ? engine.currentLanguage.rawValue : nil,
                    streaming: engine.isStreaming,
                    progress: progress,
                    state: stateValue,
                    lastError: errorValue,
                    encoderBackend: running ? engine.activeEncoderBackendLabel : nil
                )
                return try jsonResponse(payload)
                #else
                return moduleNotBundled("stt")
                #endif
            case .appleSTT:
                #if canImport(AppleSTTModule)
                guard await ModuleRegistry.shared.isBundled("apple_stt") else {
                    return moduleNotBundled("apple_stt")
                }
                let engine = AppleSTTEngine.shared
                let loaded = await engine.isLoaded
                let lang = await engine.currentLanguage
                let streaming = await engine.isStreaming
                let payload = STTStatus(
                    loaded: loaded,
                    language: loaded ? lang.rawValue : nil,
                    streaming: streaming,
                    progress: nil,
                    state: loaded ? .ready : .idle,
                    lastError: nil
                )
                return try jsonResponse(payload)
                #else
                return moduleNotBundled("apple_stt")
                #endif
            }
        }

        // STT: Load model (MLX path) — kept for back-compat with whisper
        // clients that call `STTClient.loadModel` ahead of the first batch.
        // Lite variants (no MLX) return 501 for this route; use
        // `POST /v1/stt/engine` to select Apple STT and the Apple backend
        // will load on the first batch request.
        router.post("/v1/stt/load") { [self] request, context in
            #if canImport(STTModule)
            guard await ModuleRegistry.shared.isBundled("stt") else {
                return moduleNotBundled("stt")
            }
            let body = try await request.decode(as: STTLoadRequest.self, context: context)
            let language: STTLanguage
            do {
                language = try parseLanguage(body.language)
            } catch let error as STTRequestError {
                return errorResponse(
                    status: .badRequest,
                    message: error.message,
                    code: error.code
                )
            }
            let allowFetch = body.allowFetch ?? true

            // engine#125: default to fire-and-forget. Caller polls
            // `/v1/stt/status` for completion. `?wait=true` opts
            // into the pre-#125 blocking behavior for back-compat
            // with whisper builds that haven't migrated to the
            // polling-aware SDK yet.
            let wait = parseWaitQuery(request.uri.query)

            // Enqueue the load on a background Task and let
            // YoozSTTEngine track the in-flight state. Both the
            // qwen3 fetcher drain and the engine.start() call run
            // inside the body so the state machine spans the entire
            // load pipeline (not just the parakeet ParakeetModel
            // init).
            let task = await sttEngine.enqueueLoad(language: language) {
                try await self.runSTTLoad(
                    language: language,
                    allowFetch: allowFetch
                )
            }

            if wait {
                // Back-compat path: await the load and return the
                // legacy 200 + STTStatus(loaded: true).
                // loaded == true so progress must be nil per the
                // /v1/stt/status contract (engine#145) — otherwise
                // consumers that read the load response directly
                // would render "Downloading... 100%" on a loaded
                // engine.
                do {
                    try await task.value
                } catch let asrError as Qwen3ASRError {
                    return mapQwen3BatchError(asrError)
                } catch let fetchFailure as FetchFailure {
                    return mapFetchFailure(fetchFailure)
                } catch {
                    return mapSTTLoadError(error)
                }
                return try jsonResponse(STTStatus(
                    loaded: true,
                    language: language.rawValue,
                    streaming: false,
                    progress: nil,
                    state: .ready,
                    lastError: nil,
                    encoderBackend: sttEngine.activeEncoderBackendLabel
                ))
            }

            // Fire-and-forget: return 202 immediately with the
            // current (loading) state. Consumers poll
            // `/v1/stt/status` to observe the .ready / .failed
            // transition.
            return try jsonResponse(
                STTStatus(
                    loaded: false,
                    language: language.rawValue,
                    streaming: false,
                    progress: nil,
                    state: .loading,
                    lastError: nil
                ),
                status: .accepted
            )
            #else
            return moduleNotBundled("stt")
            #endif
        }

        // STT: Batch transcribe — routes to the currently selected engine.
        router.post("/v1/stt/batch") { [self] request, context in
            let body: BatchSTTRequest
            do {
                let buffer = try await request.body.collect(upTo: context.maxUploadSize)
                body = try BatchSTTRequest.decodeWire(Data(buffer: buffer))
            } catch {
                return errorResponse(
                    status: .badRequest,
                    message: "Invalid request body: \(error.localizedDescription)",
                    code: "invalid_request"
                )
            }
            // Read active engine AFTER body upload finishes so an engine switch
            // mid-upload cannot race the atomic `expectedBackend` guard.
            let active = await MainActor.run { currentSTTEngine }
            if let expectedBackend = body.expectedBackend {
                let actualBackend: String
                switch active {
                case .appleSTT:
                    actualBackend = STTEngineCode.appleSTT.rawValue
                case .parakeet, .fastConformer:
                    #if canImport(STTModule)
                    actualBackend = YoozSTTEngine.shared.currentBackend.rawValue
                    #else
                    actualBackend = active.rawValue
                    #endif
                }
                if expectedBackend != actualBackend {
                    return errorResponse(
                        status: .conflict,
                        message: "Expected STT backend '\(expectedBackend)' but active backend is '\(actualBackend)'",
                        code: "backend_mismatch"
                    )
                }
            }
            let batchContext = body.context?.validated()

            switch active {
            case .parakeet, .fastConformer:
                #if canImport(STTModule)
                guard await ModuleRegistry.shared.isBundled("stt") else {
                    return moduleNotBundled("stt")
                }
                let language: STTLanguage
                do {
                    language = try parseLanguage(body.language)
                } catch let error as STTRequestError {
                    return errorResponse(
                        status: .badRequest,
                        message: error.message,
                        code: error.code
                    )
                }
                let engine = YoozSTTEngine.shared
                do {
                    try await engine.start(language: language)
                } catch {
                    return errorResponse(
                        status: .internalServerError,
                        message: error.localizedDescription,
                        code: "model_load_failed"
                    )
                }
                let mode = AudioMode(rawValue: body.mode) ?? .normal
                let wantsAligned = body.aligned ?? false
                if wantsAligned {
                    // qwen3 doesn't emit token-level timestamps —
                    // fall through to the plain transcribe path and
                    // return empty `tokens` rather than throwing
                    // `stt_not_loaded`. Callers that rely on
                    // alignment (whisper ChunkProcessor's chunk-
                    // boundary dedup) degrade gracefully to the
                    // un-aligned path on qwen3.
                    if engine.currentBackend == .qwen3ASRPreview {
                        return try await handleQwen3BatchRoute(
                            engine: engine,
                            request: body,
                            language: language,
                            context: batchContext,
                            aligned: true
                        )
                    }
                    // Parakeet already computes aligned tokens internally for
                    // the finalized/draft split; `batchTranscribeAligned`
                    // surfaces them. We still derive the full text from the
                    // token stream so the top-level `text` field stays
                    // consistent with the alignment.
                    let aligned: STTModule.TranscriptionResult
                    do {
                        aligned = try await engine.batchTranscribeAligned(
                            samples: body.samples,
                            mode: mode,
                            language: language,
                            context: batchContext,
                            biasingIntent: body.biasingIntent
                        )
                    } catch YoozSTTError.notReady {
                        // Distinguishable from silent-input 200s: callers
                        // get an explicit 503 when the model never came up.
                        return errorResponse(
                            status: .serviceUnavailable,
                            message: "STT model is not loaded; call /v1/stt/load first",
                            code: "stt_not_loaded"
                        )
                    } catch {
                        return errorResponse(
                            status: .internalServerError,
                            message: error.localizedDescription,
                            code: "stt_aligned_failed"
                        )
                    }
                    let wireTokens = aligned.tokens.map { tok in
                        AlignedToken(
                            text: tok.text,
                            start: tok.start,
                            end: tok.end
                        )
                    }
                    let fullText = aligned.text
                    return try jsonResponse(YoozEngineWire.TranscriptionResult(
                        text: fullText,
                        finalized: fullText,
                        draft: "",
                        language: language.rawValue,
                        tokens: wireTokens
                    ))
                }
                // Dispatch on the engine's active backend. The
                // legacy `batchTranscribe` path is Parakeet-only;
                // for qwen3 we route through
                // `batchTranscribeQwen3Throwing` which dispatches
                // to the `Qwen3ASRBackend` actor. Without this
                // dispatch, /v1/stt/batch with a qwen3-active
                // engine silently returned `.empty` because the
                // Parakeet `createBatchTranscriber` was nil after a
                // qwen3 load — the user saw "ASR not working" on
                // every qwen3 recording even though the model was
                // loaded and reported state=.ready.
                if engine.currentBackend == .qwen3ASRPreview {
                    return try await handleQwen3BatchRoute(
                        engine: engine,
                        request: body,
                        language: language,
                        context: batchContext,
                        aligned: false
                    )
                }
                let result: ParakeetResult
                do {
                    result = try await engine.batchTranscribeText(
                        samples: body.samples,
                        mode: mode,
                        language: language,
                        context: batchContext,
                        biasingIntent: body.biasingIntent
                    )
                } catch YoozSTTError.notReady {
                    return errorResponse(
                        status: .serviceUnavailable,
                        message: "STT model is not loaded for the requested language",
                        code: "stt_not_loaded"
                    )
                }
                return try jsonResponse(YoozEngineWire.TranscriptionResult(
                    text: result.text,
                    finalized: result.finalized,
                    draft: result.draft,
                    language: language.rawValue
                ))
                #else
                return moduleNotBundled("stt")
                #endif
            case .appleSTT:
                #if canImport(AppleSTTModule)
                guard await ModuleRegistry.shared.isBundled("apple_stt") else {
                    return moduleNotBundled("apple_stt")
                }
                let languageCode = body.language
                guard let language = AppleSTTLanguage.from(rawCode: languageCode) else {
                    return errorResponse(
                        status: .badRequest,
                        message: "Unknown language for Apple STT: \(languageCode)",
                        code: "invalid_language"
                    )
                }
                let engine = AppleSTTEngine.shared
                do {
                    try await engine.start(language: language)
                } catch {
                    return errorResponse(
                        status: .internalServerError,
                        message: error.localizedDescription,
                        code: "apple_stt_start_failed"
                    )
                }
                let wantsAligned = body.aligned ?? false
                do {
                    if wantsAligned {
                        let aligned = try await engine.batchTranscribeAligned(samples: body.samples, context: batchContext)
                        let wireTokens = aligned.tokens.map { tok in
                            AlignedToken(
                                text: tok.text,
                                start: tok.start,
                                end: tok.end
                            )
                        }
                        return try jsonResponse(YoozEngineWire.TranscriptionResult(
                            text: aligned.transcription,
                            finalized: aligned.transcription,
                            draft: "",
                            language: language.rawValue,
                            tokens: wireTokens
                        ))
                    }
                    let text = try await engine.batchTranscribe(samples: body.samples, context: batchContext)
                    return try jsonResponse(YoozEngineWire.TranscriptionResult(
                        text: text,
                        finalized: text,
                        draft: "",
                        language: language.rawValue
                    ))
                } catch {
                    return errorResponse(
                        status: .internalServerError,
                        message: error.localizedDescription,
                        code: "apple_stt_failed"
                    )
                }
                #else
                return moduleNotBundled("apple_stt")
                #endif
            }
        }

        return router
    }

    // MARK: - WebSocket Router

    private func buildWebSocketRouter() -> Router<BasicWebSocketRequestContext> {
        let wsRouter = Router(context: BasicWebSocketRequestContext.self)
        let sttLogger = Logging.Logger(label: "live.yooz.engine.stt.stream")
        #if canImport(STTModule)
        // One sink instance per server lifetime — file handle stays
        // owned by the actor. Per-request sinks would race on the
        // file URL and confuse lifecycle ("is this sink alive?").
        let metricsSink: any STTMetricsSink = makeSTTMetricsSink(
            optedIn: EngineConfig.telemetryOptedIn,
            fileURL: EngineConfig.sttMetricsFileURL
        )
        #endif

        wsRouter.ws("/v1/stt/stream") { [weak self] inbound, outbound, _ in
            let encoder = JSONEncoder()

            // Encode a WSSTTError and send it to the client. Used both
            // before the per-backend session setup (for early-fail
            // signalling) and inside the message loop. The `code` param
            // is optional so this matches the legacy single-arg call
            // sites; new code can pass typed `WSSTTErrorCode` values.
            func sendError(
                _ message: String, code: WSSTTErrorCode? = nil, resetID: UUID? = nil
            ) async {
                do {
                    let json = try encoder.encode(
                        WSSTTError(
                            type: "error", message: message, code: code, resetID: resetID
                        )
                    )
                    guard let jsonStr = String(data: json, encoding: .utf8) else { return }
                    try await outbound.write(.text(jsonStr))
                } catch {
                    sttLogger.error("Failed to send error message: \(error)")
                }
            }

            func sendResetAck(_ sessionGeneration: UInt64?, resetID: UUID?) async {
                do {
                    let json = try encoder.encode(
                        WSSTTResetAck(sessionGeneration: sessionGeneration, resetID: resetID)
                    )
                    guard let jsonStr = String(data: json, encoding: .utf8) else { return }
                    try await outbound.write(.text(jsonStr))
                } catch {
                    sttLogger.error("Failed to send reset ack: \(error)")
                }
            }

            // Resolve the active engine on connect; `POST /v1/stt/engine`
            // during the session cancels the task via `sttStreamCancel`
            // (installed below), which flips `shouldAbort` and the loop
            // exits at the next iteration so we cleanly close the socket.
            let active: STTEngineCode = await MainActor.run { [weak self] in
                self?.currentSTTEngine ?? .parakeet
            }

            // Wire cooperative cancellation. The closure we register in
            // `sttStreamCancel` flips an `AbortBox`; the handler checks it on
            // each message turn. We keep the flag in a reference type so the
            // closure and the loop share mutable state without awaits.
            let abort = AbortBox()
            await MainActor.run { [weak self] in
                self?.sttStreamCancel = { abort.flag = true }
            }

            // GPU admission: scope `beginInteractive()` / `endInteractive()`
            // strictly around active GPU-contending inference calls (Parakeet
            // `addAudio`/`finalize`, Qwen3 `finalize`, Apple STT `batchTranscribe`
            // on finalize) — never for the whole WebSocket lifetime — so an open,
            // idle prewarmed connection does not hold `interactiveActive >= 1`
            // across recordings and stall background TouchUp / prewarm calls for
            // the full agingInterval. `endInteractive()` is a non-throwing actor
            // method so cleanup still runs on error or Task cancellation.
            #if canImport(AppleSTTModule) || canImport(STTModule)
            func withInteractiveAdmission<T>(
                _ operation: () async throws -> T
            ) async rethrows -> T {
                await MLXAdmissionGate.shared.beginInteractive()
                do {
                    let result = try await operation()
                    await MLXAdmissionGate.shared.endInteractive()
                    return result
                } catch {
                    await MLXAdmissionGate.shared.endInteractive()
                    throw error
                }
            }
            #endif

            #if canImport(AppleSTTModule)
            // Apple STT streaming — Option A (batch-on-close, engine#123):
            // accept the WS handshake, buffer Float32 frames in memory, and
            // emit a single final WSSTTResult by running the buffered audio
            // through AppleSTTEngine.batchTranscribe(samples:) when the client
            // closes the stream (or aborts via setEngineType). Partial frames
            // carry empty text — clients show no preview during recording,
            // but `endSession()` receives the full transcript on close.
            //
            // A real partial-result path (SFSpeechAudioBufferRecognitionRequest /
            // SpeechAnalyzer on macOS 26+) can land later behind the same WS
            // contract without reshaping this code: partial frames would just
            // start arriving with non-empty text where today they carry "".
            if active == .appleSTT {
                func sendAppleResult(_ result: WSSTTResult) async {
                    do {
                        let json = try encoder.encode(result)
                        guard let jsonStr = String(data: json, encoding: .utf8) else {
                            sttLogger.error("Failed to convert encoded result to UTF-8 string")
                            return
                        }
                        try await outbound.write(.text(jsonStr))
                    } catch {
                        sttLogger.error("Failed to send STT result: \(error)")
                    }
                }

                var appleConfigured = false
                var appleBuffer: [Float] = []
                var appleContextState = WSSTTContextState()
                appleBuffer.reserveCapacity(16_000 * 30)  // ~30 s typical recording

                sttLogger.info("STT WebSocket client connected (apple_stt)")

                // Abort signal — set by `POST /v1/stt/engine` switching
                // away from apple_stt. We already emitted "Stream
                // cancelled" before exiting the loop; the post-loop
                // finalize block must skip emission of a redundant
                // empty `final` after the explicit error frame.
                var abortedDuringLoop = false

                do {
                for try await message in inbound.messages(maxSize: 10 * 1024 * 1024) {
                    if abort.flag {
                        await sendError("Stream cancelled: STT engine was switched")
                        appleBuffer.removeAll(keepingCapacity: false)
                        appleContextState.clearBoundContext()
                        abortedDuringLoop = true
                        break
                    }
                    switch message {
                    case .text(let text):
                        guard let data = text.data(using: .utf8) else {
                            sttLogger.warning("Received non-UTF8 text message")
                            continue
                        }
                        let frameType: WSSTTFrameType
                        do {
                            frameType = try JSONDecoder().decode(WSSTTFrameType.self, from: data)
                        } catch {
                            sttLogger.warning("Invalid text message frame (apple_stt)")
                            await sendError(
                                "Invalid message format",
                                code: .invalidMessageFormat
                            )
                            continue
                        }

                        switch frameType.type {
                        case STTStreamStartRequest.expectedType:
                            let startRequest: STTStreamStartRequest
                            do {
                                startRequest = try JSONDecoder().decode(
                                    STTStreamStartRequest.self,
                                    from: data
                                )
                            } catch {
                                sttLogger.warning("Invalid config message frame (apple_stt)")
                                await sendError(
                                    "Invalid message format",
                                    code: .invalidMessageFormat
                                )
                                continue
                            }

                            let languageCode = startRequest.language
                            guard let appleLanguage = AppleSTTLanguage.from(
                                rawCode: languageCode
                            ) else {
                                await sendError(
                                    "Unknown language for apple_stt: \(languageCode)",
                                    code: .unknownLanguage
                                )
                                continue
                            }
                            guard AppleSTTBackend.isAvailable(
                                localeIdentifier: appleLanguage.bcp47
                            ) else {
                                await sendError(
                                    "Language not supported by apple_stt: "
                                        + appleLanguage.rawValue,
                                    code: .languageNotSupportedByBackend
                                )
                                continue
                            }
                            var nextContextState = appleContextState
                            do {
                                try nextContextState.bind(startRequest.context)
                            } catch let bindError as WSSTTContextBindError {
                                await sendError(
                                    bindError.message,
                                    code: .staleSessionGeneration
                                )
                                continue
                            }
                            do {
                                try await AppleSTTEngine.shared.start(
                                    language: appleLanguage
                                )
                            } catch {
                                await sendError(
                                    "Failed to load Apple STT engine: "
                                        + error.localizedDescription,
                                    code: .modelLoadFailed
                                )
                                continue
                            }
                            appleContextState = nextContextState
                            appleConfigured = true
                            // Each `config` resets the transcript — mirrors
                            // the qwen3 session-reset semantics.
                            appleBuffer.removeAll(keepingCapacity: true)

                            do {
                                let ready = try encoder.encode(
                                    WSSTTReady(type: "ready", language: languageCode)
                                )
                                if let readyStr = String(data: ready, encoding: .utf8) {
                                    try await outbound.write(.text(readyStr))
                                }
                            } catch {
                                sttLogger.error("Failed to send ready message: \(error)")
                            }
                            let redactedContext = appleContextState.boundContext?.description ?? "none"
                            sttLogger.info(
                                "STT stream configured: language=\(languageCode), backend=apple_stt, context=\(redactedContext)"
                            )

                        case STTStreamResetRequest.expectedType:
                            let resetRequest: STTStreamResetRequest
                            do {
                                resetRequest = try JSONDecoder().decode(
                                    STTStreamResetRequest.self,
                                    from: data
                                )
                            } catch {
                                sttLogger.warning("Invalid reset message frame (apple_stt)")
                                await sendError(
                                    "Invalid message format",
                                    code: .invalidMessageFormat,
                                    resetID: frameType.resetID
                                )
                                continue
                            }

                            do {
                                try appleContextState.bind(resetRequest.context)
                            } catch let bindError as WSSTTContextBindError {
                                await sendError(
                                    bindError.message,
                                    code: .staleSessionGeneration,
                                    resetID: frameType.resetID
                                )
                                continue
                            }
                            appleBuffer.removeAll(keepingCapacity: true)
                            await sendResetAck(
                                appleContextState.boundContext?.sessionGeneration,
                                resetID: resetRequest.resetID
                            )
                            let redactedContext = appleContextState.boundContext?.description ?? "none"
                            sttLogger.info(
                                "STT stream reset: backend=apple_stt, context=\(redactedContext)"
                            )

                        default:
                            sttLogger.warning("Unsupported text frame type (apple_stt)")
                            await sendError(
                                "Invalid message format",
                                code: .invalidMessageFormat
                            )
                        }

                    case .binary(var buffer):
                        let byteCount = buffer.readableBytes
                        cadenceLogger.debug("ws frame in bytes=\(byteCount, privacy: .public)")
                        if byteCount % MemoryLayout<Float>.size != 0 {
                            await sendError(
                                "Audio frame byte count (\(byteCount)) is not a "
                                    + "multiple of Float32 size; expected raw "
                                    + "Float32 PCM at 16 kHz mono.",
                                code: .invalidAudioFrame
                            )
                            continue
                        }
                        let sampleCount = byteCount / MemoryLayout<Float>.size
                        guard sampleCount > 0 else { continue }

                        let samples: [Float] = buffer.withUnsafeReadableBytes { ptr in
                            [Float](unsafeUninitializedCapacity: sampleCount) { dest, initializedCount in
                                _ = UnsafeMutableRawBufferPointer(dest).copyBytes(
                                    from: UnsafeRawBufferPointer(ptr).prefix(sampleCount * MemoryLayout<Float>.size)
                                )
                                initializedCount = sampleCount
                            }
                        }

                        guard appleConfigured else {
                            sttLogger.warning("Audio received before config message (apple_stt)")
                            continue
                        }

                        appleBuffer.append(contentsOf: samples)

                        // Heartbeat partial — the batch backend can't emit
                        // intermediate text without running the recognizer
                        // per frame. Matches the qwen3 path's empty-partial
                        // contract so clients see the route is alive.
                        await sendAppleResult(WSSTTResult(
                            type: "partial",
                            text: "",
                            finalized: "",
                            draft: ""
                        ))
                    }
                }
                } catch is CancellationError {
                    sttLogger.info("STT WebSocket cancelled (apple_stt)")
                    appleBuffer.removeAll(keepingCapacity: false)
                    await MainActor.run { [weak self] in self?.sttStreamCancel = nil }
                    throw CancellationError()
                } catch {
                    sttLogger.error(
                        "STT WebSocket loop threw (apple_stt): \(String(describing: error))"
                    )
                    await sendError(
                        "Stream aborted: \(error.localizedDescription)",
                        code: .streamAborted
                    )
                    appleBuffer.removeAll(keepingCapacity: false)
                    sttLogger.info("STT WebSocket client disconnected (apple_stt, error)")
                    await MainActor.run { [weak self] in self?.sttStreamCancel = nil }
                    return
                }

                // Abort path: we already emitted "Stream cancelled" before
                // breaking out; don't follow it with a redundant empty
                // `final` frame. The client treats the error as terminal.
                if abortedDuringLoop {
                    appleBuffer.removeAll(keepingCapacity: false)
                    sttLogger.info("STT WebSocket client disconnected (apple_stt, aborted)")
                    await MainActor.run { [weak self] in self?.sttStreamCancel = nil }
                    return
                }

                // Clean close: finalize the buffered audio.
                if appleConfigured && !appleBuffer.isEmpty {
                    do {
                        let text = try await withInteractiveAdmission {
                            try await AppleSTTEngine.shared.batchTranscribe(
                                samples: appleBuffer
                            )
                        }
                        await sendAppleResult(WSSTTResult(
                            type: "final",
                            text: text,
                            finalized: text,
                            draft: ""
                        ))
                    } catch {
                        sttLogger.error(
                            "Apple STT batch failed: \(error.localizedDescription)"
                        )
                        await sendError(
                            "Apple STT batch failed: \(error.localizedDescription)",
                            code: .finalizeFailed
                        )
                    }
                } else {
                    // Client closed without sending audio (or without config).
                    // Emit an empty final for protocol symmetry — matches the
                    // qwen3 `.empty` branch so consumers can treat silent
                    // sessions uniformly.
                    await sendAppleResult(WSSTTResult(
                        type: "final",
                        text: "",
                        finalized: "",
                        draft: ""
                    ))
                }
                appleBuffer.removeAll(keepingCapacity: false)
                appleContextState.clearBoundContext()
                sttLogger.info("STT WebSocket client disconnected (apple_stt)")
                await MainActor.run { [weak self] in self?.sttStreamCancel = nil }
                return
            }
            #endif

            #if canImport(STTModule)
            let sttEngine = YoozSTTEngine.shared
            var transcriber: StreamingTranscriber?
            // Per-connection streaming session for the qwen3
            // backend. Owns its own audio buffer; the underlying
            // backend actor serializes concurrent transcribe calls.
            var qwen3Session: Qwen3ASRStreamingSession?
            var qwen3LanguageHint: String = "English"
            // Per-connection contextual biasing state with monotonic
            // sessionGeneration tracking (ENG-202).
            var contextState = WSSTTContextState()
            // Wall clock at session start for the telemetry record
            // emitted on `final`. Set when the qwen3 session is
            // configured (matches "stream start" semantics).
            var qwen3StreamStartedMs: UInt64?
            // True once we've sent the buffer-cap warning frame.
            // The frame is one-shot per connection so a long
            // dictation past the cap doesn't flood the client with
            // identical warnings.
            var qwen3BufferCapWarned = false

            // Encode a WSSTTResult to JSON and send via WebSocket
            func sendResult(_ result: WSSTTResult) async {
                do {
                    let json = try encoder.encode(result)
                    guard let jsonStr = String(data: json, encoding: .utf8) else {
                        sttLogger.error("Failed to convert encoded result to UTF-8 string")
                        return
                    }
                    try await outbound.write(.text(jsonStr))
                } catch {
                    sttLogger.error("Failed to send STT result: \(error)")
                }
            }

            // Send a one-shot non-fatal warning frame. `code` is a
            // typed enum; the wire still carries the snake_case
            // rawValue ("buffer_cap_reached", etc.) so clients
            // don't see a wire-shape change.
            func sendWarning(
                code: WSSTTWarningCode, message: String
            ) async {
                do {
                    let json = try encoder.encode(
                        WSSTTWarning(
                            type: "warning",
                            code: code,
                            message: message
                        )
                    )
                    guard let jsonStr = String(data: json, encoding: .utf8) else { return }
                    try await outbound.write(.text(jsonStr))
                } catch {
                    sttLogger.error("Failed to send warning: \(error)")
                }
            }

            // Build a Qwen3 telemetry record. `audioMs` is the
            // amount of audio actually consumed by the session
            // (post-cap if truncation happened). `errored` flips
            // when the stream tore down via an exception path so
            // dashboards can distinguish clean closes from drops.
            func buildQwen3Metric(
                audioMs: UInt32, fellBack: Bool, errored: Bool
            ) -> STTBackendMetrics {
                let endMs = DispatchTime.now().uptimeNanoseconds / 1_000_000
                let elapsed: UInt32
                if let started = qwen3StreamStartedMs {
                    elapsed = UInt32(min(endMs &- started, UInt64(UInt32.max)))
                } else {
                    elapsed = 0
                }
                let variant = STTBackendMetrics.defaultModelVariant(
                    for: .qwen3ASRPreview
                )
                return STTBackendMetrics(
                    backend: .qwen3ASRPreview,
                    modelVariant: variant,
                    audioDurationMs: audioMs,
                    timeToFirstTokenMs: nil,
                    endToEndLatencyMs: elapsed,
                    hardwareClass: SystemHardwareClassResolver().resolve(),
                    fellBackFromPreview: fellBack,
                    streamAborted: errored,
                    timestampUTC: Date()
                )
            }

            sttLogger.info("STT WebSocket client connected")

            // Use message-level API to handle fragmented frames automatically.
            // Max message size: 10MB (enough for ~2.7 min of 16kHz Float32 audio).
            //
            // We wrap the loop in do/catch so a thrown error inside
            // `inbound.messages(...)` (oversized frame, abrupt
            // disconnect mid-frame, framer decode error) does NOT
            // bypass the cleanup block below — without this, the
            // qwen3 session never gets `discard()`-ed, no telemetry
            // record fires, and the audio buffer (up to ~19 MB at
            // the 5-min cap) lingers on the actor's executor.
            do {
            for try await message in inbound.messages(maxSize: 10 * 1024 * 1024) {
                if abort.flag {
                    await sendError("Stream cancelled: STT engine was switched")
                    break
                }
                switch message {
                case .text(let text):
                    guard let data = text.data(using: .utf8) else {
                        sttLogger.warning("Received non-UTF8 text message")
                        continue
                    }
                    let frameType: WSSTTFrameType
                    do {
                        frameType = try JSONDecoder().decode(WSSTTFrameType.self, from: data)
                    } catch {
                        sttLogger.warning("Invalid text message frame")
                        await sendError(
                            "Invalid message format",
                            code: .invalidMessageFormat
                        )
                        continue
                    }

                    switch frameType.type {
                    case STTStreamStartRequest.expectedType:
                        // Config message: {"type":"config","language":"en","mode":"normal","context":...}
                        let startRequest: STTStreamStartRequest
                        do {
                            startRequest = try JSONDecoder().decode(
                                STTStreamStartRequest.self,
                                from: data
                            )
                        } catch {
                            sttLogger.warning("Invalid config message frame")
                            await sendError(
                                "Invalid message format",
                                code: .invalidMessageFormat
                            )
                            continue
                        }

                        let languageCode = startRequest.language
                        guard let language = STTLanguage.fromCode(languageCode) else {
                            await sendError(
                                "Unknown language: \(languageCode)",
                                code: .unknownLanguage
                            )
                            continue
                        }

                        guard language.isImplemented else {
                            await sendError(
                                "Language not implemented: \(language.displayName)",
                                code: .languageNotImplemented
                            )
                            continue
                        }

                        var nextContextState = contextState
                        do {
                            try nextContextState.bind(startRequest.context)
                        } catch let bindError as WSSTTContextBindError {
                            await sendError(
                                bindError.message,
                                code: .staleSessionGeneration
                            )
                            continue
                        }

                        // Branch on the active backend at config
                        // time. The qwen3 path opens a streaming
                        // session against the (already-loaded)
                        // backend actor; the Parakeet/FastConformer
                        // path creates a per-connection
                        // `StreamingTranscriber` exactly as before.
                        if sttEngine.currentBackend == .qwen3ASRPreview {
                            // Allow only languages the backend
                            // declares; the engine's `start` would
                            // otherwise refuse later anyway, but
                            // surfacing the error here keeps the
                            // protocol response immediate.
                            guard
                                STTBackendID.qwen3ASRPreview.supportedLanguages
                                    .contains(language)
                            else {
                                await sendError(
                                    "Language not supported by qwen3_asr_preview: "
                                        + language.displayName,
                                    code: .languageNotSupportedByBackend
                                )
                                continue
                            }

                            do {
                                try await sttEngine.start(language: language)
                            } catch {
                                await sendError(
                                    "Failed to load model: \(error.localizedDescription)",
                                    code: .modelLoadFailed
                                )
                                continue
                            }

                            contextState = nextContextState

                            // Discard any prior session — clients
                            // sending a second `config` reset the
                            // transcript. Mirrors how the legacy
                            // path overwrites `transcriber`.
                            if let existing = qwen3Session {
                                await existing.discard()
                            }
                            qwen3LanguageHint = language.qwen3LanguageHint
                            qwen3Session = Qwen3ASRStreamingSession(
                                languageHint: qwen3LanguageHint
                            )
                            qwen3StreamStartedMs =
                                DispatchTime.now().uptimeNanoseconds / 1_000_000
                            // Each `config` message starts a brand-new
                            // session with an empty buffer; the cap
                            // warning is one-shot per session, not per
                            // WS connection, so the prior session's
                            // flag must not silence the next session's
                            // truncation.
                            qwen3BufferCapWarned = false

                            do {
                                let ready = try encoder.encode(
                                    WSSTTReady(type: "ready", language: languageCode)
                                )
                                if let readyStr = String(data: ready, encoding: .utf8) {
                                    try await outbound.write(.text(readyStr))
                                }
                            } catch {
                                sttLogger.error("Failed to send ready message: \(error)")
                            }
                            let redactedContext = contextState.boundContext?.description ?? "none"
                            sttLogger.info(
                                "STT stream configured: language=\(languageCode), backend=qwen3_asr_preview, context=\(redactedContext)"
                            )
                            continue
                        }

                        do {
                            try await sttEngine.start(language: language)
                        } catch {
                            await sendError(
                                "Failed to load model: \(error.localizedDescription)",
                                code: .modelLoadFailed
                            )
                            continue
                        }

                        contextState = nextContextState
                        let mode = AudioMode(rawValue: startRequest.mode) ?? .normal
                        transcriber = sttEngine.createBatchTranscriber(mode: mode)

                        do {
                            let ready = try encoder.encode(WSSTTReady(type: "ready", language: languageCode))
                            if let readyStr = String(data: ready, encoding: .utf8) {
                                try await outbound.write(.text(readyStr))
                            }
                        } catch {
                            sttLogger.error("Failed to send ready message: \(error)")
                        }
                        let redactedContext = contextState.boundContext?.description ?? "none"
                        sttLogger.info("STT stream configured: language=\(languageCode), mode=\(mode.rawValue), context=\(redactedContext)")

                    case STTStreamResetRequest.expectedType:
                        let resetRequest: STTStreamResetRequest
                        do {
                            resetRequest = try JSONDecoder().decode(
                                STTStreamResetRequest.self,
                                from: data
                            )
                        } catch {
                            sttLogger.warning("Invalid reset message frame")
                            await sendError(
                                "Invalid message format",
                                code: .invalidMessageFormat,
                                resetID: frameType.resetID
                            )
                            continue
                        }

                        do {
                            try contextState.bind(resetRequest.context)
                        } catch let bindError as WSSTTContextBindError {
                            await sendError(
                                bindError.message,
                                code: .staleSessionGeneration,
                                resetID: frameType.resetID
                            )
                            continue
                        }

                        if let existing = qwen3Session {
                            await existing.discard()
                            qwen3Session = Qwen3ASRStreamingSession(
                                languageHint: qwen3LanguageHint
                            )
                            qwen3StreamStartedMs =
                                DispatchTime.now().uptimeNanoseconds / 1_000_000
                            qwen3BufferCapWarned = false
                        } else {
                            transcriber?.reset()
                        }

                        await sendResetAck(contextState.boundContext?.sessionGeneration, resetID: resetRequest.resetID)
                        let redactedContext = contextState.boundContext?.description ?? "none"
                        sttLogger.info("STT stream reset: context=\(redactedContext)")

                    default:
                        sttLogger.warning("Unsupported text frame type")
                        await sendError(
                            "Invalid message format",
                            code: .invalidMessageFormat
                        )
                    }

                case .binary(var buffer):
                    let byteCount = buffer.readableBytes
                    // Cadence telemetry (engine #118). `.debug` to avoid
                    // per-frame log spam in production; elevate via
                    // `log config --subsystem live.yooz.engine
                    //  --mode level:debug` when investigating.
                    cadenceLogger.debug("ws frame in bytes=\(byteCount, privacy: .public)")
                    // Reject obviously-malformed frames early. The
                    // protocol expects a multiple of `Float32`-sized
                    // bytes; partial-sample frames are dropped with a
                    // typed error so the client can correct rather
                    // than silently corrupting the buffer.
                    if byteCount % MemoryLayout<Float>.size != 0 {
                        await sendError(
                            "Audio frame byte count (\(byteCount)) is not a "
                                + "multiple of Float32 size; expected raw "
                                + "Float32 PCM at 16 kHz mono.",
                            code: .invalidAudioFrame
                        )
                        continue
                    }
                    let sampleCount = byteCount / MemoryLayout<Float>.size
                    guard sampleCount > 0 else { continue }

                    // Safe copy into aligned Float array via raw byte copy
                    let samples: [Float] = buffer.withUnsafeReadableBytes { ptr in
                        [Float](unsafeUninitializedCapacity: sampleCount) { dest, initializedCount in
                            _ = UnsafeMutableRawBufferPointer(dest).copyBytes(
                                from: UnsafeRawBufferPointer(ptr).prefix(sampleCount * MemoryLayout<Float>.size)
                            )
                            initializedCount = sampleCount
                        }
                    }

                    if let session = qwen3Session {
                        let outcome: Qwen3ASRStreamingSession.PushOutcome
                        do {
                            outcome = try await session.push(samples: samples)
                        } catch let sessionError as Qwen3ASRStreamingSession.SessionError {
                            await sendError(
                                "Streaming session error: \(sessionError.description)",
                                code: .sessionError
                            )
                            continue
                        } catch {
                            await sendError(
                                "Streaming session error: \(error.localizedDescription)",
                                code: .sessionError
                            )
                            continue
                        }
                        // Detect a buffer-cap hit: push() silently
                        // truncates past the soft cap. Fire a
                        // one-shot warning frame the first time
                        // truncation happens — including the very
                        // first chunk that partially crosses the cap,
                        // not just subsequent fully-rejected chunks.
                        // The flag is reset when the client sends a
                        // second `config` (transcript reset), so a
                        // long dictation that re-configs mid-stream
                        // still gets a warning per session.
                        if outcome.truncated && !qwen3BufferCapWarned {
                            qwen3BufferCapWarned = true
                            await sendWarning(
                                code: .bufferCapReached,
                                message:
                                    "Audio buffer reached the streaming "
                                    + "cap. Additional audio is being "
                                    + "discarded. The transcript on "
                                    + "`final` reflects the buffered "
                                    + "audio only."
                            )
                        }
                        // Heartbeat partial — qwen3's streaming model
                        // doesn't expose intermediate text without a
                        // re-prefill on every chunk, so the partial
                        // text fields stay empty until `final`.
                        await sendResult(WSSTTResult(
                            type: "partial",
                            text: "",
                            finalized: "",
                            draft: ""
                        ))
                        continue
                    }

                    guard let transcriber = transcriber else {
                        sttLogger.warning("Audio received before config message")
                        continue
                    }

                    let result = await withInteractiveAdmission {
                        transcriber.addAudio(samples: samples)
                    }

                    let wsResult = WSSTTResult(
                        type: "partial",
                        text: result.text,
                        finalized: result.finalized,
                        draft: result.draft
                    )
                    // Cadence telemetry (engine #118). `text_len` lets a
                    // reviewer correlate this outbound line with the
                    // matching StreamingTranscriber frame log; `type` is
                    // always "partial" at this site so it would carry no
                    // information on its own.
                    cadenceLogger.debug("ws result out type=\(wsResult.type, privacy: .public) text_len=\(wsResult.text.count, privacy: .public)")
                    await sendResult(wsResult)
                }
            }
            } catch is CancellationError {
                // Outer Task was cancelled (server stop, peer
                // dropped, etc.). Run the same cleanup as a clean
                // disconnect so the qwen3 session is `discard()`-ed
                // and a metric record fires with the audio actually
                // consumed before the cancel.
                if let session = qwen3Session {
                    let audioMs = await session.audioDurationMs
                    await session.discard()
                    qwen3Session = nil
                    let metric = buildQwen3Metric(
                        audioMs: audioMs,
                        fellBack: false,
                        errored: true
                    )
                    await metricsSink.record(metric)
                }
                sttLogger.info("STT WebSocket cancelled")
                throw CancellationError()
            } catch {
                // The message loop threw — oversized frame past the
                // 10 MB cap, abrupt connection drop with a partial
                // frame in flight, framer decode error. Run the
                // qwen3 session cleanup we would otherwise miss,
                // emit one error frame to the client (best-effort),
                // and emit a metric record so dashboards see the
                // drop rate.
                sttLogger.error(
                    "STT WebSocket loop threw: \(String(describing: error))"
                )
                await sendError(
                    "Stream aborted: \(error.localizedDescription)",
                    code: .streamAborted
                )
                if let session = qwen3Session {
                    let audioMs = await session.audioDurationMs
                    await session.discard()
                    qwen3Session = nil
                    let metric = buildQwen3Metric(
                        audioMs: audioMs,
                        fellBack: false,
                        errored: true
                    )
                    await metricsSink.record(metric)
                }
                sttLogger.info("STT WebSocket client disconnected (error)")
                return
            }

            // Client disconnected cleanly; finalize whichever
            // session is active.
            if let session = qwen3Session {
                do {
                    let final = try await withInteractiveAdmission {
                        try await session.finalize()
                    }
                    await sendResult(WSSTTResult(
                        type: "final",
                        text: final.text,
                        finalized: final.text,
                        draft: ""
                    ))
                    // Telemetry — opt-in via EngineConfig. The
                    // hoisted sink lives for the server's lifetime;
                    // a `DiscardingMetricsSink` swallows the record
                    // when the user hasn't enabled local telemetry.
                    let metric = buildQwen3Metric(
                        audioMs: final.audioDurationMs,
                        fellBack: false,
                        errored: false
                    )
                    await metricsSink.record(metric)
                } catch Qwen3ASRStreamingSession.SessionError.empty {
                    // Client disconnected without sending audio. Emit
                    // an empty `final` for protocol symmetry.
                    await sendResult(WSSTTResult(
                        type: "final",
                        text: "",
                        finalized: "",
                        draft: ""
                    ))
                } catch let sessionError as Qwen3ASRStreamingSession.SessionError {
                    sttLogger.error(
                        "Qwen3 streaming finalize failed: \(sessionError.description)"
                    )
                    await sendError(
                        "Streaming finalize failed: \(sessionError.description)",
                        code: .finalizeFailed
                    )
                    let metric = buildQwen3Metric(
                        audioMs: await session.audioDurationMs,
                        fellBack: false,
                        errored: true
                    )
                    await metricsSink.record(metric)
                } catch {
                    sttLogger.error(
                        "Qwen3 streaming finalize failed: \(error.localizedDescription)"
                    )
                    await sendError(
                        "Streaming finalize failed: \(error.localizedDescription)",
                        code: .finalizeFailed
                    )
                    let metric = buildQwen3Metric(
                        audioMs: await session.audioDurationMs,
                        fellBack: false,
                        errored: true
                    )
                    await metricsSink.record(metric)
                }
            } else if let transcriber = transcriber {
                let finalResult = await withInteractiveAdmission {
                    transcriber.finalize()
                }
                await sendResult(WSSTTResult(
                    type: "final",
                    text: finalResult.text,
                    finalized: finalResult.finalized,
                    draft: finalResult.draft
                ))
            }

            contextState.clearBoundContext()
            sttLogger.info("STT WebSocket client disconnected")
            await MainActor.run { [weak self] in self?.sttStreamCancel = nil }
            #else
            // Lite variant: no MLX STT linked, so streaming isn't available.
            await sendError("Streaming STT is not bundled in this build variant")
            await MainActor.run { [weak self] in self?.sttStreamCancel = nil }
            #endif
        }

        // `/v1/events` (engine#226): a live push feed of `EngineEvent`s —
        // model-selection changes, load-state transitions, download
        // progress, residency changes — across every module. One-directional
        // (server → client); the handler never reads `inbound` for content,
        // only to detect the client closing the socket.
        //
        // Structured as a `withTaskGroup` race: whichever side ends FIRST —
        // the send loop (failed `outbound.write`, e.g. broken pipe) or the
        // inbound drain (client closed the socket) — cancels the other, and
        // the closure returns so Hummingbird tears the connection down.
        // Cancelling the send child is also what releases the
        // `EngineEventBus` subscription (the bus stream's `onTermination`
        // fires on cancellation). The earlier shape — send loop on a bare
        // `Task` with a `defer { cancel() }` AFTER the inbound drain —
        // leaked the subscription whenever the write path died while the
        // read path stayed open (half-open TCP: sleep/wake, VPN drop): the
        // broken-out send loop stopped consuming, nothing fired
        // `onTermination`, and the subscriber's bus buffer sat registered
        // until the socket fully died (PR #239 review finding).
        let eventsLogger = Logging.Logger(label: "live.yooz.engine.events.stream")
        wsRouter.ws("/v1/events") { inbound, outbound, _ in
            let stream = await EngineEventBus.shared.subscribe()
            await withTaskGroup(of: Void.self) { group in
                group.addTask {
                    let encoder = JSONEncoder()
                    for await event in stream {
                        do {
                            let data = try encoder.encode(event)
                            guard let text = String(data: data, encoding: .utf8) else { continue }
                            try await outbound.write(.text(text))
                        } catch {
                            eventsLogger.debug("events stream: send failed, closing: \(error)")
                            break
                        }
                    }
                }
                group.addTask {
                    do {
                        for try await _ in inbound.messages(maxSize: 1024) {
                            // No client-sent content is expected; draining
                            // `inbound` is only how this handler observes
                            // the client closing the connection.
                        }
                    } catch {
                        eventsLogger.debug("events stream: inbound closed with error: \(error)")
                    }
                }
                // First child to finish wins; cancel the other so the
                // closure returns promptly on either exit path.
                await group.next()
                group.cancelAll()
            }
        }

        return wsRouter
    }
}

enum STTRequestError: Error {
    case invalidLanguage(String)
    case notImplemented(String)

    var message: String {
        switch self {
        case .invalidLanguage(let code): return "Unknown language: \(code)"
        case .notImplemented(let name): return "Language not implemented: \(name)"
        }
    }

    var code: String {
        switch self {
        case .invalidLanguage: return "invalid_language"
        case .notImplemented: return "not_implemented"
        }
    }
}

// MARK: - WebSocket cancel box

/// Shared single-flag abort signal for WebSocket STT sessions. Writes come
/// from the `sttStreamCancel` closure set by `POST /v1/stt/engine`; reads
/// happen at each loop turn in the WebSocket handler. The class is
/// intentionally unchecked-Sendable — it holds a single `Bool` and the
/// WebSocket handler never mutates it, so the "only flips" contract is
/// safe without a lock.
final class AbortBox: @unchecked Sendable {
    var flag: Bool = false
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
    /// Build a single-model entry for the `/v1/llm/*` responses.
    /// `latencyHintMs` comes from `LLMModelType.latencyHintMs` (the
    /// registry single source of truth; a private copy here went stale
    /// across the v2 -> v3 repoint, PR #283 review). Keeps the JSON wire
    /// shape homogeneous across GET + preload + unload responses.
    nonisolated static func infoEntry(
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
            // engine#308: the alias the catalogue already accepts on input,
            // now visible on output so a consumer can match its own config.
            huggingFaceID: modelType.huggingFaceID
        )
    }

    /// Build the full `GET /v1/llm/models` body: one row per catalogued
    /// model (engine#303), not a hardcoded light/quality pair — this is the
    /// "what can I choose from" surface for consumer apps. Async because the
    /// load state + preferred-model flag live inside the TouchUpEngine actor.
    nonisolated static func buildLLMModelsResponse() async -> LLMModelsResponse {
        let info = await TouchUpEngine.shared.getModelInfo()
        let current = await TouchUpEngine.shared.preferredModel.rawValue
        return LLMModelsResponse(
            current: current,
            available: info.map { infoEntry(for: $0.type, loaded: $0.isLoaded) }
        )
    }
    #endif
}
