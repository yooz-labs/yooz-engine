// InfiniteEngine.swift
// InfiniteModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import os.log

let infiniteEngineLogger = Logger(
    subsystem: "live.yooz.engine",
    category: "InfiniteEngine"
)

public enum InfiniteError: Error, LocalizedError, Sendable, Equatable {
    case invalidModel(String)
    case modelUnavailable(String)
    case modelSetFailed(String)
    case sessionNotFound(String)
    case invalidSessionInput(String)
    case sessionLimitExceeded(Int)
    case generationUnavailable(String)
    case generationFailed(String)
    /// `session` has no checkpoint matching `checkpoint` (an explicit id
    /// that doesn't exist, or no checkpoint at all when one was implied,
    /// e.g. resuming/forking a session that was never checkpointed).
    case checkpointNotFound(session: String, checkpoint: String)
    /// A checkpoint's on-disk contents failed
    /// `InfiniteSessionStore.verify(manifest:against:session:checkpoint:)`
    /// at resume time (schema/model/tokenizer mismatch, or a tampered
    /// `tokens.bin`). Carries the `SessionIntegrityError.description`.
    case checkpointIntegrity(String)
    /// `session` is currently `.generating` (a generate is in flight);
    /// concurrent append/generate/checkpoint/resume/fork/delete calls for
    /// the same session must wait rather than race the backend actor.
    case sessionBusy(String)

    public var errorDescription: String? {
        switch self {
        case .invalidModel(let id):
            return "Unknown Infinite model: \(id)"
        case .modelUnavailable(let id):
            return "Infinite model is unavailable on this system: \(id)"
        case .modelSetFailed(let reason):
            return "Failed to set Infinite model: \(reason)"
        case .sessionNotFound(let id):
            return "Unknown Infinite session: \(id)"
        case .invalidSessionInput(let reason):
            return "Invalid Infinite session input: \(reason)"
        case .sessionLimitExceeded(let limit):
            return "Infinite session limit exceeded: \(limit)"
        case .generationUnavailable(let reason):
            return "Infinite generation is unavailable: \(reason)"
        case .generationFailed(let reason):
            return "Infinite generation failed: \(reason)"
        case .checkpointNotFound(let session, let checkpoint):
            return "Unknown Infinite checkpoint '\(checkpoint)' for session '\(session)'"
        case .checkpointIntegrity(let reason):
            return "Infinite checkpoint integrity check failed: \(reason)"
        case .sessionBusy(let id):
            return "Infinite session '\(id)' is busy (a generate is in flight)"
        }
    }
}

public actor InfiniteEngine {
    public static let shared = InfiniteEngine()

    public nonisolated static let maxActiveSessions = 16
    /// Most sessions allowed live (KV cache resident) at once (engine#266).
    /// Opening/resuming a session beyond this budget auto-parks the
    /// least-recently-touched other hot session first — see
    /// `enforceHotBudget`. Independent of `maxActiveSessions`: a session can
    /// be tracked (counted against the 16 cap) while parked, contributing
    /// nothing to RAM.
    static let maxHotSessions = 2
    public nonisolated static var cleanupPolicy: String {
        "explicit_delete_or_process_exit;max_active_sessions=\(maxActiveSessions)"
    }

    public private(set) var activeModel: InfiniteModelSelection = .gemma4E4B1M
    /// The model whose weights are actually resident. Assigned by the
    /// inference backend once a model is fully loaded (Phase 7); until then it
    /// stays `nil`, so `isLoaded` is `false` and `status().state` never reaches
    /// `ready` by design.
    private var loadedModel: InfiniteModelSelection?
    private var preparedBackend: InfiniteBackendHandle?
    /// The real MLX backend, lazily loaded on first generate for a
    /// Swift-runtime-supported model (Phase 7).
    private var loadedBackend: MLXInfiniteBackend?
    /// In-flight loads keyed by selection, so concurrent first-generate calls
    /// for the same model await one load rather than each loading the (multi-GB)
    /// model — the actor releases isolation across the `await`, so without this
    /// two callers could both see `loadedBackend == nil` and double-load. Keyed
    /// (not a single slot) because more than one model is now
    /// `swiftRuntimeSupported` (Qwen + Gemma4 26B): a single slot let a
    /// concurrent load of a *different* model clobber it and trigger duplicate
    /// multi-GB loads.
    private var loadTasks: [InfiniteModelSelection: Task<MLXInfiniteBackend, Error>] = [:]
    private var lastLoadError: String?
    var sessions: [String: SessionRecord] = [:]
    private let backendAdapter: any InfiniteBackendAdapter
    /// Durable checkpoint storage (engine#266). Reads `YOOZ_INFINITE_SESSIONS_DIR`
    /// at init time — same env-override convention as `InfiniteSessionStoreTests`
    /// — so tests can point a fresh `InfiniteEngine()` at an isolated temp root.
    let store: InfiniteSessionStore

    init(
        backendAdapter: any InfiniteBackendAdapter = CatalogInfiniteBackendAdapter(),
        store: InfiniteSessionStore = InfiniteSessionStore()
    ) {
        self.backendAdapter = backendAdapter
        self.store = store
    }

    /// Restore the engine to its freshly-initialized state: no active sessions,
    /// no prepared backend, no remembered load error, and the default active
    /// model. The process-wide `shared` actor accumulates state across calls
    /// (sessions, a preloaded `preparedBackend`), so tests that exercise the
    /// served routes against `shared` must call this in both `setUp` and
    /// `tearDown` to stay independent of execution order.
    public func reset() {
        sessions.removeAll()
        preparedBackend = nil
        loadedBackend = nil
        for task in loadTasks.values { task.cancel() }
        loadTasks.removeAll()
        loadedModel = nil
        lastLoadError = nil
        activeModel = .gemma4E4B1M
    }

    /// Load (or reuse) the MLX backend for `selection`, serializing concurrent
    /// first-generate calls for the same model through one keyed in-flight task
    /// so the (multi-GB) weights load at most once.
    ///
    /// In-flight loads are keyed by selection because more than one model is now
    /// `swiftRuntimeSupported` (`qwen35B1M` + Gemma4 26B): a single in-flight
    /// slot let a concurrent load of a *different* model clobber it and trigger
    /// duplicate loads. Only one model stays resident in `loadedBackend`; a load
    /// for a different selection evicts the previous one (last write wins).
    func loadBackend(
        for selection: InfiniteModelSelection
    ) async throws -> MLXInfiniteBackend {
        if let loaded = loadedBackend, loaded.selection == selection {
            return loaded
        }
        // Fast-fail before paying for a multi-GB load the swap below would
        // refuse anyway (see the authoritative re-check pre-swap).
        if let previous = loadedBackend, previous.selection != selection {
            try requireNoGeneratingSessions(under: previous.selection)
        }
        if let inFlight = loadTasks[selection] {
            return try await inFlight.value
        }
        let task = Task { try await MLXInfiniteBackend.load(selection.descriptor) }
        loadTasks[selection] = task
        defer { loadTasks[selection] = nil }
        do {
            let backend = try await task.value
            // Backend eviction parking (engine#266): the previous backend
            // (if any, and if it's actually a different model) is about to
            // be orphaned by the reassignment below. A session mid-generate
            // on it would lose its live KV state when it deallocates, so
            // the switch REFUSES (`session_busy`; re-checked here because a
            // generate may have started during the load above) — then every
            // remaining hot session is checkpointed + released so its KV
            // state survives on disk instead of silently vanishing.
            if let previous = loadedBackend, previous.selection != selection {
                try requireNoGeneratingSessions(under: previous.selection)
                await parkHotSessions(usingSelection: previous.selection, backend: previous)
            }
            loadedBackend = backend
            loadedModel = selection
            lastLoadError = nil
            return backend
        } catch is CancellationError {
            // `reset()` cancels in-flight loads; surface cooperative cancellation
            // as-is rather than mislabeling it a model-load failure (which would
            // also disagree with the CancellationError a concurrent joiner sees).
            throw CancellationError()
        } catch let error as InfiniteError {
            if case .sessionBusy = error {
                // A busy refusal is backpressure, not a load failure; do
                // not surface it through `lastLoadError`/status.
                throw error
            }
            lastLoadError = error.localizedDescription
            throw error
        } catch {
            lastLoadError = error.localizedDescription
            throw InfiniteError.modelSetFailed(error.localizedDescription)
        }
    }

    public var isLoaded: Bool {
        loadedModel == activeModel
    }

    public func availableModels() -> [InfiniteModelInfo] {
        let models = InfiniteModelSelection.allCases.map { info(for: $0) }
        precondition(
            models.filter(\.isActive).count == 1,
            "Infinite picker must expose exactly one active row"
        )
        return models
    }

    public func setActiveModel(
        _ selection: InfiniteModelSelection,
        preload: Bool
    ) async throws -> InfiniteModelInfo {
        guard isModelSelectable(selection) else {
            throw InfiniteError.modelUnavailable(selection.rawValue)
        }
        // engine#266 review: refuse the picker switch itself, not just the
        // lazy `loadBackend` swap a later append/generate would trigger —
        // a user clicking a different model row must get an immediate,
        // clear `session_busy` rather than an apparently-successful switch
        // that only fails (or silently evicts) on the next unrelated call.
        if let residentSelection = loadedModel, residentSelection != selection {
            try requireNoGeneratingSessions(under: residentSelection)
        }

        let nextPreparedBackend: InfiniteBackendHandle?
        if preload {
            do {
                nextPreparedBackend = try await backendAdapter.prepare(selection.descriptor)
            } catch {
                lastLoadError = error.localizedDescription
                throw InfiniteError.modelSetFailed(error.localizedDescription)
            }
        } else {
            nextPreparedBackend = preparedBackend?.selection == selection ? preparedBackend : nil
        }

        activeModel = selection
        preparedBackend = nextPreparedBackend
        lastLoadError = nil

        return info(for: selection)
    }

    public func status() -> InfiniteStatus {
        InfiniteStatus(
            loaded: isLoaded,
            modelId: activeModel.rawValue,
            progress: nil,
            state: state,
            activeSessions: sessions.count,
            maxContextTokens: activeModel.maxContextTokens,
            ramTier: activeModel.ramTier,
            backendKind: activeModel.backendKind,
            cleanupPolicy: Self.cleanupPolicy,
            resources: resourceMetrics(for: activeModel),
            lastError: lastLoadError
        )
    }

    public func listSessions() -> [InfiniteSessionInfo] {
        sessions.values
            .sorted { $0.createdAt < $1.createdAt }
            .map(sessionInfo)
    }

    public func session(id: String) throws -> InfiniteSessionInfo {
        try sessionInfo(for: id)
    }

    public func createSession(
        request: InfiniteCreateSessionRequest
    ) throws -> InfiniteSessionInfo {
        guard sessions.count < Self.maxActiveSessions else {
            throw InfiniteError.sessionLimitExceeded(Self.maxActiveSessions)
        }
        let selection = try sessionSelection(modelId: request.modelId)
        guard isModelSelectable(selection) else {
            throw InfiniteError.modelUnavailable(selection.rawValue)
        }
        let turnPolicy = try sessionTurnPolicy(request.turnPolicy)
        let kvKnobs = try resolvedKVKnobs(request: request, selection: selection)
        let now = Self.timestamp()
        let id = UUID().uuidString
        let record = SessionRecord(
            id: id,
            selection: selection,
            label: request.label,
            createdAt: now,
            updatedAt: now,
            turnPolicy: turnPolicy,
            kvBits: kvKnobs.kvBits,
            kvGroupSize: kvKnobs.kvGroupSize,
            kvScheme: kvKnobs.kvScheme
        )
        sessions[id] = record
        return sessionInfo(record)
    }

    /// Validates `raw` (from `InfiniteCreateSessionRequest.turnPolicy`)
    /// against `SessionKnobs.turnPolicy`'s two known wire strings; `nil`/
    /// empty defaults to `"turn_commit"` (engine#267).
    private func sessionTurnPolicy(_ raw: String?) throws -> String {
        guard let raw, !raw.isEmpty else {
            return InfiniteTurnPolicy.turnCommit.rawValue
        }
        guard InfiniteTurnPolicy(rawValue: raw) != nil else {
            throw InfiniteError.invalidSessionInput("unknown turnPolicy '\(raw)'")
        }
        return raw
    }

    /// `kvBits`/`kvGroupSize`/`kvScheme` resolved and validated at session
    /// creation (engine#268) — the sole enforcement point for the
    /// Qwen-only quantized-KV rule, so a Gemma4 request is rejected here,
    /// before a session (let alone a backend) ever exists, and never
    /// reaches `QuantizedKVCache.update()`'s `fatalError` on Gemma4Text's
    /// direct-`cache.update()` attention path.
    private struct ResolvedKVKnobs {
        let kvBits: Int?
        let kvGroupSize: Int?
        let kvScheme: String?
    }

    private static let affineSchemeBits: [String: Int] = ["affine4": 4, "affine8": 8]

    private func resolvedKVKnobs(
        request: InfiniteCreateSessionRequest,
        selection: InfiniteModelSelection
    ) throws -> ResolvedKVKnobs {
        var bits = request.kvBits
        if let scheme = request.kvScheme {
            guard let schemeBits = Self.affineSchemeBits[scheme] else {
                throw InfiniteError.invalidSessionInput(
                    "unknown kvScheme '\(scheme)'; expected 'affine4' or 'affine8'"
                )
            }
            if let requestedBits = request.kvBits, requestedBits != schemeBits {
                throw InfiniteError.invalidSessionInput(
                    "kvScheme '\(scheme)' implies \(schemeBits)-bit KV quantization, "
                        + "contradicting kvBits=\(requestedBits)"
                )
            }
            bits = schemeBits
        }

        guard let bits else {
            guard request.kvGroupSize == nil else {
                throw InfiniteError.invalidSessionInput("kvGroupSize requires kvBits or kvScheme")
            }
            return ResolvedKVKnobs(kvBits: nil, kvGroupSize: nil, kvScheme: nil)
        }

        guard bits == 4 || bits == 8 else {
            throw InfiniteError.invalidSessionInput("kvBits must be 4 or 8, got \(bits)")
        }
        guard selection.supportsQuantizedKVCache else {
            throw InfiniteError.invalidSessionInput(
                "quantized KV cache is Qwen-only in v1; \(selection.rawValue) does not support kvBits"
            )
        }

        return ResolvedKVKnobs(kvBits: bits, kvGroupSize: request.kvGroupSize, kvScheme: request.kvScheme)
    }

    public func append(
        sessionID: String,
        request: InfiniteAppendSessionRequest
    ) async throws -> InfiniteAppendSessionResponse {
        // Session existence is checked first so a bad id maps to 404
        // session_not_found rather than 400 invalid_session_input (matches
        // generate()'s ordering).
        let (record0, wasParked) = try beginBusyOperation(sessionID: sessionID)
        var record = record0
        // Tracks whether `ensureLiveBackendState` completed for THIS call.
        // `record.hasLiveBackendState` alone can't be trusted on the failure
        // path below: it's a ratchet that, once set true, is never reset
        // false again (not even by parking), so a session parked in an
        // earlier call already reads `true` here before this call has done
        // anything — indistinguishable from "this call just made it live".
        // Restoring `wasParked ? .parked : .open` (this call's own prior
        // state) on failure is only wrong when this call itself is what
        // made the session live, which is exactly what `becameLive` tracks.
        var becameLive = false
        do {
            guard !request.text.isEmpty else {
                throw InfiniteError.invalidSessionInput("append text must not be empty")
            }
            let selection = record.selection
            guard isModelSelectable(selection) else {
                throw InfiniteError.modelUnavailable(selection.rawValue)
            }
            try requireSwiftRuntimeSupport(selection)

            // Loads the real backend lazily — appendTokens does real GPU work
            // (chunked prefill onto the session's durable KV cache), unlike the
            // pre-#265 bookkeeping-only append.
            let backend = try await loadBackend(for: selection)
            record = try await ensureLiveBackendState(record: record, wasParked: wasParked, backend: backend)
            becameLive = true

            let outcome: SessionAppendOutcome
            do {
                outcome = try await backend.appendTokens(id: sessionID, text: request.text)
            } catch is CancellationError {
                infiniteEngineLogger.debug(
                    "Infinite append cancelled for session \(sessionID, privacy: .public)"
                )
                throw CancellationError()
            } catch let error as InfiniteError {
                throw error
            } catch {
                infiniteEngineLogger.error(
                    "Infinite append failed for session \(sessionID, privacy: .public): \(error.localizedDescription, privacy: .public)"
                )
                throw InfiniteError.generationFailed(error.localizedDescription)
            }

            record.inputCharacters += request.text.count
            record.tokenCount = outcome.totalTokenCount
            record.updatedAt = Self.timestamp()
            record.state = .open
            sessions[sessionID] = record
            let contextWindow = record.selection.maxContextTokens
            if record.tokenCount > contextWindow {
                let detail = "\(record.tokenCount) tokens vs \(contextWindow)-token native window for \(record.selection.rawValue)"
                infiniteEngineLogger.warning(
                    "Infinite session \(sessionID, privacy: .public) over context: \(detail, privacy: .public); excess truncated at prefill (#180)."
                )
            }
            return InfiniteAppendSessionResponse(
                session: sessionInfo(record),
                appendedCharacters: request.text.count,
                estimatedAppendedTokens: outcome.appendedTokenCount
            )
        } catch {
            endBusyOperation(sessionID: sessionID, finalState: becameLive ? .open : (wasParked ? .parked : .open))
            throw error
        }
    }

    public func generate(
        sessionID: String,
        request: InfiniteGenerateSessionRequest
    ) async throws -> InfiniteGenerateSessionResponse {
        let (record0, wasParked) = try beginBusyOperation(sessionID: sessionID)
        var record = record0
        // See `append`'s identical `becameLive` doc comment.
        var becameLive = false
        do {
            if let maxTokens = request.maxTokens, maxTokens <= 0 {
                throw InfiniteError.invalidSessionInput("maxTokens must be greater than zero")
            }
            let selection = record.selection
            guard isModelSelectable(selection) else {
                throw InfiniteError.modelUnavailable(selection.rawValue)
            }
            // All three MLX rows run (Qwen #184, Gemma4 26B #184, Gemma4 E4B #186);
            // only retrieval mode has no MLX backend wired. Fail clearly here rather
            // than advertise a capability we can't run.
            try requireSwiftRuntimeSupport(selection)

            // Lazily load the real backend on first generate for this model.
            let backend = try await loadBackend(for: selection)
            record = try await ensureLiveBackendState(record: record, wasParked: wasParked, backend: backend)
            becameLive = true

            // Map any MLX/tokenizer runtime fault to a typed error so the route
            // returns a structured `generation_failed` 500, not a bare 500 the SDK
            // can only see as a transport error. Typed InfiniteErrors (e.g. the
            // native-window bound) pass through unchanged.
            let policy = InfiniteTurnPolicy(rawValue: record.turnPolicy) ?? .turnCommit
            let outcome: SessionTurnOutcome
            do {
                outcome = try await backend.generateTurn(
                    id: sessionID,
                    prompt: request.prompt ?? "",
                    maxTokens: request.maxTokens ?? 256,
                    // Production sampling defaults to 0.7; `temperature` lets a
                    // caller (the live parity test) request greedy (0.0) decoding.
                    temperature: request.temperature ?? 0.7,
                    policy: policy
                )
            } catch let error as InfiniteError {
                infiniteEngineLogger.error(
                    "Infinite generation failed for session \(sessionID, privacy: .public): \(error.localizedDescription, privacy: .public)"
                )
                throw error
            } catch is CancellationError {
                // Task cancellation (client disconnect, caller teardown — the
                // admission gate's `checkpoint()` is the newest cancellation
                // source, engine#228) is not a model fault: rethrow it typed so
                // it never masquerades as `generation_failed` in logs or on the
                // wire. Debug-level on purpose.
                infiniteEngineLogger.debug(
                    "Infinite generation cancelled for session \(sessionID, privacy: .public)"
                )
                throw CancellationError()
            } catch {
                // Log here — this used to be the engine's only completely silent
                // failure path (the HTTP response body was the sole trace of a
                // real MLX/Metal fault during Infinite generation).
                infiniteEngineLogger.error(
                    "Infinite generation failed for session \(sessionID, privacy: .public): \(error.localizedDescription, privacy: .public)"
                )
                throw InfiniteError.generationFailed(error.localizedDescription)
            }

            record.tokenCount = outcome.totalTokenCount
            record.updatedAt = Self.timestamp()
            record.state = .open
            sessions[sessionID] = record

            let base = resourceMetrics(for: selection)
            let metrics = InfiniteResourceMetrics(
                physicalMemoryBytes: base.physicalMemoryBytes,
                wiredMemoryLimitBytes: base.wiredMemoryLimitBytes,
                requiredRAMTier: base.requiredRAMTier,
                peakMemoryBytes: nil,
                prefillTokensPerSecond: outcome.prefillTokensPerSecond,
                decodeTokensPerSecond: outcome.decodeTokensPerSecond,
                draftAcceptanceRate: nil
            )
            return InfiniteGenerateSessionResponse(
                sessionId: sessionID,
                text: outcome.text,
                finishReason: outcome.finishReason,
                resources: metrics,
                thinkingTokens: outcome.thinkingTokens,
                committedTokens: outcome.committedTokens,
                commitSeconds: outcome.commitSeconds
            )
        } catch {
            endBusyOperation(sessionID: sessionID, finalState: becameLive ? .open : (wasParked ? .parked : .open))
            throw error
        }
    }

    public func deleteSession(id: String) async throws -> InfiniteDeleteSessionResponse {
        guard let record = sessions[id] else {
            throw InfiniteError.sessionNotFound(id)
        }
        guard record.state != .generating else {
            throw InfiniteError.sessionBusy(id)
        }
        sessions.removeValue(forKey: id)
        // Release the backend's live KV cache for this session, but only
        // when the resident backend still matches the session's own model
        // — if a different model has since been loaded, backend-eviction
        // parking (`parkHotSessions`) already checkpointed + released it.
        if let backend = loadedBackend, loadedModel == record.selection {
            await backend.releaseSession(id: id)
        }
        try store.deleteSession(id)
        return InfiniteDeleteSessionResponse(sessionId: id, deleted: true)
    }

    public func resetForRecordingBoundary() {
        // The engine-wide /v1/session/begin boundary is per recording.
        // Infinite long-context sessions are durable engine resources
        // and are cleaned up only through explicit /v1/infinite/sessions
        // lifecycle calls or process exit.
    }

    private func info(for selection: InfiniteModelSelection) -> InfiniteModelInfo {
        InfiniteModelInfo(
            id: selection.rawValue,
            displayName: selection.displayName,
            description: selection.description,
            tier: selection.tier,
            sizeBytes: selection.sizeBytes,
            loadState: loadState(for: selection),
            isActive: selection == activeModel,
            maxContextTokens: selection.maxContextTokens,
            nativeContextTokens: selection.nativeContextTokens,
            ramTier: selection.ramTier,
            backendKind: selection.backendKind,
            adapterKind: selection.adapterKind,
            huggingFaceID: selection.huggingFaceID,
            revision: selection.revision,
            requiresAppleSilicon: true,
            evidenceRef: selection.evidenceRef
        )
    }

    private func loadState(for selection: InfiniteModelSelection) -> ModelLoadState {
        guard isModelSelectable(selection) else { return .unavailable }
        if loadedModel == selection {
            return .loaded
        }
        if InfiniteCacheProbe.isCached(selection.descriptor) {
            return .cached
        }
        return .available
    }

    func isModelSelectable(_ selection: InfiniteModelSelection) -> Bool {
        #if arch(arm64)
        return InfiniteRAMTier.current.supports(required: selection.requiredRAMTier)
        #else
        return false
        #endif
    }

    /// Shared by `append` and `generate`: both do real backend work now
    /// (engine#265), so both need the same "can the Swift MLX runtime
    /// actually run this model" guard before calling `loadBackend`.
    func requireSwiftRuntimeSupport(_ selection: InfiniteModelSelection) throws {
        guard selection.swiftRuntimeSupported else {
            throw InfiniteError.generationUnavailable(
                "model \(selection.rawValue) (\(selection.backendKind)) is not yet runnable " +
                    "by the Swift MLX runtime; the retrieval backend is not yet wired"
            )
        }
    }

    private var state: String {
        if isLoaded {
            return "ready"
        }
        if preparedBackend?.selection == activeModel {
            return "adapter_ready"
        }
        return "idle"
    }

    private func sessionSelection(modelId: String?) throws -> InfiniteModelSelection {
        guard let modelId, !modelId.isEmpty else {
            return activeModel
        }
        guard let selection = InfiniteModelSelection(rawValue: modelId) else {
            throw InfiniteError.invalidModel(modelId)
        }
        return selection
    }

    private func sessionInfo(for id: String) throws -> InfiniteSessionInfo {
        guard let record = sessions[id] else {
            throw InfiniteError.sessionNotFound(id)
        }
        return sessionInfo(record)
    }

    func sessionInfo(_ record: SessionRecord) -> InfiniteSessionInfo {
        InfiniteSessionInfo(
            id: record.id,
            modelId: record.selection.rawValue,
            label: record.label,
            state: record.state.rawValue,
            createdAt: record.createdAt,
            updatedAt: record.updatedAt,
            contextWindowTokens: record.selection.maxContextTokens,
            inputCharacters: record.inputCharacters,
            estimatedInputTokens: record.tokenCount,
            checkpointCount: record.checkpoints.count,
            cleanupPolicy: Self.cleanupPolicy,
            resources: resourceMetrics(for: record.selection)
        )
    }

    func resourceMetrics(
        for selection: InfiniteModelSelection
    ) -> InfiniteResourceMetrics {
        InfiniteResourceMetrics(
            physicalMemoryBytes: Self.int64Clamping(ProcessInfo.processInfo.physicalMemory),
            wiredMemoryLimitBytes: selection.requiredRAMTier.minimumPhysicalMemoryBytes,
            requiredRAMTier: selection.ramTier,
            peakMemoryBytes: nil,
            prefillTokensPerSecond: nil,
            decodeTokensPerSecond: nil,
            draftAcceptanceRate: nil
        )
    }

    /// Shared formatter. `ISO8601DateFormatter.string(from:)` is thread-safe
    /// and the engine is an actor, so a single instance is reused instead of
    /// allocating + configuring one per session call (mirrors APIServer).
    static let isoTimestampFormatter = ISO8601DateFormatter()

    static func timestamp() -> String {
        isoTimestampFormatter.string(from: Date())
    }

    /// Saturates (does not wrap) to `Int64.max`. Physical memory is never
    /// large enough to fire on real hardware; the clamp is defensive.
    private static func int64Clamping(_ value: UInt64) -> Int64 {
        if value > UInt64(Int64.max) {
            return Int64.max
        }
        return Int64(value)
    }

    // MARK: - Test-only escape hatches (engine#266 busy-guard unit gate)

    /// Directly marks `id`'s session `.generating`, so unit tests (no model
    /// needed) can exercise the busy-guard 409 paths without a real
    /// in-flight generate. Internal, not public API.
    func setGeneratingForTesting(id: String) {
        guard var record = sessions[id] else { return }
        record.state = .generating
        sessions[id] = record
    }

    /// Directly marks `id`'s session `.parked` with no backend/disk work, so
    /// unit tests can exercise resume/fork paths against a parked record
    /// without a real checkpoint round trip. Internal, not public API.
    func setParkedForTesting(id: String) {
        guard var record = sessions[id] else { return }
        record.state = .parked
        sessions[id] = record
    }

    /// Directly marks `id`'s session `.open`, so a unit test can clear the
    /// `.generating` flag `setGeneratingForTesting` set without a real
    /// generate call completing. Internal, not public API.
    func setOpenForTesting(id: String) {
        guard var record = sessions[id] else { return }
        record.state = .open
        sessions[id] = record
    }

    /// Directly sets `loadedModel` (engine bookkeeping only, no backend
    /// attached), so a unit test can exercise `setActiveModel`'s
    /// `requireNoGeneratingSessions` refusal — which only reads
    /// `loadedModel`, never `loadedBackend` — without loading a real MLX
    /// backend. Internal, not public API.
    func setLoadedModelForTesting(_ selection: InfiniteModelSelection) {
        loadedModel = selection
    }

    /// Installs `backend` directly as the resident backend for `selection`,
    /// bypassing `loadBackend`'s real `MLXInfiniteBackend.load
    /// (selection.descriptor)` call. Lets a live test drive `InfiniteEngine`'s
    /// real append/generate/checkpoint/resume/fork orchestration against a
    /// small pinned test model loaded under a cosmetic `selection` label —
    /// mirrors `MLXInfiniteBackend`'s own test comment ("the selection label
    /// is cosmetic ... never stored in InfiniteEngine.loadedBackend") except
    /// here it deliberately IS, so the engine's real RAM-tier gating
    /// (`isModelSelectable`) still runs against a widely-runnable label
    /// (e.g. `.gemma4E4B1M`, reduced tier) while the actual downloaded
    /// weights are the tiny pinned test repo. Internal, not public API.
    func installBackendForTesting(_ backend: MLXInfiniteBackend, as selection: InfiniteModelSelection) {
        loadedBackend = backend
        loadedModel = selection
    }
}

/// Lifecycle state of one Infinite session (engine#266). Wire value is the
/// lowercased case name (`SessionState.rawValue`) via `InfiniteSessionInfo.state`.
enum SessionState: String, Sendable {
    /// Backend-resident (or never yet touched) and idle — a normal target
    /// for append/generate/checkpoint.
    case open
    /// Checkpointed to disk with its live KV cache released from RAM.
    /// `append`/`generate`/`checkpoint` transparently resume it first.
    case parked
    /// A generate/append/checkpoint/resume call is in flight for this
    /// session; any other op on it throws `sessionBusy`.
    case generating
}

struct SessionRecord: Sendable {
    let id: String
    let selection: InfiniteModelSelection
    let label: String?
    let createdAt: String
    var updatedAt: String
    /// Running total of appended characters. Cheap bookkeeping, kept
    /// independent of the backend (unlike `tokenCount`, this never needs a
    /// model loaded to report).
    var inputCharacters: Int = 0
    /// Real token count from the backend's live session (`tokenRecord.count`
    /// — durable cache tokens plus the one pending token, if any). `0`
    /// until the first `append`/`generate` call opens a backend session;
    /// the wire field name stays `estimatedInputTokens` for API stability
    /// even though the value is now exact, not estimated (engine#265).
    var tokenCount: Int = 0
    var checkpoints: [InfiniteSessionCheckpoint] = []
    /// engine#266 lifecycle state; see `SessionState`.
    var state: SessionState = .open
    /// Most recent checkpoint written for this session, if any — the
    /// default `resume`/`fork` target and the manifest `parentCheckpointId`
    /// of the next checkpoint.
    var lastCheckpointId: String?
    /// Whether this session has ever actually held live backend state
    /// (`MLXInfiniteBackend.openSession`/a successful resume) — a freshly
    /// created, never-touched session is `.open` but NOT hot in the RAM
    /// sense, so it must not count against `maxHotSessions` or force an
    /// eviction (see `ensureLiveBackendState`/`enforceHotBudget`).
    var hasLiveBackendState: Bool = false
    /// `"turn_commit"` (default) or `"thinking_in_session"` — see
    /// `InfiniteTurnPolicy`/`SessionKnobs.turnPolicy` (engine#267). Set at
    /// creation, persisted into `SessionKnobs.turnPolicy` at checkpoint time,
    /// and restored from `manifest.cacheConfig.turnPolicy` on rehydration/fork.
    var turnPolicy: String = InfiniteTurnPolicy.turnCommit.rawValue
    /// Quantized-KV knobs (engine#268), validated once at creation
    /// (`resolvedKVKnobs`) and immutable afterward. `nil` means an
    /// unquantized (plain `KVCacheSimple`) session — the common case.
    /// Persisted into `SessionKnobs` at checkpoint time and restored from
    /// `manifest.cacheConfig` on rehydration/fork, same as `turnPolicy`.
    var kvBits: Int?
    var kvGroupSize: Int?
    var kvScheme: String?
}
