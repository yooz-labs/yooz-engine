// TouchUpEngine+ModelLifecycle.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import os.log

extension TouchUpEngine {
    // MARK: - Backend access (engine#303)

    /// Get-or-create the backend for `modelType`. Every catalogued model
    /// resolves here identically — there is no per-tier special case left,
    /// the point of the catalogue-backed refactor.
    func backend(for modelType: LLMModelType) -> any LLMBackend {
        if let existing = backends[modelType] { return existing }
        let created = backendFactory(modelType, bundleIdentifier)
        backends[modelType] = created
        return created
    }

    /// Ensure `modelType`'s weights are resident. Idempotent — delegates to
    /// the backend's own `isLoaded` guard, so a redundant call is a cheap
    /// no-op rather than a second load attempt.
    func ensureLoaded(_ modelType: LLMModelType) async throws {
        let model = backend(for: modelType)
        guard await !model.isLoaded else { return }
        if modelType == .yoozQuality {
            applyQualityResidencyCap(loaded: true)
        }
        do {
            try await model.load()
        } catch {
            if modelType == .yoozQuality {
                applyQualityResidencyCap(loaded: false)
            }
            throw error
        }
        if modelType == .yoozQuality {
            qualityUnloadedForGovernor = false
            touchQualityActivity()
        }
        touchUpEngineLogger.info("\(modelType.rawValue, privacy: .public) model loaded on demand")
    }

    /// Coalesced, bounded load through `enqueueLoad(_:)` so concurrent
    /// callers (e.g., `prewarmPrefix` background reload + incoming `process()`
    /// or `generate()`) share one in-flight load rather than racing parallel
    /// `backend.load()` calls.
    func loadCoalesced(_ modelType: LLMModelType) async throws {
        let model = backend(for: modelType)
        guard await !model.isLoaded else { return }
        let task = enqueueLoad(modelType)
        try await awaitLoadTask(
            task,
            deadlineSeconds: EngineConfig.modelLoadDeadlineSeconds
        )
    }

    // MARK: - Lifecycle

    /// Preload models for immediate use.
    ///
    /// This loads the light model (Yooz-Light) which is embedded in the app bundle.
    /// The quality model (Yooz-Quality) is loaded on-demand when needed.
    /// Apple Intelligence is loaded if available (macOS 26+).
    public func preload(loadQuality: Bool = false) async throws {
        touchUpEngineLogger.info("Preloading TouchUpEngine...")

        try await loadCoalesced(.yoozLight)
        touchUpEngineLogger.info("Yooz-Light model loaded")

        if loadQuality {
            try await loadCoalesced(.yoozQuality)
            touchUpEngineLogger.info("Yooz-Quality model loaded")
        }

        // Try to load Apple Intelligence if available
        await loadFoundationModelsIfAvailable()

        isPreloaded = true
        touchUpEngineLogger.info("TouchUpEngine preloaded successfully")
    }

    /// Try to load the Foundation Models backend if available on this system.
    func loadFoundationModelsIfAvailable() async {
        let backend = FoundationModelsBackend()
        guard backend.isAvailable() else {
            touchUpEngineLogger.info("Apple Intelligence not available on this system")
            return
        }

        do {
            try await backend.load()
            foundationModelsBackend = backend
            touchUpEngineLogger.info("Apple Intelligence backend loaded")
        } catch {
            touchUpEngineLogger.warning("Failed to load Apple Intelligence: \(error.localizedDescription)")
        }
    }

    /// Per-recording-session reset (engine issue #114). Drops cached LLM
    /// state on every backend the engine owns so the next recording starts
    /// cold. Idempotent — fans out even to backends whose models aren't
    /// loaded yet (their `resetForNewSession()` is a cheap no-op then). Does
    /// NOT unload weights; this is a per-recording boundary, not a teardown.
    ///
    /// `foundationModelsBackend` already creates a fresh `LanguageModelSession`
    /// for each call (see comment on the property), so it has no per-session
    /// state to drop here.
    public func resetForNewSession() async {
        for (_, model) in backends {
            await model.resetForNewSession()
        }
    }

    /// Unload all models from memory.
    public func unload() async {
        // Cancel any in-flight loads (engine#125) so a download
        // racing with the unload doesn't end up reading from freed
        // backend state. The Task's CancellationError catch resets
        // the per-tier state to .idle.
        for (_, task) in inFlightLoadTasks {
            task.cancel()
        }
        inFlightLoadTasks.removeAll()
        loadStates.removeAll()
        lastLoadErrors.removeAll()
        qualityIdleUnloadTask?.cancel()
        qualityIdleUnloadTask = nil
        applyQualityResidencyCap(loaded: false)

        for (_, model) in backends {
            await model.unload()
        }
        if let fm = foundationModelsBackend {
            await fm.unload()
        }
        isPreloaded = false
        touchUpEngineLogger.info("TouchUpEngine unloaded")
    }

    /// Unload a single model's weights from memory. Used by whisper's
    /// AI tab when the user switches to "touch-up off" or picks a
    /// different model — reclaims GPU memory without tearing down the
    /// whole engine. Idempotent: unloading an already-unloaded model
    /// is a no-op.
    public func unload(_ modelType: LLMModelType) async {
        // Cancel an in-flight load for this tier before tearing
        // down the backend; mirrors `unload()` above.
        if let task = inFlightLoadTasks.removeValue(forKey: modelType) {
            task.cancel()
        }
        loadStates[modelType] = .idle
        lastLoadErrors[modelType] = nil

        if modelType == .yoozQuality {
            qualityIdleUnloadTask?.cancel()
            qualityIdleUnloadTask = nil
            applyQualityResidencyCap(loaded: false)
        }

        if let model = backends[modelType] {
            await model.unload()
        }
    }

    /// Drop the cached prompt-KV state for one LLM tier — or, when
    /// `modelType` is nil, every currently-loaded tier — WITHOUT unloading
    /// its weights (engine#299). This is the LLM-scoped twin of
    /// `resetForNewSession()`: that method already does exactly this per
    /// backend, but only reachable via `/v1/session/begin`, which fans the
    /// reset out to every `SessionResettable` module (STT included) as a
    /// per-recording boundary. A consumer that wants to reclaim the
    /// retained-KV memory delta (measured ~1.5 GB after sustained
    /// proofreading traffic) without evicting another module's state, and
    /// without paying a full `unload(_:)` + cold-reload round trip, needs a
    /// lever scoped to the LLM tiers alone — this is that lever.
    ///
    /// Skips any tier that is not currently resident: clearing an
    /// already-empty cache is a no-op, never an error, so an idle-policy
    /// caller can call this unconditionally without checking load state
    /// first.
    ///
    /// Caveat on the "not resident implies nothing to clear" assumption: an
    /// `unload()` that lands while a `generate()` is suspended can be followed
    /// by that generate's tail repopulating the prompt cache, leaving a
    /// backend that reports `isLoaded == false` while holding cache state.
    /// Such a tier is skipped here. That race predates this method (see the
    /// follow-up issue on `MLXLLMBackend.generate()`); it is called out rather
    /// than silently assumed away.
    ///
    /// - Returns: The tiers whose cache was actually dropped, in
    ///   `LLMModelType.allCases` order.
    @discardableResult
    public func clearCache(_ modelType: LLMModelType? = nil) async -> [LLMModelType] {
        let tiers = modelType.map { [$0] } ?? LLMModelType.allCases
        var cleared: [LLMModelType] = []
        for tier in tiers {
            guard let model = backends[tier] else { continue }
            // One hop, not check-then-act: see `clearSessionIfLoaded`.
            if await model.clearSessionIfLoaded() { cleared.append(tier) }
        }
        return cleared
    }

    /// Strict single-resident policy: unload every tier except `keep`.
    ///
    /// Called after a successful `setActiveModel` switch so the engine never
    /// holds more than one LLM/TouchUp model resident at a time. This is the
    /// in-process residency invariant: RAM tracks the *active* model, not the
    /// union of every tier the user has tried this session. Previously
    /// `setActiveModel` only ever loaded the new tier, so Light + Quality +
    /// Apple could all stay resident (~2 GB stranded). FoundationModels is
    /// OS-resident and cheap to drop; the MLX tiers free their weights via
    /// `unload(_:)`, which also returns their Metal buffers to the OS.
    ///
    /// The invariant is expressed at the *loaded-weights* level, not object
    /// existence: `unload(.yoozLight)` frees the backend's weights but leaves
    /// its `backends[.yoozLight]` entry in place (next use lazy-reloads it).
    /// So "evicted" means `isLightModelLoaded == false`, not the entry
    /// being removed from `backends`.
    func evictModelsExcept(_ keep: TouchUpModelSelection) async {
        var evicted: [TouchUpModelSelection] = []
        // NEVER evict a tier whose load is still in flight (engine#288):
        // `unload(_:)` cancels the in-flight load task, which is what used
        // to destroy a mid-download tier the moment the user switched to a
        // faster one. A `.loading` tier holds no settled weights yet, so
        // skipping it costs no memory; its own dispatch's superseded-
        // completion path frees the memory copy if the user has moved on.
        if keep != .yoozLight,
           !(keep == .yoozQuality && residencyPolicy.keepLightHotWithQuality),
           loadStates[.yoozLight] != .loading {
            await unload(.yoozLight)
            evicted.append(.yoozLight)
        }
        if keep != .yoozQuality, loadStates[.yoozQuality] != .loading {
            await unload(.yoozQuality)
            evicted.append(.yoozQuality)
        }
        if keep != .foundationModels, let fm = foundationModelsBackend {
            await fm.unload()
            foundationModelsBackend = nil
            evicted.append(.foundationModels)
        }
        let evictedList = evicted.map(\.rawValue).joined(separator: ", ")
        touchUpEngineLogger.info(
            "TouchUp single-resident: kept \(keep.rawValue, privacy: .public), evicted [\(evictedList, privacy: .public)]"
        )

        // Publish each evicted tier's post-eviction lifecycle state
        // (engine#226; PR #239 review). Without these, a subscriber that
        // learned tier A was `.loaded` before an A→B switch keeps rendering
        // it `.loaded` forever — `residencyChanged` alone names no
        // per-model state, so `EngineStateStore` can't correct the row.
        // Re-derive from `availableModels()` rather than assuming `.cached`:
        // an evicted MLX tier that was never downloaded reports
        // `.available`, and FoundationModels reports per its OS-availability
        // convention.
        let rows = await availableModels()
        for selection in evicted {
            guard let row = rows.first(where: { $0.id == selection.rawValue }) else { continue }
            await publishLoadStateChanged(selection.rawValue, state: row.loadState)
        }
    }

    /// Record the user-preferred LLM. Does not load weights — call
    /// `preloadModel(_:)` (or the /v1/llm/preload route) to warm
    /// the model after switching.
    public func setPreferredModel(_ modelType: LLMModelType) {
        preferredModel = modelType
        touchUpEngineLogger.info("TouchUpEngine preferredModel set to \(modelType.rawValue, privacy: .public)")
    }

    // MARK: - Async load (engine#125)

    /// Read the lifecycle state for a tier. Returns `.idle` for any
    /// tier that hasn't been touched yet.
    public func loadState(for modelType: LLMModelType) -> LoadState {
        return loadStates[modelType] ?? .idle
    }

    /// Read the last error captured for a tier. `nil` unless that
    /// tier's `loadState == .failed`.
    public func lastLoadError(for modelType: LLMModelType) -> String? {
        return lastLoadErrors[modelType]
    }

    /// Enqueue a load on a background Task; return a handle the
    /// caller can either await (`?wait=true`) or drop (HTTP 202
    /// fire-and-forget). Idempotent: a second call for the same
    /// tier while a load is in flight returns the existing handle so
    /// concurrent callers share one underlying load. Loads for
    /// different tiers run concurrently (a quality preload doesn't
    /// block a light preload).
    ///
    /// Cancellation: caller-side `Task.cancel()` propagates through
    /// `preloadModel` cooperatively; cancelled state transitions
    /// back to `.idle` (not `.failed`) so UI can distinguish a
    /// user-initiated cancel from a real failure.
    @discardableResult
    public func enqueueLoad(
        _ modelType: LLMModelType
    ) -> Task<Void, Error> {
        // Idempotent dedup: same tier, return existing handle.
        if loadStates[modelType] == .loading,
           let existing = inFlightLoadTasks[modelType] {
            return existing
        }

        loadStates[modelType] = .loading
        lastLoadErrors[modelType] = nil

        // Capture the task reference up-front so the settle hop can
        // check identity (not just state) before mutating. Without
        // identity comparison, an `unload` + immediate `enqueueLoad`
        // race lets the old task's settle clobber the new task's
        // state — see the review finding on engine#125.
        var taskHandle: Task<Void, Error>?
        // `self` is the actor singleton — guaranteed alive for the
        // process lifetime. The weak capture pattern is dropped per
        // the silent-failure review (would silently strand state at
        // .loading if self ever went away mid-load).
        let task = Task<Void, Error> {
            do {
                try await self.preloadModel(modelType)
                await self.markLoadSettled(
                    modelType, state: .ready, error: nil, owner: taskHandle
                )
            } catch is CancellationError {
                await self.markLoadSettled(
                    modelType, state: .idle, error: nil, owner: taskHandle
                )
                throw CancellationError()
            } catch {
                let message = error.localizedDescription
                await self.markLoadSettled(
                    modelType, state: .failed, error: message, owner: taskHandle
                )
                throw error
            }
        }
        taskHandle = task

        inFlightLoadTasks[modelType] = task
        return task
    }

    /// Settle the post-load state from the Task's completion handler.
    /// No-op when the in-flight task for `modelType` is no longer
    /// `owner` — covers the race where `unload(modelType)` clears
    /// state (and a new `enqueueLoad` may have started another Task)
    /// while the old Task's settle hop was still queued behind the
    /// actor. Without the identity check, an old task's settlement
    /// could overwrite a new task's `.loading` state, leaving the
    /// new load silently stranded.
    private func markLoadSettled(
        _ modelType: LLMModelType,
        state: LoadState,
        error: String?,
        owner: Task<Void, Error>?
    ) {
        guard let owner, inFlightLoadTasks[modelType] == owner else {
            return
        }
        loadStates[modelType] = state
        lastLoadErrors[modelType] = error
        inFlightLoadTasks[modelType] = nil
    }

    /// Ensure a specific catalogued model's weights are resident.
    /// Idempotent; triggers an HF download on first use for whichever
    /// model is named. Invoked by `POST /v1/llm/preload`.
    public func preloadModel(_ modelType: LLMModelType) async throws {
        try await ensureLoaded(modelType)
    }

    // MARK: - Model Info

    /// Whether `modelType`'s snapshot is on disk in the HF cache. Probes a
    /// throwaway backend when the tier hasn't been instantiated yet, so
    /// checking cache state never persists a backend instance just to look.
    func isCached(_ modelType: LLMModelType) async -> Bool {
        if let existing = backends[modelType] {
            return await existing.isModelCached
        }
        let temp = backendFactory(modelType, bundleIdentifier)
        return await temp.isModelCached
    }

    /// Whether the Light model snapshot is on disk in the HF cache.
    /// Both tiers download from HF on first use (PR #93 / issue #77),
    /// so neither is "always cached".
    public var isLightModelCached: Bool {
        get async { await isCached(.yoozLight) }
    }

    /// Whether the Quality model snapshot is on disk in the HF cache.
    public var isQualityModelCached: Bool {
        get async { await isCached(.yoozQuality) }
    }

    /// Get model info for display: one entry per catalogued model
    /// (engine#303), not just the two TouchUp tiers — `APIServer`'s
    /// `GET /v1/llm/models` enumerates every servable model this way.
    public func getModelInfo() async -> [LLMModelInfo] {
        var result: [LLMModelInfo] = []
        for modelType in LLMModelType.allCases {
            let isLoaded = await backends[modelType]?.isLoaded ?? false
            let isCached = await isCached(modelType)
            result.append(LLMModelInfo(type: modelType, isLoaded: isLoaded, isCached: isCached))
        }
        return result
    }

    /// Actor-atomic snapshot of TouchUp / Quality shared-base state consumed by
    /// `ModelManagementEndpoints` so `GET /v1/models` and `DELETE /v1/models/:id`
    /// agree identically across both loaded and unloaded states.
    struct ModelManagementSnapshot: Sendable {
        let activeModel: TouchUpModelSelection
        let pickerRows: [TouchUpModelInfo]
        let modelInfo: [LLMModelInfo]
        let boundQualityAdapterIDs: Set<String>
        let protectedAdapterIDs: Set<String>
        let qualityLoadedWithSharedBase: Bool
        let sharedBaseActive: Bool
    }

    func modelManagementSnapshot(
        environment: [String: String] = ProcessInfo.processInfo.environment,
        hubCacheDirectory: URL = EngineConfig.huggingFaceCacheDirectory
    ) async -> ModelManagementSnapshot {
        let active = await activeModel
        let pickerRows = await availableModels()
        let modelInfo = await getModelInfo()

        let qualityLoaded: Bool
        let boundQualityAdapters: Set<String>
        if let qualityBackend = backends[.yoozQuality],
           await qualityBackend.isLoaded {
            qualityLoaded = true
            boundQualityAdapters = Set(await qualityBackend.registeredAdapterIDs)
        } else {
            qualityLoaded = false
            boundQualityAdapters = []
        }

        let qualityLoadedWithSharedBase = !boundQualityAdapters.isEmpty
        let qualityUnloadedInSharedBaseMode: Bool
        if active == .yoozQuality && !qualityLoaded {
            if case .sharedBase = MLXLLMBackend.resolveQualityLoadPlan(
                environment: environment,
                hubCacheDirectory: hubCacheDirectory
            ) {
                qualityUnloadedInSharedBaseMode = true
            } else {
                qualityUnloadedInSharedBaseMode = false
            }
        } else {
            qualityUnloadedInSharedBaseMode = false
        }

        let sharedBaseActive = qualityLoadedWithSharedBase || qualityUnloadedInSharedBaseMode
        let protectedAdapterIDs = qualityUnloadedInSharedBaseMode
            ? boundQualityAdapters.union(["nava-touchup"])
            : boundQualityAdapters

        return ModelManagementSnapshot(
            activeModel: active,
            pickerRows: pickerRows,
            modelInfo: modelInfo,
            boundQualityAdapterIDs: boundQualityAdapters,
            protectedAdapterIDs: protectedAdapterIDs,
            qualityLoadedWithSharedBase: qualityLoadedWithSharedBase,
            sharedBaseActive: sharedBaseActive
        )
    }

    // MARK: - Picker API

    /// Snapshot of every TouchUp model the engine knows about,
    /// with lifecycle state + active flag. Drives the picker UI in
    /// consumer apps via `GET /v1/touchup/models`.
    ///
    /// FoundationModels availability is OS-version gated by
    /// `FoundationModelsBackend.isAvailable()`; the user-opt-in
    /// state cannot be read without actually attempting a load, so
    /// the picker may show `.available` for a model that fails to
    /// load — the route handler maps that to 501 `model_unavailable`
    /// when `setModel(.foundationModels)` is called with `preload: true`.
    /// MLX tiers are always available — they download on first use.
    ///
    /// Postcondition: exactly one row has `isActive == true`. The
    /// `precondition(...)` below catches a future drift if a new
    /// case is added to `TouchUpModelSelection` without updating
    /// this method's row list.
    public func availableModels() async -> [TouchUpModelInfo] {
        await restorePersistedSelectionIfNeeded()
        let lightLoaded = await isLightModelLoaded
        let qualityLoaded = await isQualityModelLoaded
        let lightCached = await isLightModelCached
        let qualityCached = await isQualityModelCached
        let fmLoaded = await isFoundationModelsLoaded
        let fmAvailable = FoundationModelsBackend().isAvailable()

        let models: [TouchUpModelInfo] = [
            row(for: .yoozLight, loadState: loadState(
                isAvailable: true, isCached: lightCached, isLoaded: lightLoaded
            )),
            row(for: .yoozQuality, loadState: loadState(
                isAvailable: true, isCached: qualityCached, isLoaded: qualityLoaded
            )),
            row(for: .foundationModels, loadState: loadState(
                // FoundationModels has no on-disk artifact the engine
                // controls; treat "available" as equivalent to
                // "cached" so the picker UX never claims a download
                // step for an OS-provided backend.
                isAvailable: fmAvailable, isCached: fmAvailable, isLoaded: fmLoaded
            ))
        ]

        // Canonical-pattern invariant: exactly one active row. Drift
        // here cascades into every consumer app's picker UX.
        precondition(
            models.filter(\.isActive).count == 1,
            "TouchUp picker invariant: expected exactly one active model row"
        )
        return models
    }

    /// Build a single picker row from a selection + resolved load
    /// state. Centralises the mapping so a new selection case is a
    /// one-line addition (plus the `availableModels()` enumeration).
    ///
    /// Reads `_activeModel` (the private backing field), not the public
    /// `activeModel` accessor: every caller of `row(for:loadState:)` is
    /// `availableModels()`, which already ran
    /// `restorePersistedSelectionIfNeeded()` before calling this, so
    /// re-checking here would be redundant — and `row` stays a cheap
    /// synchronous helper instead of needing `async` just to read a value
    /// that's already current.
    private func row(
        for selection: TouchUpModelSelection,
        loadState: ModelLoadState
    ) -> TouchUpModelInfo {
        TouchUpModelInfo(
            id: selection.rawValue,
            displayName: selection.displayName,
            description: selection.description,
            tier: selection.tier,
            sizeBytes: selection.estimatedSize,
            loadState: loadState,
            isActive: _activeModel == selection
        )
    }

    /// Resolve the four-state lifecycle from the legacy three-flag
    /// pattern so backends keep their existing `isLoaded` / `isCached`
    /// surfaces. Total ordering is `unavailable < available < cached
    /// < loaded`; higher state implies lower (loaded ⇒ cached ⇒
    /// available).
    private func loadState(
        isAvailable: Bool,
        isCached: Bool,
        isLoaded: Bool
    ) -> ModelLoadState {
        if !isAvailable { return .unavailable }
        if isLoaded { return .loaded }
        if isCached { return .cached }
        return .available
    }

    /// Build a `TouchUpModelInfo` row for any catalogued `LLMModelType`,
    /// not just the three TouchUp picker selections (engine#306) —
    /// `availableModels()`'s `row(for:loadState:)` only ever names its
    /// fixed three, so a generate-only catalogue model (e.g.
    /// `yooz-instruct-4b`) needs its own row builder to be addressable by
    /// `requestDownload`/`cancelDownload`. `displayName` / `description` /
    /// `sizeBytes` are catalogue-sourced and identical to what the picker
    /// already reports for `.yoozLight`/`.yoozQuality` (both draw from
    /// `LLMModelCatalog` underneath, see `TouchUpModelSelection`'s
    /// matching values), so this is a strict generalization, not a
    /// divergent source of truth. `tier` and `isActive` fall back to the
    /// non-picker defaults (`.unknown`, `false`) for a model with no
    /// `TouchUpModelSelection` counterpart, which is never the TouchUp
    /// picker's active model by construction. MLX tiers are always
    /// `isAvailable: true` — they download on first use, mirroring
    /// `availableModels()`'s convention for the two picker tiers.
    func catalogRow(for modelType: LLMModelType) async -> TouchUpModelInfo {
        let selection = TouchUpModelSelection(rawValue: modelType.rawValue)
        let active = await activeModel
        let isLoaded = await backends[modelType]?.isLoaded ?? false
        let cached = await isCached(modelType)
        return TouchUpModelInfo(
            id: modelType.rawValue,
            displayName: modelType.displayName,
            description: modelType.description,
            tier: selection?.tier ?? .unknown,
            sizeBytes: modelType.estimatedSize,
            loadState: loadState(isAvailable: true, isCached: cached, isLoaded: isLoaded),
            isActive: selection.map { active == $0 } ?? false
        )
    }

    /// Set the active model and (optionally) preload it. Returns the
    /// info row for the new active model so the caller does not need
    /// a follow-up `availableModels()` round-trip.
    ///
    /// `preload: true` (default) is the recommended path — it makes
    /// a picker change one-shot, so the next `/v1/touchup` call does
    /// not pay a cold-start. With `preload: false`, the call only
    /// updates `activeModel`; the next `process(...)` call may
    /// silently fall back to MLX if the user picks
    /// `.foundationModels` and the backend is not loaded. The route
    /// handler exposes `preload` via the request body but defaults
    /// it to `true` so SDK consumers do not have to think about this.
    ///
    /// Throws `LLMError.notAvailable` if the caller picks
    /// `.foundationModels` on a system without Apple Intelligence,
    /// or any error from the underlying load path otherwise.
    @discardableResult
    public func setActiveModel(
        _ selection: TouchUpModelSelection,
        preload: Bool = true
    ) async throws -> TouchUpModelInfo {
        await restorePersistedSelectionIfNeeded()
        switch selection {
        case .yoozLight:
            if preload {
                // Route through the cancellable `enqueueLoad` state machine so
                // the load is bounded (no unbounded `loadModelContainer` await
                // that hangs the picker) and observable via `loadState(for:)` /
                // `/v1/llm/status`. `enqueueLoad(.yoozLight)` runs
                // `preloadModel(.yoozLight)`, equivalent to the prior inline load
                // under normal conditions (it throws rather than silently no-ops
                // if `createLight` ever returns nil).
                try await awaitLoadTask(
                    enqueueLoad(.yoozLight),
                    deadlineSeconds: EngineConfig.modelLoadDeadlineSeconds
                )
            }
        case .yoozQuality:
            if preload {
                try await awaitLoadTask(
                    enqueueLoad(.yoozQuality),
                    deadlineSeconds: EngineConfig.modelLoadDeadlineSeconds
                )
            }
        case .foundationModels:
            // Validate availability up-front so a non-26 host never
            // sees `activeModel == .foundationModels` followed by a
            // silent MLX fallback on the next call. This is the path
            // the route handler maps to 501 `model_unavailable`.
            let backend = foundationModelsBackend ?? FoundationModelsBackend()
            guard backend.isAvailable() else {
                throw LLMError.notAvailable(
                    "Apple Intelligence is not available on this system. Requires macOS 26+ and an opted-in user."
                )
            }
            if preload, await !backend.isLoaded {
                try await backend.load()
            }
            foundationModelsBackend = backend
        }

        await recordActiveModel(selection)

        // Strict single-resident: now that the newly-selected tier is loaded
        // and active, drop every other tier so RAM tracks only the active
        // model. Done after the load above so a failed switch never leaves the
        // engine with nothing resident.
        await evictModelsExcept(selection)
        await EngineEventBus.shared.publish(EngineEvent(
            kind: .residencyChanged, module: Self.selectionStoreModule, modelId: selection.rawValue
        ))

        // `availableModels()` always emits exactly one row per
        // selection (precondition'd above). The `first(where:)` is
        // total here; `LLMError.notLoaded` was a dead throw and is
        // intentionally absent.
        let models = await availableModels()
        return models.first(where: { $0.isActive })!
    }

    // MARK: - Persisted selection + events (engine#226)

    /// Restore the persisted active-model selection on first touch of this
    /// instance. Idempotent — runs at most once. Deliberately NOT run from
    /// `init` (an actor's synchronous `init` cannot `await` the store's
    /// file read); instead invoked from the `activeModel` getter itself,
    /// so EVERY read restores — direct property access,
    /// `availableModels()`, `setActiveModel(Async)`, and
    /// `processWithActiveModel` alike — with no way for a caller to
    /// observe the compiled-in `.yoozLight` default when a persisted
    /// selection exists.
    ///
    /// Memoized as a shared `Task` (not a Bool once-flag): a flag set
    /// before the store read's suspension point let a second concurrent
    /// first-touch pass the guard mid-restore and read the unrestored
    /// default (PR #239 review). With the task handle, every concurrent
    /// caller awaits the SAME restore and none returns before it settles.
    /// Mutation paths (`setActiveModel(Async)`) also await this before
    /// writing, so a slow restore can never clobber a fresher selection.
    ///
    /// Restoring only updates `_activeModel` — it never preloads weights.
    /// The existing lazy-load contract (`process()` loads the light model
    /// on first use; `processWithActiveModel` loads whichever tier is
    /// active on first use) is unchanged; this just makes sure THAT lazy
    /// load targets the right tier after a restart.
    func restorePersistedSelectionIfNeeded() async {
        if let existing = restoreTask {
            await existing.value
            return
        }
        let task = Task { await self.performPersistedSelectionRestore() }
        restoreTask = task
        await task.value
    }

    private func performPersistedSelectionRestore() async {
        guard let storedId = await selectionStore.activeId(for: Self.selectionStoreModule) else {
            return
        }
        guard let selection = TouchUpModelSelection(rawValue: storedId) else {
            // A persisted id from an older build (e.g. the pre-#282
            // `yooz-*-v2` wire ids) no longer parses. Falling back to the
            // compiled-in default is correct, but doing it silently would
            // hide why a user's tier changed after an upgrade — fail loudly
            // instead (PR #239 review precedent, PR #283 review).
            touchUpEngineLogger.error(
                "Persisted TouchUp selection \(storedId, privacy: .public) invalid; keeping \(self._activeModel.rawValue, privacy: .public)"
            )
            return
        }
        _activeModel = selection
        touchUpEngineLogger.info(
            "TouchUp active model restored from persistence: \(selection.rawValue, privacy: .public)"
        )
    }

    /// Update `activeModel`, persist it (engine#226), and publish
    /// `modelChanged`. Shared by both the blocking `setActiveModel` and the
    /// non-blocking `setActiveModelAsync` so the two entry points can never
    /// diverge on the persistence/eventing contract.
    private func recordActiveModel(_ selection: TouchUpModelSelection) async {
        _activeModel = selection
        touchUpEngineLogger.info("TouchUp active model set to \(selection.rawValue, privacy: .public)")
        await selectionStore.setActiveId(selection.rawValue, for: Self.selectionStoreModule)
        await EngineEventBus.shared.publish(EngineEvent(
            kind: .modelChanged, module: Self.selectionStoreModule, modelId: selection.rawValue
        ))
    }

    /// Non-blocking counterpart to `setActiveModel(_:preload:)`
    /// (engine#226): records + persists the selection and returns
    /// immediately — the preload (when requested) runs on a detached
    /// background `Task` whose progress and terminal state are observable
    /// only through `EngineEventBus` (`loadStateChanged` /
    /// `downloadProgress` / `residencyChanged`) or a follow-up
    /// `GET /v1/touchup/models` poll, never through this call's return
    /// value — which reflects state at the MOMENT of the call, before the
    /// background load has had a chance to run.
    ///
    /// Foundation Models has no download to bound — its availability check
    /// is a synchronous OS-capability probe, so it still runs inline here,
    /// matching `setActiveModel`'s contract: an unsupported system throws
    /// `LLMError.notAvailable` from THIS call (mapped to the route's 501
    /// `model_unavailable`), not silently from the background task where
    /// no caller could observe it.
    @discardableResult
    public func setActiveModelAsync(
        _ selection: TouchUpModelSelection,
        preload: Bool = true
    ) async throws -> TouchUpModelInfo {
        await restorePersistedSelectionIfNeeded()

        if selection == .foundationModels {
            let backend = foundationModelsBackend ?? FoundationModelsBackend()
            guard backend.isAvailable() else {
                throw LLMError.notAvailable(
                    "Apple Intelligence is not available on this system. Requires macOS 26+ and an opted-in user."
                )
            }
        }

        await recordActiveModel(selection)
        let rows = await availableModels()
        let row = rows.first(where: { $0.isActive })!

        guard preload else { return row }

        // Per-tier dispatches (engine#288): a switch must NEVER cancel
        // another tier's in-flight dispatch — its download continues in the
        // background and its progress watcher stays alive for the real
        // duration. Same-tier re-requests dedupe onto the running dispatch
        // (enqueueLoad already coalesces the underlying load). The
        // superseded-completion guard inside the dispatch handles the
        // "user moved on before I finished" case.
        if backgroundPreloadTasks[selection.rawValue] == nil {
            backgroundPreloadTasks[selection.rawValue] = Task {
                await self.preloadActiveSelectionInBackground(selection)
                await self.clearBackgroundPreload(selection.rawValue)
            }
        }
        return row
    }

    /// Remove a finished dispatch's handle (actor-isolated bookkeeping for
    /// `backgroundPreloadTasks`; called by the dispatch itself on the way
    /// out so a later re-selection or re-download can start a fresh
    /// dispatch).
    func clearBackgroundPreload(_ modelId: String) {
        backgroundPreloadTasks[modelId] = nil
    }

    /// Explicit download, decoupled from the active selection (engine#288
    /// slice 2; generalized from the 3-case picker onto the full LLM
    /// catalogue in engine#306): fetch `modelType`'s weights without
    /// switching models. Reuses the per-model background-load dispatch
    /// (`downloadModel`) — if `modelType` is NOT the TouchUp picker's
    /// active selection when the load settles, the superseded-completion
    /// path frees the memory copy and the model lands `.cached` on disk;
    /// if it IS active, this is an ordinary preload. A catalogue model
    /// with no `TouchUpModelSelection` counterpart (e.g. `yooz-instruct-4b`)
    /// is never the active selection, so it always takes the
    /// superseded-completion path. Dedupes onto any dispatch already
    /// running for the model id, including a picker-switch dispatch for
    /// the same id from `setActiveModelAsync`. Progress/outcome arrive via
    /// events. Returns the model's current picker row (nil for an id with
    /// no row — structurally unreachable, `catalogRow(for:)` is total for
    /// every `LLMModelType`).
    public func requestDownload(
        _ modelType: LLMModelType
    ) async -> TouchUpModelInfo? {
        let row = await catalogRow(for: modelType)
        // Nothing to fetch (PR #290 review): `.cached` is complete on
        // disk and `.loaded` is resident — dispatching anyway would
        // materialize weights into GPU memory only for the superseded-
        // completion path to evict them again (real wasted work, and a
        // residency blip for the actively generating tier).
        if row.loadState == .cached || row.loadState == .loaded {
            return row
        }
        if backgroundPreloadTasks[modelType.rawValue] == nil {
            backgroundPreloadTasks[modelType.rawValue] = Task {
                await self.downloadModel(modelType)
                await self.clearBackgroundPreload(modelType.rawValue)
            }
        }
        return row
    }

    /// Cancel an in-flight download for `modelType` (engine#288 slice 2;
    /// generalized in engine#306). Only acts when the model is actually
    /// `.loading` — cancelling a loaded/settled model is a no-op (never
    /// unloads a resident model). `unload(_:)` cancels the in-flight load
    /// task; the model's dispatch observes the cancellation and publishes
    /// the settled `.available` row state itself (cooperative-cancel path,
    /// no error toast).
    public func cancelDownload(
        _ modelType: LLMModelType
    ) async -> TouchUpModelInfo? {
        if loadState(for: modelType) == .loading {
            await unload(modelType)
            // Also cancel + clear the OUTER dispatch handle (PR #290
            // review): `unload` only cancels the inner load task, and
            // cancellation unwinds cooperatively — until the old dispatch
            // exits and self-clears, a rapid re-download/re-select of the
            // same model would dedupe onto the dying dispatch and silently
            // no-op. Clearing here guarantees the next request always
            // starts fresh.
            backgroundPreloadTasks[modelType.rawValue]?.cancel()
            backgroundPreloadTasks[modelType.rawValue] = nil
        }
        return await catalogRow(for: modelType)
    }

    /// Background load + single-resident eviction for
    /// `setActiveModelAsync`. Runs disconnected from the HTTP/in-process
    /// request that triggered it — every observable outcome goes through
    /// `EngineEventBus`, never a return value.
    private func preloadActiveSelectionInBackground(_ selection: TouchUpModelSelection) async {
        switch selection {
        case .foundationModels:
            // Availability was already validated synchronously in
            // `setActiveModelAsync`; opening a `LanguageModelSession` is
            // cheap (no download), so this still completes quickly, but
            // stays off the request path for uniformity with the MLX tiers.
            do {
                let backend = foundationModelsBackend ?? FoundationModelsBackend()
                if await !backend.isLoaded {
                    try await backend.load()
                }
                foundationModelsBackend = backend
                await publishLoadStateChanged(selection.rawValue, state: .loaded)
            } catch {
                await publishLoadStateChanged(
                    selection.rawValue, state: .available, message: error.localizedDescription
                )
                return
            }
            // Only reached on a successful load, and only while this
            // dispatch is still the CURRENT one: `activeModel == selection`
            // (a superseded late completion must not evict the model the
            // user has since switched to). `LLMModelType(rawValue:
            // "foundation-models")` is structurally nil (not a catalogue
            // entry), so unlike the MLX case below there is no settled row
            // to unload/republish on the superseded branch here — Apple
            // Intelligence has no weights to evict in the first place.
            guard await activeModel == selection, !Task.isCancelled else { return }
            await evictModelsExcept(selection)
            await EngineEventBus.shared.publish(EngineEvent(
                kind: .residencyChanged, module: Self.selectionStoreModule, modelId: selection.rawValue
            ))
        case .yoozLight, .yoozQuality:
            guard let modelType = LLMModelType(rawValue: selection.rawValue) else {
                // Structurally unreachable today (the two MLX selections'
                // raw values match LLMModelType's 1:1), but the enums are
                // deliberately separate and expected to be able to drift
                // (see TouchUpModelSelection's doc). If they ever do, a
                // silent return here would strand the picker in "loading"
                // forever with no diagnostic — fail loudly on both channels
                // instead (PR #239 review).
                touchUpEngineLogger.error(
                    "TouchUp background preload: no LLMModelType for selection \(selection.rawValue, privacy: .public)"
                )
                await publishLoadStateChanged(
                    selection.rawValue, state: .available,
                    message: "internal: no LLM backend maps to '\(selection.rawValue)'"
                )
                return
            }
            await downloadModel(modelType)
            await prewarmAfterBackgroundReloadIfNeeded(for: modelType)
        }
    }

    /// Background load for one catalogued LLM model (engine#306): the
    /// shared core of the picker-switch dispatch
    /// (`preloadActiveSelectionInBackground`'s MLX case) and the
    /// explicit-download dispatch (`requestDownload`), which generalized
    /// this from `TouchUpModelSelection` onto the full `LLMModelType`
    /// catalogue. Runs disconnected from the request that triggered it;
    /// every observable outcome goes through `EngineEventBus`, keyed by
    /// `modelType.rawValue`.
    ///
    /// On success, evicts every OTHER tier ONLY while this dispatch is
    /// still the CURRENT one: the TouchUp picker's active selection still
    /// names this model (a superseded model's late completion must not
    /// evict the model the user has since switched to). Superseded
    /// completion (engine#288): free the MEMORY copy but keep the
    /// downloaded weights on disk. A catalogue model with no
    /// `TouchUpModelSelection` counterpart (e.g. `yooz-instruct-4b`) can
    /// never be the active selection, so it always takes the superseded
    /// branch and lands `.cached` on disk rather than staying resident —
    /// the "an explicit download never makes a non-picker model resident"
    /// contract engine#306 requires.
    func downloadModel(_ modelType: LLMModelType) async {
        let task = enqueueLoad(modelType)
        let progressWatcher = Task { await self.watchDownloadProgress(modelType) }
        defer { progressWatcher.cancel() }
        do {
            // Bounded (PR #239 review): `Task.value` on the unstructured
            // load handle ignores the awaiting task's cancellation, so
            // without a deadline a wedged download would pin this task +
            // its progress watcher forever. Same deadline the blocking
            // `setActiveModel` path applies.
            try await awaitLoadTask(
                task, deadlineSeconds: EngineConfig.modelLoadDeadlineSeconds
            )
            await publishLoadStateChanged(modelType.rawValue, state: .loaded)
        } catch {
            // A cooperative cancellation (e.g. a rapid picker
            // double-switch cancelling this model's in-flight load via
            // `unload`) is not a user-facing failure — omit `message`
            // so the picker UI doesn't render a spurious error toast.
            let message = error is CancellationError ? nil : error.localizedDescription
            await publishLoadStateChanged(modelType.rawValue, state: .available, message: message)
            return
        }

        let activeSelection = await activeModel
        guard activeSelection.rawValue == modelType.rawValue, !Task.isCancelled else {
            await unload(modelType)
            let row = await catalogRow(for: modelType)
            await publishLoadStateChanged(modelType.rawValue, state: row.loadState)
            return
        }
        await evictModelsExcept(activeSelection)
        await EngineEventBus.shared.publish(EngineEvent(
            kind: .residencyChanged, module: Self.selectionStoreModule, modelId: modelType.rawValue
        ))
    }

    /// Poll `downloadProgress(for:)` while a background load is in flight
    /// and publish throttled `downloadProgress` events. Cancelled by the
    /// caller once the load's terminal outcome is known. Polling (rather
    /// than a push callback from `MLXLLMBackend`) keeps this change
    /// contained to `TouchUpEngine` — `MLXLLMBackend` already exposes the
    /// live fraction via `downloadProgress(for:)` (used by `/v1/llm/status`
    /// today), so no new callback plumbing is needed.
    private func watchDownloadProgress(_ modelType: LLMModelType) async {
        var lastPublished: Double = -1
        var ticksSincePublish = 0
        while !Task.isCancelled {
            // Reads the backend's live KVO-fed fraction (engine#292). The
            // byte-on-disk alternative was measured and rejected: this
            // downloader stages the one multi-GB weights file outside the hub
            // repo and moves it in at the end, so on-disk bytes sit flat at
            // ~0.6% for the entire transfer and then jump.
            // Stop the moment the tier stops loading (PR #293 review):
            // `markLoadSettled` flips `loadStates` from inside the load task,
            // strictly BEFORE this watcher's `defer { cancel() }` runs (that
            // waits on `awaitLoadTask` plus a `publishLoadStateChanged`
            // await). A failed/cancelled load also leaves the backend's
            // fraction at its last partial value, so without this guard the
            // watcher could wake in that window and publish "still
            // downloading" for a tier whose failed/available
            // `loadStateChanged` is already in flight. Mirrors the same gate
            // `inFlightDownloadFractions()` applies below.
            guard loadStates[modelType] == .loading else { return }
            let fraction = await downloadProgress(for: modelType) ?? 0
            // Publish on every >=0.5% move (so every 1% byte-accurate step from
            // `ByteProgressMLXDownloader` emits immediately without flooding
            // duplicate same-percent frames) OR as a ~2s keep-alive while a
            // fetch is in progress on slow links.
            let moved = fraction - lastPublished >= 0.005
            let overdue = fraction > 0 && ticksSincePublish >= 10
            if fraction > 0, fraction < 1, moved || overdue {
                lastPublished = fraction
                ticksSincePublish = 0
                await EngineEventBus.shared.publish(EngineEvent(
                    kind: .downloadProgress, module: Self.selectionStoreModule,
                    modelId: modelType.rawValue, progress: fraction
                ))
            } else {
                ticksSincePublish += 1
            }
            try? await Task.sleep(for: .milliseconds(200))
        }
    }

    /// In-flight download fraction per wire id, for the `/v1/state` snapshot
    /// (engine#292). Only tiers whose `loadState` is `.loading` report a
    /// value — a settled tier's backend still holds its final fraction, and
    /// reporting that would render a permanent "download in progress" row.
    /// Cheap: an in-memory read per MLX tier, no filesystem work.
    public func inFlightDownloadFractions() async -> [String: Double] {
        var result: [String: Double] = [:]
        for modelType in LLMModelType.allCases where loadStates[modelType] == .loading {
            guard let fraction = await downloadProgress(for: modelType) else { continue }
            if fraction > 0, fraction < 1 {
                result[modelType.rawValue] = fraction
            }
        }
        return result
    }

    func publishLoadStateChanged(
        _ modelId: String, state: ModelLoadState, message: String? = nil
    ) async {
        await EngineEventBus.shared.publish(EngineEvent(
            kind: .loadStateChanged, module: Self.selectionStoreModule,
            modelId: modelId, loadState: state, message: message
        ))
    }
}
