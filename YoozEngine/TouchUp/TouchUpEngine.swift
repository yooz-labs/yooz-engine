// TouchUpEngine.swift
// LLMModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import os.log

private let logger = Logger(subsystem: "live.yooz.engine", category: "TouchUpEngine")

/// Main entry point for AI touch-up processing.
///
/// The TouchUpEngine manages LLM models and provides smart routing
/// for transcription cleanup. It uses up to three backends:
/// - **Yooz-Light** (KD Qwen3.5-0.8B, `YoozLabs/Yooz-Light-v3-Qwen3.5-0.8B`,
///   ~605 MB 6-bit): Fast proofreading, ~300ms latency
/// - **Yooz-Quality** (Qwen3.5-4B shared 4-bit base + dual LoRA adapters
///   `nava-touchup` & `nava-structure`, ~2.4 GB): Higher quality rewriting, ~1s latency
/// - **Apple Intelligence** (Foundation Models 3B): macOS 26+, structured generation
public actor TouchUpEngine {

    // MARK: - Singleton

    /// Production singleton. Explicitly wired to `ModelSelectionStore.shared`
    /// (the real, disk-backed instance under `EngineConfig.stateDirectory`)
    /// so the persisted-selection contract (engine#226) is only real for
    /// this instance — see `init(selectionStore:)`.
    public static let shared: TouchUpEngine = {
        let engine = TouchUpEngine(
            selectionStore: .shared,
            residency: .shared,
            applyResidencyDirective: { directive in
                #if canImport(MLXLMCommon)
                MLXLLMBackend.applyGlobalResidency(directive)
                #endif
            }
        )
        Task { await engine.installMemoryPressureMonitorIfNeeded() }
        return engine
    }()

    // MARK: - Properties

    /// Module key `ModelSelectionStore` / `EngineEventBus` use for
    /// TouchUp's persisted selection + events. Stable — renaming changes
    /// the persisted file's existing key (stranding a user's prior
    /// selection) and breaks any subscriber filtering `EngineEvent.module`.
    static let selectionStoreModule = "touchup"

    /// Engine-owned persisted-selection store (engine#226). Defaults to a
    /// throwaway, per-instance temp-file-backed store — NOT
    /// `ModelSelectionStore.shared` — so a plain `TouchUpEngine()` (the
    /// documented test-fresh-instance pattern above) never touches a
    /// developer's real Application Support directory and never leaks
    /// state between test instances. `.shared` overrides this to the real
    /// production store.
    private let selectionStore: ModelSelectionStore

    /// Memoized one-shot restore (see `restorePersistedSelectionIfNeeded()`).
    /// A `Task` handle, not a `Bool` flag: with a flag set before the store
    /// read's suspension point, a second concurrent first-touch would pass
    /// the guard mid-restore and observe the compiled-in default — exactly
    /// the window the restore exists to close (PR #239 review). Every
    /// caller instead awaits this single shared task, so no reader can
    /// return before the restore has fully settled.
    private var restoreTask: Task<Void, Never>?

    /// In-flight background-preload dispatches from `setActiveModelAsync`
    /// AND `requestDownload` (engine#288, generalized in engine#306), keyed
    /// by model id rather than `TouchUpModelSelection`: `requestDownload`
    /// takes an `LLMModelType`, which has no selection counterpart for a
    /// catalogue-only model (e.g. `yooz-instruct-4b`), so the id string is
    /// the only key both dispatch paths share. `TouchUpModelSelection.rawValue`
    /// and `LLMModelType.rawValue` agree for every id both types can name,
    /// so a picker switch to a model and an explicit download of the same
    /// model still collapse onto one dispatch (the cross-path dedupe PR #290
    /// relied on). A switch never cancels another dispatch's download — it
    /// runs to completion in the background — and same-id re-requests
    /// dedupe onto the existing handle. Entries remove themselves on
    /// completion via `clearBackgroundPreload`.
    private var backgroundPreloadTasks: [String: Task<Void, Never>] = [:]

    /// Per-tier LLM backend, created on demand (engine#303 — catalogue-backed
    /// `LLMModelType` replaces the fixed `lightModel`/`qualityModel` pair
    /// this dictionary generalizes). Never pruned on `unload(_:)`: an entry
    /// staying present with `isLoaded == false` is the existing "wrapper
    /// stays, weights free" contract (see `evictModelsExcept`'s doc).
    private var backends: [LLMModelType: any LLMBackend] = [:]

    /// RAM-tiered residency governor policy (`<= 16 GB` Air vs `>= 24 GB`).
    let residencyPolicy: TouchUpResidencyPolicy
    private let residency: MLXResidency
    private let applyResidencyDirective: @Sendable (MLXResidencyDirective) -> Void
    private let now: @Sendable () -> Date
    private let backendFactory: @Sendable (LLMModelType, String) -> any LLMBackend

    private var lastQualityActivityAt: Date?
    private var qualityInUseCount: Int = 0
    private var qualityIdleUnloadTask: Task<Void, Never>?
    private var qualityUnloadedForGovernor: Bool = false
    private var pendingPrewarm: [LLMModelType: (prompt: String, workloadClass: MLXWorkloadClass)] = [:]
    private var memoryPressureSource: DispatchSourceMemoryPressure?

    /// The Apple Intelligence backend (Foundation Models, macOS 26+)
    private var foundationModelsBackend: FoundationModelsBackend?

    /// Bundle identifier for model loading
    private let bundleIdentifier: String

    /// Per-tier lifecycle state (engine#125). Drives the `state`
    /// field on `/v1/llm/status` for the picker's active model.
    /// Transitions per tier:
    ///   .idle → .loading (enqueueLoad starts)
    ///   .loading → .ready (preloadModel succeeded)
    ///   .loading → .failed (preloadModel threw)
    ///   .loading → .idle (cancellation)
    ///   .failed | .ready → .loading (next enqueueLoad)
    private var loadStates: [LLMModelType: LoadState] = [:]

    /// Per-tier last-load error. Cleared on the next `enqueueLoad`
    /// (which transitions to .loading). Surfaced via
    /// `/v1/llm/status.lastError` when the active tier's state is
    /// `.failed`.
    private var lastLoadErrors: [LLMModelType: String] = [:]

    /// In-flight load handles (engine#125). When non-nil for a tier,
    /// a subsequent `enqueueLoad(_:)` for that tier returns this
    /// same handle so concurrent callers share one underlying load
    /// (idempotent dedup).
    private var inFlightLoadTasks: [LLMModelType: Task<Void, Error>] = [:]

    /// Backing storage for `activeModel`. Defaults to `.yoozLight` so
    /// callers that never `setActiveModel` see the pre-picker behaviour.
    private var _activeModel: TouchUpModelSelection = .yoozLight

    /// Currently active TouchUp model. Drives `/v1/touchup` routing
    /// via `processWithActiveModel(...)` and is reflected back to
    /// clients through the picker API (`GET /v1/touchup/models`).
    ///
    /// A computed `async` property (engine#226), not a plain stored one, so
    /// EVERY read — including one that bypasses `availableModels()` /
    /// `setActiveModel(Async)` / `processWithActiveModel` — restores the
    /// persisted selection first. Several existing call sites read
    /// `.activeModel` directly without calling any of those first (e.g.
    /// `ModelManagementEndpoints`'s delete-guard, `/v1/llm/status`); those
    /// would otherwise silently observe the compiled-in `.yoozLight`
    /// default instead of a real persisted selection until some OTHER
    /// route happened to run first. External call-site syntax is
    /// unchanged (`await engine.activeModel` already required `await` —
    /// actor property access always does), so this closes the gap with no
    /// external API break.
    public var activeModel: TouchUpModelSelection {
        get async {
            await restorePersistedSelectionIfNeeded()
            return _activeModel
        }
    }

    /// Whether the engine has been preloaded
    public private(set) var isPreloaded: Bool = false

    /// User-preferred LLM for touch-up. Routing inside `process()` remains
    /// mode-based (light-fast path, quality when replacements warrant it);
    /// this property exists so thin clients can round-trip a dropdown
    /// selection through the server. Held for the engine process lifetime
    /// only — clients that need cross-session persistence must cache
    /// their own selection and re-apply via `POST /v1/llm/model` on
    /// reconnect. Wire contract: `LLMModelType.rawValue` surfaced by
    /// `GET /v1/llm/models.current` and set by `POST /v1/llm/model`.
    public private(set) var preferredModel: LLMModelType = .yoozLight

    /// Whether the light model is loaded. Reads the backend dictionary
    /// directly (not `backend(for:)`, which create-on-demand) — an
    /// uninstantiated tier reports `false` rather than being materialized
    /// just to answer this check.
    public var isLightModelLoaded: Bool {
        get async {
            guard let model = backends[.yoozLight] else { return false }
            return await model.isLoaded
        }
    }

    /// Whether the quality model is loaded. Same not-create-on-demand
    /// contract as `isLightModelLoaded`.
    public var isQualityModelLoaded: Bool {
        get async {
            guard let model = backends[.yoozQuality] else { return false }
            return await model.isLoaded
        }
    }

    /// Whether Apple Intelligence is available and loaded
    public var isFoundationModelsLoaded: Bool {
        get async {
            guard let backend = foundationModelsBackend else { return false }
            return await backend.isLoaded
        }
    }

    /// Active HuggingFace download fraction for the given LLM tier, in
    /// [0.0, 1.0]. Returns 0 before a load starts, ticks up while
    /// `MLXLLMBackend.load()` streams the snapshot, and stays at 1.0
    /// after a successful load until `unload` resets it. Returns nil
    /// when the backend instance for that tier hasn't been instantiated
    /// yet (e.g. quality has never been requested). Used by
    /// `/v1/llm/status` and the consumer-side progress banner.
    public func downloadProgress(for modelType: LLMModelType) async -> Double? {
        guard let model = backends[modelType] else { return nil }
        return await model.downloadProgress
    }

    // MARK: - Backend access (engine#303)

    /// Get-or-create the backend for `modelType`. Every catalogued model
    /// resolves here identically — there is no per-tier special case left,
    /// the point of the catalogue-backed refactor.
    private func backend(for modelType: LLMModelType) -> any LLMBackend {
        if let existing = backends[modelType] { return existing }
        let created = backendFactory(modelType, bundleIdentifier)
        backends[modelType] = created
        return created
    }

    /// Ensure `modelType`'s weights are resident. Idempotent — delegates to
    /// the backend's own `isLoaded` guard, so a redundant call is a cheap
    /// no-op rather than a second load attempt.
    private func ensureLoaded(_ modelType: LLMModelType) async throws {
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
        logger.info("\(modelType.rawValue, privacy: .public) model loaded on demand")
    }

    /// Coalesced, bounded load through `enqueueLoad(_:)` so concurrent
    /// callers (e.g., `prewarmPrefix` background reload + incoming `process()`
    /// or `generate()`) share one in-flight load rather than racing parallel
    /// `backend.load()` calls.
    private func loadCoalesced(_ modelType: LLMModelType) async throws {
        let model = backend(for: modelType)
        guard await !model.isLoaded else { return }
        let task = enqueueLoad(modelType)
        try await awaitLoadTask(
            task,
            deadlineSeconds: EngineConfig.modelLoadDeadlineSeconds
        )
    }

    private func applyQualityResidencyCap(loaded: Bool) {
        let overrideBytes: Int? = loaded
            ? residencyPolicy.touchUpCacheCapWhen4BLoadedBytes
            : nil
        let directive = residency.setCategoryBudgetOverride(overrideBytes, for: .touchUp)
        if residency.isResident(.touchUp) {
            applyResidencyDirective(directive)
        }
    }

    private func touchQualityActivity() {
        lastQualityActivityAt = now()
        scheduleQualityIdleUnloadIfNeeded()
    }

    private func scheduleQualityIdleUnloadIfNeeded() {
        qualityIdleUnloadTask?.cancel()
        qualityIdleUnloadTask = nil
        let ttl = residencyPolicy.qualityIdleTTLSeconds
        guard ttl > 0, qualityInUseCount == 0 else { return }
        qualityIdleUnloadTask = Task { [weak self] in
            let sleepNanos = UInt64(max(0.01, ttl) * 1_000_000_000)
            try? await Task.sleep(nanoseconds: sleepNanos)
            guard !Task.isCancelled else { return }
            await self?.evaluateQualityIdleUnloadIfNeeded()
        }
    }

    /// Unload `yooz-quality-v3` if the idle TTL has elapsed while preserving
    /// `activeModel == .yoozQuality` (ENG-602 16 GB Air Residency Governor).
    @discardableResult
    public func evaluateQualityIdleUnloadIfNeeded() async -> Bool {
        let ttl = residencyPolicy.qualityIdleTTLSeconds
        guard ttl > 0 else { return false }
        guard await isQualityModelLoaded else { return false }
        // Re-check synchronously after the `await isQualityModelLoaded` hop so no
        // concurrent `processWithActiveModel` / `prewarmPrefix` can increment
        // `qualityInUseCount` before `unload(.yoozQuality)` begins.
        guard qualityInUseCount == 0,
              let last = lastQualityActivityAt,
              now().timeIntervalSince(last) >= ttl else {
            return false
        }
        await unloadQualityPreservingActiveSelection()
        return true
    }

    private func unloadQualityPreservingActiveSelection() async {
        await unload(.yoozQuality)
        qualityUnloadedForGovernor = true
        let row = await catalogRow(for: .yoozQuality)
        await publishLoadStateChanged(LLMModelType.yoozQuality.rawValue, state: row.loadState)
        await EngineEventBus.shared.publish(EngineEvent(
            kind: .residencyChanged,
            module: Self.selectionStoreModule,
            modelId: LLMModelType.yoozQuality.rawValue
        ))
    }

    /// Handle macOS memory pressure events.
    ///
    /// - `.warning`: drops cached KV state across loaded tiers on all machines.
    /// - `.critical`: drops cached KV state on all machines, and on `.constrained16GB`
    ///   (`<= 18 GiB`) systems also unloads idle `yooz-quality-v3` while preserving
    ///   `activeModel == .yoozQuality`. (`>= 24 GB` machines keep Quality resident.)
    public func handleMemoryPressure(_ level: TouchUpMemoryPressureLevel) async {
        switch level {
        case .normal:
            break
        case .warning:
            _ = await clearCache(nil)
        case .critical:
            _ = await clearCache(nil)
            guard residencyPolicy.tier == .constrained16GB else { return }
            guard await isQualityModelLoaded else { return }
            // Re-check synchronously after `await isQualityModelLoaded` with no
            // suspension point before initiating `unload(.yoozQuality)`.
            if qualityInUseCount == 0 {
                await unloadQualityPreservingActiveSelection()
            }
        }
    }

    private func installMemoryPressureMonitorIfNeeded() {
        guard memoryPressureSource == nil else { return }
        let source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.warning, .critical],
            queue: DispatchQueue.global(qos: .utility)
        )
        source.setEventHandler { [weak self] in
            let event = source.data
            let level: TouchUpMemoryPressureLevel
            if event.contains(.critical) {
                level = .critical
            } else if event.contains(.warning) {
                level = .warning
            } else {
                return
            }
            Task { await self?.handleMemoryPressure(level) }
        }
        source.resume()
        memoryPressureSource = source
    }

    // MARK: - Initialization

    /// Internal init for `.shared` plus `@testable` access from
    /// `LLMModule` consumers. Production code must go through `.shared` so
    /// the singleton contract holds; tests that need a fresh instance
    /// construct one directly under `@testable import LLMModule`.
    ///
    /// `selectionStore`'s default constructs a fresh, isolated instance
    /// PER CALL (a new temp-file path each time) — every plain
    /// `TouchUpEngine()` test instance gets its own throwaway persistence,
    /// never the shared production file. See the `selectionStore` property
    /// doc for why this matters.
    init(
        bundleIdentifier: String = "live.yooz.engine",
        selectionStore: ModelSelectionStore = ModelSelectionStore(
            fileURL: FileManager.default.temporaryDirectory
                .appendingPathComponent("touchup-selection-\(UUID().uuidString).json")
        ),
        residencyPolicy: TouchUpResidencyPolicy = TouchUpResidencyPolicy(),
        residency: MLXResidency = MLXResidency(),
        applyResidencyDirective: @escaping @Sendable (MLXResidencyDirective) -> Void = { _ in },
        now: @escaping @Sendable () -> Date = { Date() },
        backendFactory: (@Sendable (LLMModelType, String) -> any LLMBackend)? = nil
    ) {
        self.bundleIdentifier = bundleIdentifier
        self.selectionStore = selectionStore
        self.residencyPolicy = residencyPolicy
        self.residency = residency
        self.applyResidencyDirective = applyResidencyDirective
        self.now = now
        self.backendFactory = backendFactory ?? { modelType, bundleId in
            MLXLLMBackend.create(for: modelType, bundleIdentifier: bundleId)
        }
    }

    // MARK: - Lifecycle

    /// Preload models for immediate use.
    ///
    /// This loads the light model (Yooz-Light) which is embedded in the app bundle.
    /// The quality model (Yooz-Quality) is loaded on-demand when needed.
    /// Apple Intelligence is loaded if available (macOS 26+).
    public func preload(loadQuality: Bool = false) async throws {
        logger.info("Preloading TouchUpEngine...")

        try await loadCoalesced(.yoozLight)
        logger.info("Yooz-Light model loaded")

        if loadQuality {
            try await loadCoalesced(.yoozQuality)
            logger.info("Yooz-Quality model loaded")
        }

        // Try to load Apple Intelligence if available
        await loadFoundationModelsIfAvailable()

        isPreloaded = true
        logger.info("TouchUpEngine preloaded successfully")
    }

    /// Try to load the Foundation Models backend if available on this system.
    private func loadFoundationModelsIfAvailable() async {
        let backend = FoundationModelsBackend()
        guard backend.isAvailable() else {
            logger.info("Apple Intelligence not available on this system")
            return
        }

        do {
            try await backend.load()
            foundationModelsBackend = backend
            logger.info("Apple Intelligence backend loaded")
        } catch {
            logger.warning("Failed to load Apple Intelligence: \(error.localizedDescription)")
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
        logger.info("TouchUpEngine unloaded")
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
    private func evictModelsExcept(_ keep: TouchUpModelSelection) async {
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
        logger.info(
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
        logger.info("TouchUpEngine preferredModel set to \(modelType.rawValue, privacy: .public)")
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

    // MARK: - Raw LLM Generation

    /// Generate text using a specified model.
    /// Used by the `/v1/llm/generate` endpoint.
    ///
    /// - Parameters:
    ///   - prompt: The user prompt
    ///   - systemPrompt: System prompt for the model
    ///   - modelType: Which model to use (defaults to light)
    ///   - workloadClass: GPU admission class (engine#228). Defaults to
    ///     `.background` — matches the issue's classification of raw
    ///     `/v1/llm/generate` calls as throughput work. Callers with a
    ///     genuinely latency-sensitive one-off generation can override.
    /// - Returns: Generated text
    public func generate(
        prompt: String,
        systemPrompt: String,
        modelType: LLMModelType = .yoozLight,
        workloadClass: MLXWorkloadClass = .background
    ) async throws -> String {
        try await loadCoalesced(modelType)
        let model = backend(for: modelType)
        // No proofreading salvage on the raw path: this serves
        // `/v1/llm/generate`, whose callers want the model's actual output
        // (engine#312). `process()` below keeps it, where it belongs.
        return try await model.generate(
            prompt: prompt, systemPrompt: systemPrompt, workloadClass: workloadClass,
            postProcess: false
        )
    }

    // MARK: - TouchUp Processing

    /// Process text with mode-aware prompt selection and smart two-model routing.
    ///
    /// - Parameters:
    ///   - text: Transcribed text (with replacements already applied)
    ///   - mode: Processing mode controlling prompt and model selection
    ///   - replacements: List of (original, replacement) tuples to validate
    ///   - workloadClass: GPU admission class (engine#228). Defaults to
    ///     `.background` — TouchUp generation is throughput work per the
    ///     issue's classification.
    ///   - contextVocabulary: Optional dictation vocabulary hint
    ///     (engine#280 Phase 4 / ENG-401). Sanitized, deduped, and capped
    ///     (`cappedContextVocabulary`) and, when the per-`(backend, mode)`
    ///     matrix (`EngineConfig.isTouchUpContextEnabled(backend:mode:)`)
    ///     enables this cell, appended to the selected prompt via `withContext`.
    ///     Nil is a no-op.
    ///   - contextAppName: Optional frontmost-app display name for the
    ///     same eval-gated injection, sanitized and length-capped
    ///     (`sanitizedContextAppName`). Nil is a no-op.
    ///   - contextScenario: Optional coarse scenario hint (`code_editor`,
    ///     `terminal`, `chat`, `email`, `prose`) for scenario-aware guidance.
    ///     Nil is a no-op.
    /// - Returns: ProcessResult with cleaned text and metadata
    public func process(
        text: String,
        mode: TouchUpMode,
        replacements: [(original: String, replacement: String)] = [],
        workloadClass: MLXWorkloadClass = .background,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil,
        structureMode: String? = nil,
        bulletStyle: String? = nil,
        isPushToTalk: Bool? = nil,
        enableLegacySpokenPunctuation: Bool? = nil
    ) async -> TouchUpProcessor.ProcessResult {
        let replacementStructs = replacements.map {
            TouchUpProcessor.Replacement(original: $0.original, replacement: $0.replacement)
        }

        // Mode off: no LLM cleanup is requested — return regex-only (voice
        // commands) without loading any model. Must precede the lazy-load below
        // so "off" never triggers a multi-hundred-MB download.
        if mode == .off {
            return TouchUpProcessor.processRegexOnly(text: text, replacements: replacementStructs)
        }

        // Lazy-load the light model on first use, mirroring `generate()`. The
        // in-process path (epic #192) has no eager-loader — `bootstrap()` only
        // registers actors — so without this the model would never load and
        // every cleanup would silently downgrade to regex-only passthrough.
        // Only fall back to regex-only if creation/load genuinely fails.
        let light = backend(for: .yoozLight)
        if await !light.isLoaded {
            do {
                try await loadCoalesced(.yoozLight)
            } catch {
                logger.error("Light model load failed: \(error.localizedDescription)")
            }
        }
        guard await light.isLoaded else {
            logger.warning("Light model unavailable, using regex-only processing")
            return TouchUpProcessor.processRegexOnly(
                text: text,
                replacements: replacementStructs,
                applyLegacyCommands: Self.resolvedApplyLegacyCommands(
                    structureMode: structureMode,
                    enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
                )
            )
        }

        // If we have replacements, ensure quality model is loaded (unless governor
        // idle-unloaded it or a background reload is already in flight).
        var qualityLoadError: String?
        if !replacements.isEmpty,
           loadStates[.yoozQuality] != .loading,
           !qualityUnloadedForGovernor {
            do {
                try await loadCoalesced(.yoozQuality)
            } catch {
                qualityLoadError = error.localizedDescription
                logger.error("Failed to load quality model: \(error.localizedDescription)")
            }
        }

        // Check if quality model is available and loaded
        let qualityAvailable: Bool
        if let quality = backends[.yoozQuality] {
            qualityAvailable = await quality.isLoaded
        } else {
            qualityAvailable = false
        }

        // Select the proofread prompt via the shared composer and derive the
        // context-matrix column from the model that actually runs it
        // (replacement-free requests and `.light` mode always execute on Light
        // even when Quality weights are resident).
        let usesQualityModel = !replacements.isEmpty && qualityAvailable && backends[.yoozQuality] != nil
        let contextBackend = Self.contextBackend(for: mode, usesQualityModel: usesQualityModel)
        let proofreadPrompt = Self.composeMLXProofreadSystemPrompt(
            mode: mode,
            qualityPromptSelected: qualityAvailable,
            contextBackend: contextBackend,
            contextVocabulary: contextVocabulary,
            contextAppName: contextAppName,
            contextScenario: contextScenario
        ) ?? TouchUpPrompts.proofread

        // Route to appropriate processing
        if !replacements.isEmpty, qualityAvailable, let quality = backends[.yoozQuality] {
            qualityInUseCount += 1
            defer {
                qualityInUseCount -= 1
                touchQualityActivity()
            }
            return await executeMLXTouchUp(MLXTouchUpExecutionRequest(
                text: text,
                replacements: replacementStructs,
                lightModel: light,
                targetModel: quality,
                reportedModelUsed: .quality,
                proofreadPrompt: proofreadPrompt,
                workloadClass: workloadClass,
                contextScenario: contextScenario,
                structureMode: structureMode,
                bulletStyle: bulletStyle,
                isPushToTalk: isPushToTalk,
                enableLegacySpokenPunctuation: enableLegacySpokenPunctuation,
                fallbackReasonOverride: nil
            ))
        } else {
            let degradedReason = (!replacements.isEmpty ? qualityLoadError.map { "Quality model unavailable: \($0)" } : nil)
            return await executeMLXTouchUp(MLXTouchUpExecutionRequest(
                text: text,
                replacements: [],
                lightModel: light,
                targetModel: light,
                reportedModelUsed: .light,
                proofreadPrompt: proofreadPrompt,
                workloadClass: workloadClass,
                contextScenario: contextScenario,
                structureMode: structureMode,
                bulletStyle: bulletStyle,
                isPushToTalk: isPushToTalk,
                enableLegacySpokenPunctuation: enableLegacySpokenPunctuation,
                fallbackReasonOverride: degradedReason
            ))
        }
    }

    /// Process text using Apple Intelligence backend directly.
    /// Falls back to MLX models if Foundation Models unavailable.
    ///
    /// - Parameters:
    ///   - contextVocabulary: Optional dictation vocabulary hint
    ///     (engine#280 Phase 4 / ENG-401). Appended via `withContext` when the
    ///     `(.apple, mode)` cell is enabled in `EngineConfig.defaultTouchUpContextMatrix`
    ///     (or forwarded to `process(...)` on MLX fallback).
    ///   - contextAppName: Same per-cell gating as `contextVocabulary`.
    ///   - contextScenario: Optional coarse scenario hint (`code_editor`,
    ///     `terminal`, `chat`, `email`, `prose`).
    public func processWithFoundationModels(
        text: String,
        mode: TouchUpMode,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil,
        structureMode: String? = nil,
        bulletStyle: String? = nil,
        isPushToTalk: Bool? = nil,
        enableLegacySpokenPunctuation: Bool? = nil
    ) async -> TouchUpProcessor.ProcessResult {
        let startTime = CFAbsoluteTimeGetCurrent()

        // Lazy-load Apple Intelligence on first use (the in-process path has no
        // eager-loader). `load()` just opens a LanguageModelSession — the system
        // model is resident, no download — so this is cheap and idempotent.
        if foundationModelsBackend == nil {
            await loadFoundationModelsIfAvailable()
        }
        guard let backend = foundationModelsBackend, await backend.isLoaded else {
            logger.warning("Foundation Models not available, falling back to MLX")
            var result = await process(
                text: text, mode: mode,
                contextVocabulary: contextVocabulary, contextAppName: contextAppName,
                contextScenario: contextScenario,
                structureMode: structureMode,
                bulletStyle: bulletStyle,
                isPushToTalk: isPushToTalk,
                enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
            )
            result = TouchUpProcessor.ProcessResult(
                text: result.text,
                keepDecisions: result.keepDecisions,
                modelUsed: result.modelUsed,
                latencyMs: result.latencyMs,
                fallbackReason: "Foundation Models not available, used MLX",
                structureKind: result.structureKind,
                structureItemCount: result.structureItemCount,
                stage1Used: result.stage1Used
            )
            return result
        }

        guard let systemPrompt = Self.foundationModelsSystemPrompt(
            for: mode,
            contextVocabulary: contextVocabulary,
            contextAppName: contextAppName,
            contextScenario: contextScenario
        ) else {
            return processRegexOnly(text: text)
        }

        do {
            let result = try await backend.generate(prompt: text, systemPrompt: systemPrompt)
            let latencyMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000
            return TouchUpProcessor.ProcessResult(
                text: result,
                keepDecisions: [],
                modelUsed: .foundationModels,
                latencyMs: latencyMs,
                fallbackReason: nil
            )
        } catch {
            logger.error("Foundation Models generation failed: \(error.localizedDescription)")
            // Apply voice commands as minimal processing before returning
            let processed = TouchUpProcessor.applyCommands(text)
            let latencyMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000
            return TouchUpProcessor.ProcessResult(
                text: processed,
                keepDecisions: [],
                modelUsed: .fallbackRegex,
                latencyMs: latencyMs,
                fallbackReason: "Foundation Models failed: \(error.localizedDescription)"
            )
        }
    }

    /// Process text with regex only (no LLM).
    public nonisolated func processRegexOnly(
        text: String,
        replacements: [(original: String, replacement: String)] = []
    ) -> TouchUpProcessor.ProcessResult {
        let replacementStructs = replacements.map {
            TouchUpProcessor.Replacement(original: $0.original, replacement: $0.replacement)
        }
        return TouchUpProcessor.processRegexOnly(text: text, replacements: replacementStructs)
    }

    // MARK: - Prompt Selection

    /// Resolve the context-matrix backend column from the model that actually
    /// executes `proofreadPrompt` and the prompt tier selected for `mode`
    /// (ENG-401 R1 S1, yooz-engine#335).
    ///
    /// Invariant: `process(...)` routes replacement-free requests to the Light
    /// model (`lightModel` slot) even when Quality weights are resident
    /// (`qualityAvailable == true`). Thus, a replacement-free `.standard` call
    /// selects `YoozPrompts.qualityStandard` via `selectPrompt(for:qualityAvailable:)`
    /// yet executes on `light`, so `contextBackend(for: .standard, usesQualityModel: false)`
    /// resolves `.light` (gated by `light/standard`). When replacements are
    /// present and Quality is loaded (`usesQualityModel == true`), Quality runs
    /// `TouchUpPrompts.validateAndProofread` and `.standard`/`.full` resolve `.quality`.
    /// Consequently `light/standard` and `quality/standard` must stay aligned in
    /// `EngineConfig.defaultTouchUpContextMatrix` unless that routing changes.
    static func contextBackend(
        for mode: TouchUpMode,
        usesQualityModel: Bool
    ) -> EngineConfig.TouchUpContextBackend {
        guard usesQualityModel, mode != .light else { return .light }
        return .quality
    }

    /// Compose the Apple Intelligence (Foundation Models) system prompt for
    /// `mode`, applying the `.apple` per-cell context gate and vocabulary cap.
    /// Returns `nil` for `.off` (regex-only path).
    static func foundationModelsSystemPrompt(
        for mode: TouchUpMode,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil
    ) -> String? {
        let basePrompt: String
        switch mode {
        case .off:
            return nil
        case .light, .standard:
            basePrompt = YoozPrompts.appleStandard
        case .full:
            basePrompt = YoozPrompts.appleFull
        }

        return Self.withContext(
            prompt: basePrompt,
            backend: .apple,
            mode: mode,
            vocabulary: Self.cappedContextVocabulary(contextVocabulary),
            appName: contextAppName,
            scenario: contextScenario
        )
    }

    /// Pure system-prompt composer shared by `process`, `processWithActiveModel`,
    /// and `prewarmPrefix` so prompt text and SHA-256 hash never diverge.
    static func composeMLXProofreadSystemPrompt(
        mode: TouchUpMode,
        qualityPromptSelected: Bool,
        contextBackend: EngineConfig.TouchUpContextBackend,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil
    ) -> String? {
        guard mode != .off else { return nil }
        let base = selectBasePrompt(for: mode, qualityAvailable: qualityPromptSelected)
        return Self.withContext(
            prompt: base,
            backend: contextBackend,
            mode: mode,
            vocabulary: Self.cappedContextVocabulary(contextVocabulary),
            appName: contextAppName,
            scenario: contextScenario
        )
    }

    /// Compose the exact proofreading system prompt that `processWithActiveModel`
    /// uses for the active TouchUp selection, mode, and sanitized context.
    public func composeProofreadSystemPrompt(
        mode: TouchUpMode,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil
    ) async -> String? {
        guard mode != .off else { return nil }
        await restorePersistedSelectionIfNeeded()
        switch await activeModel {
        case .foundationModels:
            return Self.foundationModelsSystemPrompt(
                for: mode,
                contextVocabulary: contextVocabulary,
                contextAppName: contextAppName,
                contextScenario: contextScenario
            )
        case .yoozLight:
            let qualityAvailable = await isQualityModelLoaded
            return Self.composeMLXProofreadSystemPrompt(
                mode: mode,
                qualityPromptSelected: qualityAvailable,
                contextBackend: Self.contextBackend(for: mode, usesQualityModel: false),
                contextVocabulary: contextVocabulary,
                contextAppName: contextAppName,
                contextScenario: contextScenario
            )
        case .yoozQuality:
            return Self.composeMLXProofreadSystemPrompt(
                mode: mode,
                qualityPromptSelected: true,
                contextBackend: Self.contextBackend(for: mode, usesQualityModel: true),
                contextVocabulary: contextVocabulary,
                contextAppName: contextAppName,
                contextScenario: contextScenario
            )
        }
    }

    /// Select the appropriate proofread prompt based on mode and model availability.
    ///
    /// Note on `process(...)` vs `processWithActiveModel(...)` (yooz-engine#335):
    /// `process(...)` uses `qualityAvailable` here so replacement-free `.standard`
    /// / `.full` calls still receive `YoozPrompts.qualityStandard` / `qualityFull`
    /// when Quality weights are loaded, even though `process(...)` executes the
    /// replacement-free proofreading pass on the Light model (`lightModel`) and
    /// therefore gates context injection via `contextBackend(..., usesQualityModel: false)`
    /// (`light/standard`). Calls with replacements route Quality through
    /// `TouchUpPrompts.validateAndProofread` (`usesQualityModel: true`, `quality/*`).
    private static func selectBasePrompt(
        for mode: TouchUpMode,
        qualityAvailable: Bool
    ) -> String {
        switch mode {
        case .off:
            // Should not reach here; off mode skips LLM entirely
            return TouchUpPrompts.proofread
        case .light:
            return YoozPrompts.lightStandard
        case .standard:
            return qualityAvailable ? YoozPrompts.qualityStandard : YoozPrompts.lightStandard
        case .full:
            return qualityAvailable ? YoozPrompts.qualityFull : YoozPrompts.lightFull
        }
    }

    // MARK: - Context injection (engine#280 Phase 4, eval-gated)

    /// Server-side defensive cap on the NUMBER of vocabulary terms attached
    /// to a TouchUp request (engine#280 / whisper#317): regardless of how
    /// many terms a caller sends, at most this many are honored downstream.
    /// Applied on receipt in `process(...)`/`processWithActiveModel(...)`
    /// so neither call path (loopback `APIServer` nor in-process
    /// `InProcessTransport`) can forget to enforce it. See also
    /// `touchUpContextTermCharacterCap`/`touchUpContextAppNameCharacterCap`
    /// for the SIZE bounds (review item 1) — this cap alone does not bound
    /// how long any individual term or the app name can be.
    public static let touchUpContextVocabularyCap = 30

    /// Per-term character cap (engine#280 review item 1). A term longer
    /// than this is DROPPED entirely rather than truncated: truncating
    /// mid-word could turn a real term into a different, misleading word
    /// (e.g. a 200-char product name truncated to "Ac" reads as noise, or
    /// worse, a real different term), whereas dropping it just means that
    /// one term never made it into the prompt.
    public static let touchUpContextTermCharacterCap = 100

    /// Character cap for the app name (engine#280 review item 1). Unlike
    /// vocabulary terms, there is only ever one app name, so an over-cap
    /// value is TRUNCATED rather than dropped — losing the feature
    /// entirely for an app with a long display name is a worse outcome
    /// than a truncated one.
    public static let touchUpContextAppNameCharacterCap = 60

    /// Shared control-character/whitespace sanitizer (engine#280 review
    /// item 2), used by both vocabulary terms and the app name: collapses
    /// embedded newlines, tabs, and any other control character — plus
    /// runs of plain whitespace — down to a single space, then trims the
    /// ends. Without this, a caller-supplied term or app name containing a
    /// raw newline could corrupt the composed prompt's line structure
    /// (e.g. injecting a fake extra "Text will be pasted into:" line).
    static func sanitizedContextText(_ text: String) -> String {
        let breakCharacters = CharacterSet.controlCharacters.union(.whitespacesAndNewlines)
        return text.components(separatedBy: breakCharacters)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
    }

    /// Sanitize one vocabulary term: the shared whitespace/control-character
    /// cleanup above, plus dropping commas (review item 2) — the composed
    /// prompt joins terms with `", "`, so an un-dropped comma inside a term
    /// like "Acme, Inc." would read ambiguously as two separate terms in
    /// that list. Commas become spaces (not deleted outright) so both
    /// "Acme,Inc" and "Acme, Inc." land as the same "Acme Inc." rather than
    /// gluing words together.
    static func sanitizedContextTerm(_ term: String) -> String {
        sanitizedContextText(term.replacingOccurrences(of: ",", with: " "))
    }

    /// Sanitize the app name: the shared whitespace/control-character
    /// cleanup only — commas are legitimate in an app name ("Acme, Inc." is
    /// unambiguous on its own, unlike inside a comma-joined list) — plus
    /// the character cap (review item 1). Returns `nil` for a `nil` or
    /// blank-after-sanitizing input.
    static func sanitizedContextAppName(_ appName: String?) -> String? {
        guard let appName else { return nil }
        let sanitized = sanitizedContextText(appName)
        guard !sanitized.isEmpty else { return nil }
        guard sanitized.count > touchUpContextAppNameCharacterCap else { return sanitized }
        return String(sanitized.prefix(touchUpContextAppNameCharacterCap))
    }

    /// Receipt-time pipeline for `contextVocabulary` (engine#280 review item
    /// 2): sanitize -> drop terms that are empty after sanitizing OR exceed
    /// `touchUpContextTermCharacterCap` (dropped whole, never truncated —
    /// see that constant's doc) -> dedupe case-insensitively (first
    /// occurrence wins) -> cap to `touchUpContextVocabularyCap`. The ORDER
    /// matters: capping before filtering would let blank, over-length, or
    /// duplicate terms consume cap slots that a real term further down the
    /// caller's list needed. A pure, synchronous transform — testable
    /// without a loaded model.
    static func cappedContextVocabulary(_ vocabulary: [String]?) -> [String]? {
        guard let vocabulary else { return nil }
        var seenLowercased = Set<String>()
        var result: [String] = []
        for term in vocabulary {
            let sanitized = sanitizedContextTerm(term)
            guard !sanitized.isEmpty, sanitized.count <= touchUpContextTermCharacterCap else { continue }
            guard seenLowercased.insert(sanitized.lowercased()).inserted else { continue }
            result.append(sanitized)
            if result.count == touchUpContextVocabularyCap { break }
        }
        return result
    }

    /// Append a compact context/scenario block to `prompt` when injection is
    /// enabled for `(backend, mode)` (`EngineConfig.isTouchUpContextEnabled`)
    /// and at least one of `vocabulary`/`appName`/`scenario` is non-empty
    /// after sanitizing. Applied to `selectPrompt`'s RETURN VALUE, never to
    /// the `YoozPrompts` constants themselves — `YoozPromptsParityTests` locks
    /// those verbatim against the fine-tuned weights' training data, so this
    /// composition step must stay strictly downstream of them. Disabling the
    /// cell, or omitting all fields, reproduces `prompt` byte-for-byte.
    /// Sanitizes each term and the app name itself (via the shared helpers
    /// above) so this function is safe even when called directly with
    /// un-sanitized input (as the pure-function tests do) — the count cap
    /// (30 terms) is `cappedContextVocabulary`'s job upstream, not re-applied
    /// here.
    static func withContext(
        prompt: String,
        backend: EngineConfig.TouchUpContextBackend,
        mode: TouchUpMode,
        vocabulary: [String]?,
        appName: String?,
        scenario: String? = nil
    ) -> String {
        guard EngineConfig.isTouchUpContextEnabled(backend: backend, touchUpMode: mode) else {
            // One-line breadcrumb (engine#280 review item 5), counts only —
            // no term/app-name CONTENT in the log — so a future "why isn't
            // context showing up in the prompt" investigation doesn't need
            // a source dive to learn the cell is simply off.
            if vocabulary != nil || appName != nil || scenario != nil {
                let vocabCount = vocabulary?.count ?? 0
                let hasApp = appName != nil
                let hasScenario = scenario != nil
                logger.debug(
                    "TouchUp context disabled for \(backend.rawValue)/\(mode.rawValue) (vocab=\(vocabCount), app=\(hasApp), scenario=\(hasScenario))"
                )
            }
            return prompt
        }
        let terms = (vocabulary ?? [])
            .map(Self.sanitizedContextTerm)
            .filter { !$0.isEmpty && $0.count <= touchUpContextTermCharacterCap }
        let sanitizedAppName = Self.sanitizedContextAppName(appName)
        guard let block = YoozPrompts.contextBlock(
            vocabulary: terms,
            appName: sanitizedAppName,
            scenario: scenario
        ) else {
            return prompt
        }
        return prompt + "\n\n" + block
    }

    // MARK: - Model Info

    /// Whether `modelType`'s snapshot is on disk in the HF cache. Probes a
    /// throwaway backend when the tier hasn't been instantiated yet, so
    /// checking cache state never persists a backend instance just to look.
    private func isCached(_ modelType: LLMModelType) async -> Bool {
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
    private func catalogRow(for modelType: LLMModelType) async -> TouchUpModelInfo {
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
    private func restorePersistedSelectionIfNeeded() async {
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
            logger.error(
                "Persisted TouchUp selection \(storedId, privacy: .public) invalid; keeping \(self._activeModel.rawValue, privacy: .public)"
            )
            return
        }
        _activeModel = selection
        logger.info(
            "TouchUp active model restored from persistence: \(selection.rawValue, privacy: .public)"
        )
    }

    /// Update `activeModel`, persist it (engine#226), and publish
    /// `modelChanged`. Shared by both the blocking `setActiveModel` and the
    /// non-blocking `setActiveModelAsync` so the two entry points can never
    /// diverge on the persistence/eventing contract.
    private func recordActiveModel(_ selection: TouchUpModelSelection) async {
        _activeModel = selection
        logger.info("TouchUp active model set to \(selection.rawValue, privacy: .public)")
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
    private func clearBackgroundPreload(_ modelId: String) {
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
                logger.error(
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
    private func downloadModel(_ modelType: LLMModelType) async {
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

    private func publishLoadStateChanged(
        _ modelId: String, state: ModelLoadState, message: String? = nil
    ) async {
        await EngineEventBus.shared.publish(EngineEvent(
            kind: .loadStateChanged, module: Self.selectionStoreModule,
            modelId: modelId, loadState: state, message: message
        ))
    }

    /// Pre-warm the active TouchUp model's prefix KV cache (`POST /v1/touchup/prewarm`).
    ///
    /// Never triggers an HF download when weights are `.available` (not cached on disk).
    /// When the active MLX model (`.yoozLight` or `.yoozQuality`) is `.cached` on disk
    /// but not yet loaded (e.g. fresh launch before first dictation, or 16 GB Air 180s
    /// idle TTL unload), kicks off a non-blocking background load + Hot-KV prefix prewarm
    /// and immediately returns `.reloading`.
    public func prewarmPrefix(
        mode: TouchUpMode,
        workloadClass: MLXWorkloadClass = .background,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil
    ) async -> TouchUpPrewarmResponse {
        let start = ContinuousClock.now
        let prompt = await composeProofreadSystemPrompt(
            mode: mode,
            contextVocabulary: contextVocabulary,
            contextAppName: contextAppName,
            contextScenario: contextScenario
        )
        let promptSHA256 = prompt.map(EngineConfig.sha256Hex) ?? ""

        func elapsed() -> Double {
            start.duration(to: .now).millisecondsDouble
        }

        guard mode != .off,
              EngineConfig.isTouchUpPrewarmEnabled(),
              let prompt else {
            return TouchUpPrewarmResponse(
                status: .skipped,
                tokenCount: 0,
                promptSHA256: promptSHA256,
                elapsedMs: elapsed()
            )
        }

        let selection = await activeModel
        guard selection != .foundationModels else {
            return TouchUpPrewarmResponse(
                status: .skipped,
                tokenCount: 0,
                promptSHA256: promptSHA256,
                elapsedMs: elapsed()
            )
        }

        let targetType: LLMModelType = (selection == .yoozQuality) ? .yoozQuality : .yoozLight
        let targetBackend = backend(for: targetType)

        if await targetBackend.isLoaded {
            guard await activeModel == selection else {
                return TouchUpPrewarmResponse(
                    status: .skipped,
                    tokenCount: 0,
                    promptSHA256: promptSHA256,
                    elapsedMs: elapsed()
                )
            }
            return await runLoadedPrewarm(
                targetType: targetType,
                targetBackend: targetBackend,
                prompt: prompt,
                promptSHA256: promptSHA256,
                workloadClass: workloadClass,
                elapsed: elapsed
            )
        }

        // Target is not currently loaded. Never trigger an HF download if uncached.
        guard await targetBackend.isModelCached else {
            return TouchUpPrewarmResponse(
                status: .notLoaded,
                tokenCount: 0,
                promptSHA256: promptSHA256,
                elapsedMs: elapsed()
            )
        }

        // Re-check actor state after suspension points (`isLoaded` /
        // `isModelCached`): active selection may have changed or the backend
        // may have finished loading while we were suspended.
        guard await activeModel == selection else {
            return TouchUpPrewarmResponse(
                status: .skipped,
                tokenCount: 0,
                promptSHA256: promptSHA256,
                elapsedMs: elapsed()
            )
        }
        if await targetBackend.isLoaded {
            guard await activeModel == selection else {
                return TouchUpPrewarmResponse(
                    status: .skipped,
                    tokenCount: 0,
                    promptSHA256: promptSHA256,
                    elapsedMs: elapsed()
                )
            }
            return await runLoadedPrewarm(
                targetType: targetType,
                targetBackend: targetBackend,
                prompt: prompt,
                promptSHA256: promptSHA256,
                workloadClass: workloadClass,
                elapsed: elapsed
            )
        }

        // Target is `.cached` on disk and still active + unloaded: kick off a
        // non-blocking background load + Hot-KV prefix prewarm while the user
        // speaks so the first dictation does not pay the full cold load.
        pendingPrewarm[targetType] = (prompt, workloadClass)
        triggerBackgroundReloadAndPrewarm(for: targetType)
        return TouchUpPrewarmResponse(
            status: .reloading,
            tokenCount: 0,
            promptSHA256: promptSHA256,
            elapsedMs: elapsed()
        )
    }

    // swiftlint:disable:next function_parameter_count
    private func runLoadedPrewarm(
        targetType: LLMModelType,
        targetBackend: any LLMBackend,
        prompt: String,
        promptSHA256: String,
        workloadClass: MLXWorkloadClass,
        elapsed: () -> Double
    ) async -> TouchUpPrewarmResponse {
        do {
            let outcome = try await prewarmLoadedBackend(
                targetBackend,
                modelType: targetType,
                prompt: prompt,
                workloadClass: workloadClass
            )
            return TouchUpPrewarmResponse(
                status: outcome.wasHit ? .hit : .warmed,
                tokenCount: outcome.tokenCount,
                promptSHA256: promptSHA256,
                elapsedMs: elapsed()
            )
        } catch {
            logger.debug("TouchUp prewarm failed (non-fatal): \(error.localizedDescription)")
            return TouchUpPrewarmResponse(
                status: .notLoaded,
                tokenCount: 0,
                promptSHA256: promptSHA256,
                elapsedMs: elapsed()
            )
        }
    }

    private func triggerBackgroundReloadAndPrewarm(for modelType: LLMModelType) {
        let modelId = modelType.rawValue
        guard backgroundPreloadTasks[modelId] == nil else { return }
        backgroundPreloadTasks[modelId] = Task {
            await self.downloadModel(modelType)
            await self.prewarmAfterBackgroundReloadIfNeeded(for: modelType)
            self.clearBackgroundPreload(modelId)
        }
    }

    private func prewarmAfterBackgroundReloadIfNeeded(for modelType: LLMModelType) async {
        // Always consume the pending entry on every exit path (superseded
        // model switch, failed load, or prewarm disabled) so a stale prompt
        // can never replay on a future model switch.
        guard let pending = pendingPrewarm.removeValue(forKey: modelType) else {
            return
        }
        let expectedSelection: TouchUpModelSelection = (modelType == .yoozQuality) ? .yoozQuality : .yoozLight
        guard EngineConfig.isTouchUpPrewarmEnabled(),
              await activeModel == expectedSelection,
              let targetBackend = backends[modelType],
              await targetBackend.isLoaded else {
            return
        }
        _ = try? await prewarmLoadedBackend(
            targetBackend,
            modelType: modelType,
            prompt: pending.prompt,
            workloadClass: pending.workloadClass
        )
    }

    /// Prewarm the prefix KV cache on a loaded backend (warming optional
    /// `nava-structure` before `nava-touchup` on Quality so `nava-touchup`
    /// remains MRU) while holding `qualityInUseCount` against idle eviction.
    private func prewarmLoadedBackend(
        _ targetBackend: any LLMBackend,
        modelType: LLMModelType,
        prompt: String,
        workloadClass: MLXWorkloadClass
    ) async throws -> MLXPrewarmOutcome {
        if modelType == .yoozQuality {
            qualityInUseCount += 1
        }
        defer {
            if modelType == .yoozQuality {
                qualityInUseCount -= 1
                touchQualityActivity()
            }
        }
        let adapters = await targetBackend.registeredAdapterIDs
        let touchUpAdapterId: String? = (modelType == .yoozQuality && adapters.contains("nava-touchup"))
            ? "nava-touchup"
            : nil
        if modelType == .yoozQuality, adapters.contains("nava-structure") {
            _ = try? await targetBackend.prewarm(
                systemPrompt: YoozPrompts.navaStructure,
                workloadClass: workloadClass,
                adapterId: "nava-structure"
            )
        }
        return try await targetBackend.prewarm(
            systemPrompt: prompt,
            workloadClass: workloadClass,
            adapterId: touchUpAdapterId
        )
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

    /// Process text through the currently active model. Used by the
    /// `/v1/touchup` route; preserves the existing `mode` semantics
    /// (regex-only vs LLM, prompt strength) while letting the picker
    /// override which backend handles the LLM call.
    ///
    /// For `.yoozQuality`, the dispatch must NOT delegate to
    /// `process(...)` because that method auto-routes to the light
    /// model when `replacements.isEmpty`. The picker-aware path
    /// runs inference directly through the loaded quality backend
    /// so a user-picked Quality is honored regardless of whether
    /// replacements are present (except during the constrained-tier
    /// fallback window when Quality 4B is currently unloaded/reloading).
    public func processWithActiveModel(
        text: String,
        mode: TouchUpMode,
        replacements: [(original: String, replacement: String)] = [],
        workloadClass: MLXWorkloadClass = .background,
        contextVocabulary: [String]? = nil,
        contextAppName: String? = nil,
        contextScenario: String? = nil,
        structureMode: String? = nil,
        bulletStyle: String? = nil,
        isPushToTalk: Bool? = nil,
        enableLegacySpokenPunctuation: Bool? = nil
    ) async -> TouchUpProcessor.ProcessResult {
        await restorePersistedSelectionIfNeeded()
        if mode == .off {
            return processRegexOnly(text: text, replacements: replacements)
        }
        switch await activeModel {
        case .foundationModels:
            return await processWithFoundationModels(
                text: text, mode: mode,
                contextVocabulary: contextVocabulary, contextAppName: contextAppName,
                contextScenario: contextScenario,
                structureMode: structureMode,
                bulletStyle: bulletStyle,
                isPushToTalk: isPushToTalk,
                enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
            )
        case .yoozLight:
            return await process(
                text: text, mode: mode, replacements: replacements, workloadClass: workloadClass,
                contextVocabulary: contextVocabulary, contextAppName: contextAppName,
                contextScenario: contextScenario,
                structureMode: structureMode,
                bulletStyle: bulletStyle,
                isPushToTalk: isPushToTalk,
                enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
            )
        case .yoozQuality:
            // On <= 16 GB Air after idle/pressure unload (or while Quality 4B is reloading
            // in the background from `prewarm`), never stall this dictation on a 3 GB reload:
            // serve immediately on already-hot `yooz-light-v3` while 4B finishes warming.
            if await !isQualityModelLoaded,
               residencyPolicy.keepLightHotWithQuality
                || qualityUnloadedForGovernor
                || loadStates[.yoozQuality] == .loading {
                if await isCached(.yoozQuality) {
                    if let fallbackPrompt = Self.composeMLXProofreadSystemPrompt(
                        mode: mode,
                        qualityPromptSelected: true,
                        contextBackend: Self.contextBackend(for: mode, usesQualityModel: true),
                        contextVocabulary: contextVocabulary,
                        contextAppName: contextAppName,
                        contextScenario: contextScenario
                    ) {
                        pendingPrewarm[.yoozQuality] = (fallbackPrompt, workloadClass)
                    }
                    triggerBackgroundReloadAndPrewarm(for: .yoozQuality)
                }
                return await process(
                    text: text, mode: mode, replacements: replacements, workloadClass: workloadClass,
                    contextVocabulary: contextVocabulary, contextAppName: contextAppName,
                    contextScenario: contextScenario,
                    structureMode: structureMode,
                    bulletStyle: bulletStyle,
                    isPushToTalk: isPushToTalk,
                    enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
                )
            }

            // Force the quality backend on both routing slots so the
            // user's pick is honored even when no replacements are
            // present (the legacy `process(...)` auto-routing only
            // uses quality when replacements force it).
            do {
                try await loadCoalesced(.yoozQuality)
            } catch {
                // Quality load failed — fall back to the legacy MLX
                // path. The fallback uses the light model and
                // surfaces the load failure as a warning string.
                return await process(
                    text: text, mode: mode, replacements: replacements, workloadClass: workloadClass,
                    contextVocabulary: contextVocabulary, contextAppName: contextAppName,
                    contextScenario: contextScenario,
                    structureMode: structureMode,
                    bulletStyle: bulletStyle,
                    isPushToTalk: isPushToTalk,
                    enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
                )
            }
            guard let quality = backends[.yoozQuality], await quality.isLoaded else {
                return await process(
                    text: text, mode: mode, replacements: replacements, workloadClass: workloadClass,
                    contextVocabulary: contextVocabulary, contextAppName: contextAppName,
                    contextScenario: contextScenario,
                    structureMode: structureMode,
                    bulletStyle: bulletStyle,
                    isPushToTalk: isPushToTalk,
                    enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
                )
            }
            qualityInUseCount += 1
            defer {
                qualityInUseCount -= 1
                touchQualityActivity()
            }
            let proofreadPrompt = Self.composeMLXProofreadSystemPrompt(
                mode: mode,
                qualityPromptSelected: true,
                contextBackend: Self.contextBackend(for: mode, usesQualityModel: true),
                contextVocabulary: contextVocabulary,
                contextAppName: contextAppName,
                contextScenario: contextScenario
            ) ?? TouchUpPrompts.proofread
            let replacementStructs = replacements.map {
                TouchUpProcessor.Replacement(
                    original: $0.original, replacement: $0.replacement
                )
            }
            return await executeMLXTouchUp(MLXTouchUpExecutionRequest(
                text: text,
                replacements: replacementStructs,
                lightModel: quality,
                targetModel: quality,
                reportedModelUsed: .quality,
                proofreadPrompt: proofreadPrompt,
                workloadClass: workloadClass,
                contextScenario: contextScenario,
                structureMode: structureMode,
                bulletStyle: bulletStyle,
                isPushToTalk: isPushToTalk,
                enableLegacySpokenPunctuation: enableLegacySpokenPunctuation,
                fallbackReasonOverride: nil
            ))
        }
    }

    // MARK: - Stage-0/1/2A/3 Structure Pipeline Orchestration

    private struct MLXTouchUpExecutionRequest {
        let text: String
        let replacements: [TouchUpProcessor.Replacement]
        let lightModel: any LLMBackend
        let targetModel: any LLMBackend
        let reportedModelUsed: TouchUpProcessor.ModelUsed
        let proofreadPrompt: String
        let workloadClass: MLXWorkloadClass
        let contextScenario: String?
        let structureMode: String?
        let bulletStyle: String?
        let isPushToTalk: Bool?
        let enableLegacySpokenPunctuation: Bool?
        let fallbackReasonOverride: String?
    }

    private static func resolvedApplyLegacyCommands(
        structureMode: String?,
        enableLegacySpokenPunctuation: Bool?
    ) -> Bool {
        if let explicit = enableLegacySpokenPunctuation {
            return explicit
        }
        let parsed = StructureMode(rawWireValue: structureMode)
        return parsed != .explicit && parsed != .smart
    }

    private func executeMLXTouchUp(
        _ request: MLXTouchUpExecutionRequest
    ) async -> TouchUpProcessor.ProcessResult {
        let text = request.text
        let replacements = request.replacements
        let lightModel = request.lightModel
        let targetModel = request.targetModel
        let reportedModelUsed = request.reportedModelUsed
        let proofreadPrompt = request.proofreadPrompt
        let workloadClass = request.workloadClass
        let contextScenario = request.contextScenario
        let structureMode = request.structureMode
        let bulletStyle = request.bulletStyle
        let isPushToTalk = request.isPushToTalk
        let enableLegacySpokenPunctuation = request.enableLegacySpokenPunctuation
        let fallbackReasonOverride = request.fallbackReasonOverride

        let parsedMode = StructureMode(rawWireValue: structureMode)
        let isStructureOptedIn = (parsedMode == .explicit || parsedMode == .smart)
        let applyLegacyCommands = Self.resolvedApplyLegacyCommands(
            structureMode: structureMode,
            enableLegacySpokenPunctuation: enableLegacySpokenPunctuation
        )

        let targetModelType = await targetModel.modelType
        let registeredAdapters = await targetModel.registeredAdapterIDs
        let touchUpAdapterId: String? = (
            targetModelType == .yoozQuality && registeredAdapters.contains("nava-touchup")
        ) ? "nava-touchup" : nil
        let hasNavaStructure = (
            targetModelType == .yoozQuality && registeredAdapters.contains("nava-structure")
        )

        guard isStructureOptedIn, let activeStructureMode = parsedMode else {
            let singlePass = await TouchUpProcessor.process(
                text: text,
                replacements: replacements,
                lightModel: lightModel,
                qualityModel: targetModel,
                proofreadPrompt: proofreadPrompt,
                workloadClass: workloadClass,
                adapterId: touchUpAdapterId,
                applyLegacyCommands: applyLegacyCommands
            )
            let finalModelUsed: TouchUpProcessor.ModelUsed = (
                reportedModelUsed == .quality && singlePass.modelUsed == .light
            ) ? .quality : singlePass.modelUsed
            let isOffWireMode = (parsedMode == .off)
            return TouchUpProcessor.ProcessResult(
                text: singlePass.text,
                keepDecisions: singlePass.keepDecisions,
                modelUsed: finalModelUsed,
                latencyMs: singlePass.latencyMs,
                fallbackReason: fallbackReasonOverride ?? singlePass.fallbackReason,
                structureKind: isOffWireMode ? StructureKind.prose.rawValue : nil,
                structureItemCount: nil,
                stage1Used: isOffWireMode ? false : nil
            )
        }

        let startTime = CFAbsoluteTimeGetCurrent()
        let resolvedScenario = contextScenario?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() ?? "prose"
        let resolvedBulletStyle = BulletStyle(rawWireValue: bulletStyle)
        let resolvedPushToTalk = isPushToTalk ?? false

        // Frozen L0 whole-sentence spoken punctuation rule (runs on both Light 0.8B
        // and Quality 4B on replacement-free requests whenever legacy regex commands
        // are disabled and mode != .off).
        let workingText: String = (replacements.isEmpty && !applyLegacyCommands)
            ? StandaloneSpokenPunctuation.apply(to: text, scenario: resolvedScenario)
            : text

        var verifiedPlan: StructuredUtterancePlan?
        var stage1Used = false

        // Gate Stage-0 / Stage-1 strictly on replacement-free requests and when
        // legacy regex spoken punctuation is disabled (applyLegacyCommands == false).
        if replacements.isEmpty && !applyLegacyCommands {
            let decision = Stage0StructureGate.decide(
                text: workingText,
                scenario: resolvedScenario,
                mode: activeStructureMode,
                isPushToTalk: resolvedPushToTalk,
                hasNavaStructure: hasNavaStructure
            )

            switch decision {
            case .skip:
                verifiedPlan = nil
            case .explicitSplit(let splitPlan):
                if StructureLosslessGuard.verify(raw: workingText, plan: splitPlan) {
                    verifiedPlan = splitPlan
                } else {
                    verifiedPlan = nil
                }
            case .runStage1Model:
                if hasNavaStructure {
                    let stage1UserPrompt = YoozPrompts.navaStructureUserMessage(
                        scenario: resolvedScenario,
                        transcript: workingText
                    )
                    do {
                        let rawStage1 = try await generateStage1WithTimeout(
                            backend: targetModel,
                            prompt: stage1UserPrompt,
                            workloadClass: workloadClass,
                            timeoutSeconds: EngineConfig.stage1StructureTimeoutSeconds()
                        )
                        if let parsedPlan = StructurePipeline.parseStructuredPlan(rawStage1) {
                            stage1Used = true
                            if parsedPlan.kind != .prose,
                               StructureLosslessGuard.verify(raw: workingText, plan: parsedPlan) {
                                verifiedPlan = parsedPlan
                            } else {
                                verifiedPlan = nil
                            }
                        } else {
                            logger.debug("Stage-1 returned unparsable output; failing open to prose")
                            verifiedPlan = nil
                            stage1Used = false
                        }
                    } catch is CancellationError {
                        logger.debug("Stage-1 structure generation cancelled; failing open to skip")
                        verifiedPlan = nil
                        stage1Used = false
                    } catch {
                        logger.debug("Stage-1 structure generation fell back to skip: \(error.localizedDescription)")
                        verifiedPlan = nil
                        stage1Used = false
                    }
                } else {
                    verifiedPlan = nil
                }
            }
        }

        if Task.isCancelled {
            let latencyMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000
            return TouchUpProcessor.ProcessResult(
                text: text,
                keepDecisions: [],
                modelUsed: .fallbackRegex,
                latencyMs: latencyMs,
                fallbackReason: "Generation cancelled",
                structureKind: StructureKind.prose.rawValue,
                structureItemCount: nil,
                stage1Used: stage1Used
            )
        }

        if let plan = verifiedPlan, plan.kind != .prose, replacements.isEmpty {
            do {
                let polishedLead: String?
                if let lead = plan.lead {
                    polishedLead = try await polishStructureSegment(
                        lead,
                        backend: targetModel,
                        proofreadPrompt: proofreadPrompt,
                        workloadClass: workloadClass,
                        adapterId: touchUpAdapterId
                    )
                } else {
                    polishedLead = nil
                }

                var polishedItems: [String] = []
                polishedItems.reserveCapacity(plan.items.count)
                for item in plan.items {
                    let polished = try await polishStructureSegment(
                        item,
                        backend: targetModel,
                        proofreadPrompt: proofreadPrompt,
                        workloadClass: workloadClass,
                        adapterId: touchUpAdapterId
                    )
                    polishedItems.append(polished)
                }

                let polishedTail: String?
                if let tail = plan.tail {
                    polishedTail = try await polishStructureSegment(
                        tail,
                        backend: targetModel,
                        proofreadPrompt: proofreadPrompt,
                        workloadClass: workloadClass,
                        adapterId: touchUpAdapterId
                    )
                } else {
                    polishedTail = nil
                }

                let rendered = StructuredFormatRenderer.render(
                    plan: plan,
                    polishedLead: polishedLead,
                    polishedItems: polishedItems,
                    polishedTail: polishedTail,
                    scenario: resolvedScenario,
                    bulletStyle: resolvedBulletStyle
                )
                let renderedItemCount = polishedItems
                    .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                    .filter { !$0.isEmpty }
                    .count
                let latencyMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000
                return TouchUpProcessor.ProcessResult(
                    text: rendered,
                    keepDecisions: [],
                    modelUsed: reportedModelUsed,
                    latencyMs: latencyMs,
                    fallbackReason: fallbackReasonOverride,
                    structureKind: plan.kind.rawValue,
                    structureItemCount: renderedItemCount > 0 ? renderedItemCount : nil,
                    stage1Used: stage1Used
                )
            } catch is CancellationError {
                let latencyMs = (CFAbsoluteTimeGetCurrent() - startTime) * 1000
                return TouchUpProcessor.ProcessResult(
                    text: text,
                    keepDecisions: [],
                    modelUsed: .fallbackRegex,
                    latencyMs: latencyMs,
                    fallbackReason: "Generation cancelled",
                    structureKind: StructureKind.prose.rawValue,
                    structureItemCount: nil,
                    stage1Used: stage1Used
                )
            } catch {
                logger.warning("Stage-2A per-item loop failed, falling back to single-pass: \(error.localizedDescription)")
            }
        }

        // Plain prose, `.skip`, or fail-open fallback: run exact single-pass Touch-Up path.
        let singlePass = await TouchUpProcessor.process(
            text: workingText,
            replacements: replacements,
            lightModel: lightModel,
            qualityModel: targetModel,
            proofreadPrompt: proofreadPrompt,
            workloadClass: workloadClass,
            adapterId: touchUpAdapterId,
            applyLegacyCommands: applyLegacyCommands
        )
        let finalModelUsed: TouchUpProcessor.ModelUsed = (
            reportedModelUsed == .quality && singlePass.modelUsed == .light
        ) ? .quality : singlePass.modelUsed
        return TouchUpProcessor.ProcessResult(
            text: singlePass.text,
            keepDecisions: singlePass.keepDecisions,
            modelUsed: finalModelUsed,
            latencyMs: singlePass.latencyMs,
            fallbackReason: fallbackReasonOverride ?? singlePass.fallbackReason,
            structureKind: StructureKind.prose.rawValue,
            structureItemCount: nil,
            stage1Used: stage1Used
        )
    }

    private func polishStructureSegment(
        _ segment: String,
        backend: any LLMBackend,
        proofreadPrompt: String,
        workloadClass: MLXWorkloadClass,
        adapterId: String?
    ) async throws -> String {
        let rawResponse = try await backend.generate(
            prompt: segment,
            systemPrompt: proofreadPrompt,
            workloadClass: workloadClass,
            postProcess: true,
            adapterId: adapterId
        )
        let parsed = parseProofreadResponse(rawResponse, fallback: segment).text
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return parsed.isEmpty ? segment : parsed
    }

    private func generateStage1WithTimeout(
        backend: any LLMBackend,
        prompt: String,
        workloadClass: MLXWorkloadClass,
        timeoutSeconds: Double
    ) async throws -> String {
        try await withThrowingTaskGroup(of: String.self) { group in
            group.addTask {
                try await backend.generate(
                    prompt: prompt,
                    systemPrompt: YoozPrompts.navaStructure,
                    workloadClass: workloadClass,
                    postProcess: false,
                    adapterId: "nava-structure"
                )
            }
            group.addTask {
                let nanos = UInt64(max(0.01, timeoutSeconds) * 1_000_000_000)
                try await Task.sleep(nanoseconds: nanos)
                throw LLMError.generationFailed("Stage-1 structure timeout after \(timeoutSeconds)s")
            }
            guard let first = try await group.next() else {
                throw LLMError.generationFailed("Stage-1 structure returned no result")
            }
            group.cancelAll()
            return first
        }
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
}

// MARK: - LLM Model Info

/// Information about a model's status (renamed from ModelInfo to avoid collision with APITypes.ModelInfo)
public struct LLMModelInfo: Sendable {
    public let type: LLMModelType
    public let isLoaded: Bool
    public let isCached: Bool

    public init(type: LLMModelType, isLoaded: Bool, isCached: Bool) {
        self.type = type
        self.isLoaded = isLoaded
        self.isCached = isCached
    }
}
