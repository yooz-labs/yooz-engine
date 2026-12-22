// Copyright 2026 Yooz Labs. All rights reserved.

import Combine
import EngineCore
import Foundation
import MLX
// Under SPM, Qwen3ASR is its own module (canImport true, import needed). Under
// xcodegen its sources compile into STTModule (canImport false, already in
// scope). The conditional handles both builds (epic #192).
#if canImport(Qwen3ASR)
    import Qwen3ASR
#endif

/// Result from streaming transcription
public struct ParakeetResult: Equatable, Sendable {
    /// Full text (finalized + draft)
    public let text: String
    /// Confirmed text that won't change
    public let finalized: String
    /// Tentative text that may change with more audio
    public let draft: String

    public var isEmpty: Bool {
        text.trimmingCharacters(in: .whitespaces).isEmpty
    }

    public static let empty = ParakeetResult(text: "", finalized: "", draft: "")

    public init(text: String, finalized: String, draft: String) {
        self.text = text
        self.finalized = finalized
        self.draft = draft
    }
}

/// Native Swift STT Engine with multi-language support
/// Supports Parakeet TDT (English/European), FastConformer (Arabic/Persian/Hebrew), and CJK models
/// Drop-in replacement for ParakeetMLXManager (Python bridge)
public final class YoozSTTEngine: ObservableObject, @unchecked Sendable {

    // MARK: - Singleton

    public static let shared = YoozSTTEngine()

    // MARK: - Published Properties

    @Published public internal(set) var isReady = false
    @Published public private(set) var isStreaming = false
    @Published public internal(set) var lastError: String?
    @Published public internal(set) var currentLanguage: STTLanguage = .english

    /// Fraction-completed [0.0, 1.0] for an in-progress HF model
    /// download. Resets to 0 on `start(language:)` and on failure;
    /// reaches 1.0 on successful load. UI clients poll via the
    /// `progress` field of `/v1/stt/status`.
    ///
    /// For backends whose download is owned by an actor outside
    /// `YoozSTTEngine` (qwen3ASRPreview routes its fetch through
    /// `Qwen3ASRModelFetcher` from the `/v1/stt/load` handler), the
    /// API server calls `setDownloadProgress(_:)` as it drains the
    /// fetcher's progress stream so `/v1/stt/status` can surface a
    /// non-nil fraction for the whisper banner (engine#144).
    @Published public private(set) var downloadProgress: Double = 0

    /// Active STT backend. Default is `.parakeet`; switchable via
    /// `setBackend(_:)` (HTTP `POST /v1/stt/engine`) or the
    /// `YOOZ_STT_BACKEND` env var honored by `EngineConfig`.
    @Published public private(set) var currentBackend: STTBackendID = .parakeet

    /// Lifecycle state for the in-flight load (engine#125). Drives
    /// the `state` field on `/v1/stt/status`. Transitions:
    ///   .idle → .loading (enqueueLoad starts)
    ///   .loading → .ready (load succeeded)
    ///   .loading → .failed (load threw)
    ///   .loading → .idle (cancellation)
    ///   .failed | .ready → .loading (next enqueueLoad)
    ///   any → .idle (stop())
    @Published public private(set) var loadState: LoadState = .idle

    /// Human-readable error from the last failed load. Cleared on
    /// the next `enqueueLoad` (which transitions to .loading) and on
    /// `stop()`. Surfaced via `/v1/stt/status.lastError` when
    /// `state == .failed`.
    @Published public private(set) var lastLoadError: String?

    // MARK: - Private Properties

    /// Published under `lock` so each decode retains its weights and their
    /// identity together, independently of later loads and picker selection.
    struct LoadedModel {
        let id: UUID
        let model: ParakeetModel
        let language: STTLanguage
        let backend: STTBackendID
        let modelDirectory: URL?
        let encoderBackendPolicy: ParakeetEncoderBackend
        let coreMLEncoder: (any ParakeetCoreMLEncoding)?

        init(
            id: UUID = UUID(),
            model: ParakeetModel,
            language: STTLanguage,
            modelDirectory: URL? = nil,
            encoderBackendPolicy: ParakeetEncoderBackend = .auto,
            coreMLEncoder: (any ParakeetCoreMLEncoding)? = nil
        ) {
            self.id = id
            self.model = model
            self.language = language
            self.backend = language.modelFamily == .fastConformer ? .fastConformer : .parakeet
            self.modelDirectory = modelDirectory
            self.encoderBackendPolicy = encoderBackendPolicy
            self.coreMLEncoder = coreMLEncoder
        }

        func withCoreMLEncoder(_ encoder: (any ParakeetCoreMLEncoding)?) -> LoadedModel {
            LoadedModel(
                id: id,
                model: model,
                language: language,
                modelDirectory: modelDirectory,
                encoderBackendPolicy: encoderBackendPolicy,
                coreMLEncoder: encoder
            )
        }

        func withLanguage(_ newLanguage: STTLanguage) -> LoadedModel {
            LoadedModel(
                id: id,
                model: model,
                language: newLanguage,
                modelDirectory: modelDirectory,
                encoderBackendPolicy: encoderBackendPolicy,
                coreMLEncoder: coreMLEncoder
            )
        }
    }

    var loadedModel: LoadedModel?
    /// Background Core ML `.mlmodelc` load + silent `504`-frame (`5s`) ANE warmup task.
    /// Guarded by `lock`; independent of `warmupTask` so incoming batch calls never
    /// stall waiting for ~23.5s cold ANE specialization while MLX `Conformer` is ready.
    var coreMLWarmupTask: Task<Void, Never>?
    /// In-flight (or most-recently-started) warmup, if any. Guarded by
    /// `lock` like `loadedModel` / `coreMLWarmupTask`.
    var warmupTask: Task<Void, Never>?

    func modelSnapshot() -> LoadedModel? {
        lock.lock()
        defer { lock.unlock() }
        return loadedModel
    }

    private let sampleRate: Int = 16000

    /// In-flight load handle (engine#125). When non-nil, indicates a
    /// load Task is running; a subsequent `enqueueLoad(language:loadKey:)`
    /// for the same effective key returns this same handle so concurrent
    /// callers share one underlying load (idempotent dedup). Mutated
    /// only on MainActor.
    private var inFlightLoadTask: Task<Void, Error>?
    private var inFlightLoadKey: String?

    /// Monotonic generation + active gate for HF download progress updates
    /// (mutated on MainActor/main thread) so late progress tasks cannot
    /// resurrect `downloadProgress` after a reset, cancel, stop, or error.
    private var activeDownloadGeneration: UInt64 = 0
    private var isDownloadActive = false

    /// Lock for thread safety
    let lock = NSLock()

    // MARK: - Initialization

    private init() {
        // Honor the env-driven default at construction time.
        self.currentBackend = EngineConfig.sttBackend
    }

    // MARK: - Backend Selection

    /// Switch the active STT backend. Unloads any model held by the
    /// previous backend so the next `start(language:)` /
    /// `batchTranscribe(...)` call starts cleanly.
    ///
    /// This call is light-weight: it does NOT trigger a model fetch
    /// or pipeline load. Heavy work happens lazily on the next
    /// transcribe call, matching the existing Parakeet flow.
    public func setBackend(_ backend: STTBackendID) async {
        guard backend != currentBackend else { return }
        NSLog(
            "YoozSTTEngine: switching backend %@ -> %@",
            currentBackend.rawValue, backend.rawValue
        )

        // Drop Parakeet/FastConformer state. `stop()` releases the `.stt`
        // residency itself when Parakeet/FastConformer MLX state was loaded.
        stop()

        // Drop Qwen3 state if it was loaded, then release its `.stt` residency
        // AFTER the weights are freed so the budget trim / flush reclaims them
        // in the right order. `Qwen3ASRBackend` is a separate SPM target with no
        // EngineCore dependency, so it cannot call `MLXResidency` itself.
        // `unload()` reports whether it actually dropped a pipeline in a single
        // actor hop, so a concurrent load cannot slip between an `isLoaded`
        // check and the unload and leak a registration. Parakeet and Qwen3 are
        // mutually exclusive (one STT model resident), so at most one of this
        // and `stop()` above unregisters `.stt`.
        let qwen3WasUnloaded = await Qwen3ASRBackend.shared.unload()
        if qwen3WasUnloaded {
            applyMLXResidency(MLXResidency.shared.unregister(.stt))
        }

        await MainActor.run {
            self.currentBackend = backend
            self.isReady = false
        }
    }

    /// Whether the currently-selected backend has a model loaded and
    /// ready to transcribe. Differs from `isReady` only for the Qwen3
    /// backend, which keeps its load state inside the actor.
    public func isCurrentBackendLoaded() async -> Bool {
        switch currentBackend {
        case .parakeet, .fastConformer, .appleSTT:
            return isRunning
        case .qwen3ASRPreview:
            return await Qwen3ASRBackend.shared.isLoaded
        }
    }

    // MARK: - Model Management

    /// Load the model for a specific language.
    /// - Parameters:
    ///   - language: The target language (defaults to English).
    ///   - allowFetch: When `true` (default), the engine pulls the
    ///     model from Hugging Face if no local snapshot is staged
    ///     under `EngineConfig.modelsDirectory` or the bundle. When
    ///     `false`, the load fails with `modelNotFound` rather than
    ///     hitting the network. Mirrors the wire shape `/v1/stt/load`
    ///     already exposes for the Qwen3 backend.
    /// - Throws: `YoozSTTError` if model loading fails.
    public func start(
        language: STTLanguage = .english,
        allowFetch: Bool = true
    ) async throws {
        NSLog("YoozSTTEngine: start(language: %@) called", language.rawValue)

        // Backend-specific dispatch: the Qwen3 backend lives entirely
        // inside its actor and does not publish a Parakeet/FastConformer snapshot.
        if currentBackend == .qwen3ASRPreview {
            try await startQwen3Backend(language: language)
            return
        }

        try await loadParakeetModel(language: language, allowFetch: allowFetch)
    }

    /// Load the Parakeet/FastConformer model for `language` without
    /// touching `currentBackend`. Used by the auto-fallback adapter so
    /// the hook can run a single Parakeet transcription without
    /// permanently flipping the engine's backend selection — the
    /// user's preview pick is honored at next process start (or after
    /// a manual `POST /v1/stt/engine`).
    public func loadParakeetModel(
        language: STTLanguage,
        allowFetch: Bool = true
    ) async throws {
        let loadedLanguage = modelSnapshot()?.language
        if loadedLanguage == language {
            NSLog("YoozSTTEngine: Already started with language %@", language.rawValue)
            return
        }

        // Keep the hosting process alive for the whole download+load
        // (engine#286) — same launchd idle-exit hazard as
        // MLXLLMBackend.load(): a detached STT download in the nested-XPC
        // service dies with the process once the consumer's event stream
        // closes. Ended in the defer on every exit path.
        let keepAlive = ProcessInfo.processInfo.beginActivity(
            options: [.automaticTerminationDisabled, .suddenTerminationDisabled],
            reason: "STT model download/load: \(language.rawValue)"
        )
        defer { ProcessInfo.processInfo.endActivity(keepAlive) }

        if let loadedLanguage {
            NSLog("YoozSTTEngine: Switching language from %@ to %@", loadedLanguage.rawValue, language.rawValue)
            stop()
        }

        NSLog("YoozSTTEngine: Loading model for %@...", language.displayName)

        // Register STT as a resident MLX category and size MLX's global buffer
        // cache to the sum across resident categories, BEFORE allocating
        // weights below (so the cap bounds the load). Replaces the prior
        // unilateral 512 MB cap, which a coexisting LLM had to share. The
        // matching `unregister(.stt)` runs in `stop()` (success path) or the
        // catch blocks below (load failure). See `EngineCore.MLXResidency`.
        applyMLXResidency(MLXResidency.shared.register(.stt))

        // Claim a monotonic generation token for this load so a superseded
        // unwinding load can never clobber a newer load's progress state.
        let loadGen = await MainActor.run { () -> UInt64 in
            self.activeDownloadGeneration &+= 1
            self.isDownloadActive = false
            self.downloadProgress = 0
            return self.activeDownloadGeneration
        }

        do {
            // Check if language is implemented before we touch the model
            // cache — no point downloading 700 MB to find out we can't use
            // it yet.
            guard language.isImplemented else {
                throw YoozSTTError.languageNotSupported(language)
            }

            // Resolve (or download on first run) the HF snapshot for
            // this language. Cached snapshots stay in
            // ~/.cache/huggingface/hub per HubClient defaults; missing
            // snapshots download on the first call when allowFetch is
            // true. Any failure surfaces as YoozSTTError.modelLoadFailed
            // below.
            let modelDir = try await getModelDirectory(
                for: language,
                allowFetch: allowFetch,
                generation: loadGen
            )
            NSLog("YoozSTTEngine: Got model directory: %@", modelDir.path)

            // The download (if any) is done; the snapshot is on disk. Reset the
            // progress fraction so the synchronous weight materialization below
            // reads as "Loading model…" (progress nil + state .loading) on
            // /v1/stt/status rather than a frozen "Downloading 100%". Without
            // this, `downloadProgress` holds the last HF callback value (~1.0)
            // for the entire `fromDirectory` window, which is exactly the
            // "stuck at 100%" the consumer banner showed.
            await MainActor.run {
                if self.activeDownloadGeneration == loadGen {
                    self.activeDownloadGeneration &+= 1
                    self.isDownloadActive = false
                    self.downloadProgress = 0
                }
            }

            NSLog("YoozSTTEngine: Calling ParakeetModel.fromDirectory...")
            let model = try ParakeetModel.fromDirectory(modelDir, dtype: .bfloat16)

            let encoderPolicy = EngineConfig.parakeetEncoderBackend
            let snapshotID = UUID()
            var immediateCoreMLEncoder: (any ParakeetCoreMLEncoding)?
            var shouldKickOffBackgroundCoreML = false

            if language.modelFamily == .parakeetTDT {
                switch encoderPolicy {
                case .mlx:
                    NSLog("YoozSTTEngine: Parakeet encoder backend=mlx (mlx_gpu)")
                case .coreml:
                    // Explicit `.coreml` loads and warms the Core ML encoder synchronously
                    // inside `start()` (cold `.mlmodelc` load + ANE specialization can take
                    // ~35s on first launch, within `EngineConfig.modelLoadDeadlineSeconds`)
                    // and fails load if absent or incompatible (`dModel` mismatch).
                    let encoder = try CoreMLParakeetEncoder.loadIfAvailable(
                        modelDirectory: modelDir,
                        featureDimension: model.config.preprocessor.features,
                        backend: .coreml
                    )
                    guard let encoder else {
                        throw CoreMLParakeetEncoderError.modelNotFound(searchedPaths: [modelDir.path])
                    }
                    try Self.warmupAndValidateCoreMLEncoder(
                        encoder,
                        expectedDModel: model.config.encoder.dModel
                    )
                    model.prepareCPUDecoder()
                    immediateCoreMLEncoder = encoder
                    NSLog("YoozSTTEngine: Parakeet Core ML ANE encoder ready (coreml_ane)")
                case .auto:
                    let resolution = CoreMLParakeetEncoder.resolveArtifact(
                        modelDirectory: modelDir,
                        backend: .auto
                    )
                    switch resolution {
                    case .compiled, .package:
                        shouldKickOffBackgroundCoreML = true
                    case .missing(let searched):
                        NSLog(
                            "YoozSTTEngine: ParakeetEncoder.mlmodelc absent (searched %@); "
                                + "using MLX Conformer (mlx_gpu)",
                            searched.joined(separator: ", ")
                        )
                    case .useMLX:
                        break
                    }
                }
            }

            let newSnapshot = LoadedModel(
                id: snapshotID,
                model: model,
                language: language,
                modelDirectory: modelDir,
                encoderBackendPolicy: encoderPolicy,
                coreMLEncoder: immediateCoreMLEncoder
            )

            lock.withLock {
                loadedModel = newSnapshot
            }

            if shouldKickOffBackgroundCoreML {
                startBackgroundCoreMLWarmup(
                    forModelID: snapshotID,
                    model: model
                ) {
                    try CoreMLParakeetEncoder.loadIfAvailable(
                        modelDirectory: modelDir,
                        featureDimension: model.config.preprocessor.features,
                        backend: .auto
                    )
                }
            }

            await MainActor.run {
                self.isReady = true
                self.currentLanguage = language
                self.downloadProgress = 1
            }

            NSLog("YoozSTTEngine: Model loaded successfully for %@!", language.displayName)
        } catch is CancellationError {
            // Task cancellation is not a failure — the user / caller
            // requested it. Surface it cleanly so awaiting tasks see
            // the cooperative cancellation contract; do not record
            // `lastError` so the menu-bar UI doesn't render a red
            // banner for a deliberate stop.
            // Roll back the residency registered above: no model became
            // resident, so balance the `register(.stt)` to keep the
            // resident-category set (and the flush-when-empty signal) accurate.
            applyMLXResidency(MLXResidency.shared.unregister(.stt))
            await MainActor.run {
                if self.activeDownloadGeneration == loadGen {
                    self.activeDownloadGeneration &+= 1
                    self.isDownloadActive = false
                    self.downloadProgress = 0
                }
            }
            throw CancellationError()
        } catch {
            // Reset progress so a polling client doesn't see a
            // stalled mid-download fraction after a failed load.
            // Roll back the residency registered above: the load failed, so no
            // model is resident — balance the `register(.stt)` to keep the
            // resident set (and the flush-when-empty signal) accurate.
            applyMLXResidency(MLXResidency.shared.unregister(.stt))
            let message = error.localizedDescription
            NSLog("YoozSTTEngine: ERROR - %@", message)
            await MainActor.run {
                if self.activeDownloadGeneration == loadGen {
                    self.activeDownloadGeneration &+= 1
                    self.isDownloadActive = false
                    self.lastError = message
                    self.downloadProgress = 0
                }
            }
            throw error
        }
    }

    /// Get list of available (implemented) languages
    public var availableLanguages: [STTLanguage] {
        STTLanguage.implemented
    }

    /// External setter used by backends whose download is owned by an
    /// actor outside this class (today: qwen3ASRPreview, fetched by
    /// `Qwen3ASRModelFetcher` and driven from the `/v1/stt/load`
    /// route). Clamps to `[0, 1]` so a stale or malformed event can't
    /// push the published value out of range. The route handler calls
    /// this as it drains the fetcher's progress stream; the value
    /// then surfaces via `/v1/stt/status.progress` for the consumer
    /// banner (engine#144).
    public func setDownloadProgress(_ fraction: Double) async {
        let clamped = min(max(fraction, 0), 1)
        await MainActor.run { self.downloadProgress = clamped }
    }

    // MARK: - Async load (engine#125)

    /// Canonical checkpoint-scoped dedup key for Qwen3-ASR loads.
    ///
    /// Qwen3-ASR is a single multilingual checkpoint shared across all of its
    /// supported languages (the requested language is only a per-transcription
    /// prompt hint), so concurrent loads and batches targeting the same
    /// checkpoint directory share one in-flight load regardless of language.
    /// Switching checkpoint directories produces a distinct key so a new
    /// checkpoint still supersedes an older in-flight load.
    public static func qwen3CheckpointLoadKey(
        for modelDir: URL = Qwen3ASRModelFetcher.defaultModelDir
    ) -> String {
        "qwen3:\(modelDir.standardizedFileURL.path)"
    }

    @MainActor
    private func defaultLoadKey(for language: STTLanguage) -> String {
        if currentBackend == .qwen3ASRPreview {
            return Self.qwen3CheckpointLoadKey()
        }
        return language.rawValue
    }

    /// Enqueue a load on a background Task, return a handle the
    /// caller can either await (`?wait=true`) or drop (HTTP 202
    /// fire-and-forget). Idempotent: a second call with the same
    /// effective load key while a load is in flight returns the
    /// existing handle so concurrent callers share one underlying
    /// load. A call with a different load key while loading cancels
    /// the previous Task and starts a fresh one (last-write-wins so
    /// the picker's most recent selection always drives behavior).
    ///
    /// When `loadKey` is `nil`, Parakeet/FastConformer key by
    /// `language.rawValue` (distinct per-language weights) while
    /// `.qwen3ASRPreview` keys by `qwen3CheckpointLoadKey()` (one
    /// multilingual checkpoint shared across languages).
    ///
    /// `body` is the work the Task performs — typically a closure
    /// that wraps `start(language:allowFetch:)` plus any backend-
    /// specific prep (e.g. `Qwen3ASRModelFetcher.download`). The
    /// engine takes ownership of the Task and manages state
    /// transitions on the @Published `loadState` / `lastLoadError`
    /// properties so `/v1/stt/status` consumers see them
    /// immediately.
    ///
    /// Cancellation: caller-side `Task.cancel()` propagates through
    /// `body` cooperatively; the cancelled state transitions to
    /// `.idle` (not `.failed`) so a UI driving on this state can
    /// distinguish user-initiated cancel from a real failure.
    @MainActor
    @discardableResult
    public func enqueueLoad(
        language: STTLanguage,
        loadKey: String? = nil,
        body: @Sendable @escaping () async throws -> Void
    ) -> Task<Void, Error> {
        let effectiveKey = loadKey ?? defaultLoadKey(for: language)

        // Idempotent dedup: same effective key, same in-flight Task.
        if loadState == .loading,
           inFlightLoadKey == effectiveKey,
           let existing = inFlightLoadTask {
            return existing
        }

        // Different load key while loading → cancel the prior load
        // before starting the new one. The cancelled Task throws
        // CancellationError to any awaiters; the catch path below
        // settles state back to .idle, but only if the old task is
        // still the registered in-flight one (identity guard in
        // settleLoad). Without that guard, the old task's settle
        // would clobber the new task's `.loading` state.
        if loadState == .loading {
            inFlightLoadTask?.cancel()
        }

        loadState = .loading
        inFlightLoadKey = effectiveKey
        lastLoadError = nil

        // Capture the task handle so the settle hop can compare
        // identity (not just state). `self` is a singleton — never
        // collected — so we drop the weak capture pattern; a [weak
        // self] return-on-nil would silently strand state at
        // `.loading` if the singleton ever went away mid-load.
        var taskHandle: Task<Void, Error>?
        let task = Task<Void, Error> {
            do {
                try await body()
                await MainActor.run {
                    self.settleLoad(state: .ready, error: nil, owner: taskHandle)
                }
            } catch is CancellationError {
                await MainActor.run {
                    self.settleLoad(state: .idle, error: nil, owner: taskHandle)
                }
                throw CancellationError()
            } catch {
                let message = error.localizedDescription
                await MainActor.run {
                    self.settleLoad(state: .failed, error: message, owner: taskHandle)
                }
                throw error
            }
        }
        taskHandle = task

        inFlightLoadTask = task
        return task
    }

    /// Mirror of `TouchUpEngine.markLoadSettled` — no-op when the
    /// settling Task is no longer the registered in-flight one.
    /// Covers the language-switch race (old task's cancellation
    /// hop arriving after the new task is already registered) and
    /// the stop()-races-success-arm race (the success hop arriving
    /// after stop() cleared inFlightLoadTask).
    @MainActor
    private func settleLoad(
        state: LoadState,
        error: String?,
        owner: Task<Void, Error>?
    ) {
        guard let owner, inFlightLoadTask == owner else {
            return
        }
        loadState = state
        lastLoadError = error
        inFlightLoadTask = nil
        inFlightLoadKey = nil
        // Reset downloadProgress on terminal-not-loaded states so a
        // stalled mid-download fraction does not linger in
        // /v1/stt/status after a failed or cancelled load (the
        // route's `running ? nil : ...` filter only covers the
        // loaded case). On `.ready`, downloadProgress stays at its
        // final value — the filter collapses it to nil since
        // isRunning is now true.
        if state == .idle || state == .failed {
            activeDownloadGeneration &+= 1
            isDownloadActive = false
            downloadProgress = 0
        }
    }

    /// Apply an `MLXResidency` directive to the process-global MLX cache knobs.
    /// The single place in this file that mutates `MLX.Memory`. Call OUTSIDE
    /// `lock`: `clearCache()` can block on a GPU drain and must not be held
    /// under the engine lock (mirrors the prior `stop()` / `stopStream()`
    /// ordering, which cleared after unlocking).
    func applyMLXResidency(_ directive: MLXResidencyDirective) {
        Memory.cacheLimit = directive.cacheLimitBytes
        if directive.flush {
            Memory.clearCache()
        }
    }

    /// Unload the model and free resources
    public func stop() {
        lock.lock()

        // Only reclaim if there was actually MLX state to free. `clearCache()`
        // loads the Metal backend; guarding on prior state keeps a no-op
        // `stop()` (e.g. a backend switch before any model loaded) from
        // faulting where `default.metallib` is absent (plain `swift test`),
        // while still reclaiming after a real teardown. The clear itself runs
        // after the lock is released (below).
        let hadMLXState = loadedModel != nil

        loadedModel = nil
        let coreMLWarmup = coreMLWarmupTask
        coreMLWarmupTask = nil

        // Snapshot the in-flight load handle under the lock so the
        // cancel happens off the MainActor hop below. The Task's
        // CancellationError catch transitions loadState back to
        // .idle via its own MainActor.run, which is independent of
        // the state reset we do here.
        //
        // Reset downloadProgress alongside loadState so a stopped
        // (but not yet restarted) engine doesn't keep reporting
        // `progress: 1.0` to /v1/stt/status — the route's
        // `loaded ? nil : ...` filter (engine#145) only covers the
        // loaded case; this closes the stop()-then-poll window
        // that would otherwise surface "Downloading... 100%".
        let inFlight = inFlightLoadTask

        // Update state synchronously for immediate effect
        if Thread.isMainThread {
            self.isReady = false
            self.isStreaming = false
            self.activeDownloadGeneration &+= 1
            self.isDownloadActive = false
            self.downloadProgress = 0
            self.loadState = .idle
            self.lastLoadError = nil
            self.inFlightLoadTask = nil
            self.inFlightLoadKey = nil
        } else {
            DispatchQueue.main.sync {
                self.isReady = false
                self.isStreaming = false
                self.activeDownloadGeneration &+= 1
                self.isDownloadActive = false
                self.downloadProgress = 0
                self.loadState = .idle
                self.lastLoadError = nil
                self.inFlightLoadTask = nil
                self.inFlightLoadKey = nil
            }
        }

        lock.unlock()

        // Release STT residency now that the dropped model's weights are freed,
        // AFTER releasing the lock. Trims the global cache budget to the
        // categories still resident and returns this model's buffers to the OS
        // — but flushes the Metal cache only when no MLX category is left
        // resident, so a backend switch while the LLM is loaded no longer
        // evicts the LLM's warm buffers (the cross-category stomp this epic
        // fixes). Run post-unlock: `clearCache()` can block on a GPU drain, and
        // holding the engine lock across it would stall any concurrent caller
        // waiting on `lock.lock()`.
        if hadMLXState {
            applyMLXResidency(MLXResidency.shared.unregister(.stt))
        }

        // Cancel after clearing the state pointer so the Task's
        // cancellation catch path can't race back through the
        // engine and re-set inFlightLoadTask to nil (already done).
        coreMLWarmup?.cancel()
        inFlight?.cancel()

        print("YoozSTTEngine: Stopped")
    }

    // MARK: - Status

    public var isRunning: Bool {
        modelSnapshot() != nil
    }

    /// Active Parakeet/Conformer encoder backend label surfaced via `STTStatus.encoderBackend`:
    /// - `"coreml_ane"` when `CoreMLParakeetEncoder` is active for `.parakeet`.
    /// - `"mlx_gpu"` when MLX `Conformer` is active (`.parakeet` without active Core ML or `.fastConformer`).
    /// - `nil` when unloaded or on non-Conformer backends (`.appleSTT`, `.qwen3ASRPreview`).
    public var activeEncoderBackendLabel: String? {
        guard currentBackend == .parakeet || currentBackend == .fastConformer else {
            return nil
        }
        guard let snapshot = modelSnapshot() else {
            return nil
        }
        if snapshot.backend == .parakeet, snapshot.coreMLEncoder != nil {
            return "coreml_ane"
        }
        return "mlx_gpu"
    }

    enum TranscriptionLogEvent {
        case batchComplete(AudioMode)
    }

    static func transcriptionLog(_ event: TranscriptionLogEvent, result: ParakeetResult) -> String {
        let label: String
        switch event {
        case .batchComplete(let mode): label = "Batch transcription complete (\(mode.rawValue))"
        }
        return "YoozSTTEngine: \(label) chars=\(result.text.count) "
            + "finalizedChars=\(result.finalized.count) draftChars=\(result.draft.count)"
    }

    // MARK: - Private Methods

    /// Resolve the on-disk directory for the active STT model.
    ///
    /// Step 1-3: probe the EngineConfig models directory + the app
    /// bundle's Resources/Models/ (developer setups that pre-populated
    /// weights). Step 4 falls through to the HuggingFace HubClient
    /// snapshot path. `allowFetch == false` forces offline-only — a
    /// cold cache surfaces as `HubCacheError.cachedPathResolutionFailed`,
    /// which `APIServer.mapSTTLoadError` demuxes into the
    /// `model_not_cached` wire code.
    func getModelDirectory(
        for language: STTLanguage,
        allowFetch: Bool,
        generation: UInt64? = nil
    ) async throws -> URL {
        NSLog(
            "YoozSTTEngine: getModelDirectory(for: %@, allowFetch: %@)",
            language.rawValue, allowFetch ? "true" : "false"
        )

        // Step 1-3: probe legacy on-disk locations. `config.json` is
        // the readiness sentinel; a partial drop falls through to the
        // HF cache lookup below.
        let engineModelsDir = EngineConfig.modelsDirectory
        if FileManager.default.fileExists(
            atPath: engineModelsDir.appendingPathComponent("config.json").path
        ) {
            return engineModelsDir
        }

        if let resourcePath = Bundle.main.resourcePath {
            let resourceDir = URL(fileURLWithPath: resourcePath)
            for candidate in [
                resourceDir.appendingPathComponent("Models"),
                resourceDir
            ] where FileManager.default.fileExists(
                atPath: candidate.appendingPathComponent("config.json").path
            ) {
                return candidate
            }
        }

        // Step 4: HF cache. `localFilesOnly: !allowFetch` lets the
        // downstream `HubClient` itself enforce offline mode by
        // throwing `HubCacheError.cachedPathResolutionFailed` on a
        // cache miss. That error propagates verbatim so
        // `APIServer.mapSTTLoadError` can demux it into the
        // `model_not_cached` wire code instead of getting flattened
        // into a generic 500.
        try Task.checkCancellation()
        let downloadGen = await MainActor.run { () -> UInt64 in
            if let generation {
                if self.activeDownloadGeneration == generation {
                    self.isDownloadActive = true
                }
                return generation
            }
            self.activeDownloadGeneration &+= 1
            self.isDownloadActive = true
            return self.activeDownloadGeneration
        }
        let snapshotURL: URL
        do {
            snapshotURL = try await STTModelHFDownloader.snapshot(
                for: language,
                localFilesOnly: !allowFetch,
                progress: { @MainActor fraction in
                    guard self.isDownloadActive, self.activeDownloadGeneration == downloadGen else {
                        return
                    }
                    self.downloadProgress = max(self.downloadProgress, min(max(fraction, 0.0), 1.0))
                }
            )
            await MainActor.run {
                if self.activeDownloadGeneration == downloadGen {
                    self.isDownloadActive = false
                }
            }
        } catch {
            await MainActor.run {
                if self.activeDownloadGeneration == downloadGen {
                    self.activeDownloadGeneration &+= 1
                    self.isDownloadActive = false
                    self.downloadProgress = 0
                }
            }
            throw error
        }

        // Best-effort: after a (possibly fresh) HF fetch, collapse superseded
        // snapshots so repeated STT model updates don't stack on disk (the
        // disk-hygiene contract; see EngineCore.ModelStore). Only on the
        // fetch-allowed path, idempotent, and never blocks/fails the load — the
        // live `refs/main` snapshot is preserved.
        if allowFetch, let hfID = language.huggingFaceID,
           let repoDir = ModelCacheDescriptor.hubRepoDirName(forHuggingFaceID: hfID) {
            do {
                let reclaimed = try await ModelStore()
                    .collapseSnapshots(hfRepoDirName: repoDir)
                if reclaimed > 0 {
                    NSLog(
                        "YoozSTTEngine: collapsed superseded snapshots for %@: reclaimed %lld bytes",
                        language.rawValue, reclaimed
                    )
                }
            } catch {
                NSLog(
                    "YoozSTTEngine: post-fetch snapshot collapse failed for %@: %@ (non-fatal)",
                    language.rawValue, error.localizedDescription
                )
            }
        }

        return snapshotURL
    }
}

// MARK: - Errors

public enum YoozSTTError: Error, LocalizedError {
    case modelNotFound(String)
    case modelLoadFailed(String)
    case notReady
    case streamError(String)
    case languageNotSupported(STTLanguage)

    public var errorDescription: String? {
        switch self {
        case let .modelNotFound(message):
            "Model not found: \(message)"
        case let .modelLoadFailed(reason):
            "Failed to load model: \(reason)"
        case .notReady:
            "YoozSTTEngine is not ready. Call start() first."
        case let .streamError(reason):
            "Streaming error: \(reason)"
        case let .languageNotSupported(language):
            "Language not yet supported: \(language.displayName). "
                + "Only \(STTLanguage.implemented.map(\.displayName).joined(separator: ", ")) are currently available."
        }
    }
}
