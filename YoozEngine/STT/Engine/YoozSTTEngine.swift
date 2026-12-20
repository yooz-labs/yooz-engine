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

    @Published public private(set) var isReady = false
    @Published public private(set) var isStreaming = false
    @Published public private(set) var currentResult = ParakeetResult.empty
    @Published public private(set) var lastError: String?
    @Published public private(set) var currentLanguage: STTLanguage = .english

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

    // MARK: - Callbacks

    /// Callback for transcription updates
    public var onTranscription: ((ParakeetResult) -> Void)?

    /// Callback for errors
    public var onError: ((String) -> Void)?

    // MARK: - Private Properties

    /// Published under `lock` so each decode retains its weights and their
    /// identity together, independently of later loads and picker selection.
    private struct LoadedModel {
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

    private var loadedModel: LoadedModel?
    /// Background Core ML `.mlmodelc` load + silent `504`-frame (`5s`) ANE warmup task.
    /// Guarded by `lock`; independent of `warmupTask` so incoming batch calls never
    /// stall waiting for ~23.5s cold ANE specialization while MLX `Conformer` is ready.
    private var coreMLWarmupTask: Task<Void, Never>?

    private func modelSnapshot() -> LoadedModel? {
        lock.lock()
        defer { lock.unlock() }
        return loadedModel
    }

    private var streamingContext: StreamingTranscriber?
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
    private let lock = NSLock()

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
            onError?(message)
            throw error
        }
    }

    /// Switch to a different language
    /// If the new language uses the same model family, this is fast.
    /// If it requires a different model, the current one is unloaded first.
    /// - Parameter language: The target language
    /// - Throws: YoozSTTError if model loading fails
    public func setLanguage(_ language: STTLanguage) async throws {
        guard language != currentLanguage else {
            NSLog("YoozSTTEngine: Already using language %@", language.rawValue)
            return
        }

        // Stop any active stream
        if isStreaming {
            _ = await stopStream()
        }

        // Check if we can reuse current model
        if currentLanguage.modelIdentifier == language.modelIdentifier {
            // Same model family, just update language
            await MainActor.run {
                self.lock.lock()
                if let loaded = self.loadedModel, loaded.language.modelIdentifier == language.modelIdentifier {
                    self.loadedModel = loaded.withLanguage(language)
                }
                self.lock.unlock()
                self.currentLanguage = language
            }
            NSLog("YoozSTTEngine: Switched to %@ (same model)", language.displayName)
            return
        }

        // Need to load a different model
        try await start(language: language)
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
    private func applyMLXResidency(_ directive: MLXResidencyDirective) {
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
        let hadMLXState = loadedModel != nil || streamingContext != nil

        if isStreaming {
            streamingContext = nil
        }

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
            self.currentResult = .empty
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
                self.currentResult = .empty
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
        // holding the engine lock across it would stall any concurrent
        // `startStream()` / `stop()` caller waiting on `lock.lock()`.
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

    // MARK: - Streaming Control

    /// Start streaming transcription session
    public func startStream(mode: AudioMode = .normal) {
        lock.lock()
        defer { lock.unlock() }

        guard let model = loadedModel?.model else {
            let errorMsg = "Cannot start stream: model not loaded. Call start() first."
            NSLog("YoozSTTEngine: %@", errorMsg)
            DispatchQueue.main.async {
                self.lastError = errorMsg
            }
            onError?(errorMsg)
            return
        }

        guard streamingContext == nil else {
            print("YoozSTTEngine: Already streaming")
            return
        }

        // Create config with mode-specific settings
        // audioMode affects: preemphasis (0.99 whispered vs 0.97 normal) and spectral tilt compensation
        var config = model.config.preprocessor
        config.audioMode = mode

        streamingContext = StreamingTranscriber(
            model: model,
            partialEmissionInterval: EngineConfig.streamingPartialIntervalSec,
            preprocessConfig: config
        )

        // Update state synchronously for immediate effect
        if Thread.isMainThread {
            self.isStreaming = true
            self.currentResult = .empty
        } else {
            DispatchQueue.main.sync {
                self.isStreaming = true
                self.currentResult = .empty
            }
        }

        print("YoozSTTEngine: Stream started in \(mode.rawValue) mode")
    }

    /// Stop streaming and get final result (async - processes remaining audio)
    public func stopStream() async -> ParakeetResult {
        lock.lock()
        let context = streamingContext
        streamingContext = nil
        lock.unlock()

        guard let context = context else {
            return currentResult
        }

        // Finalize transcription
        let result = context.finalize()

        await MainActor.run {
            self.isStreaming = false
            self.currentResult = result
        }

        onTranscription?(result)
        print(Self.transcriptionLog(.streamStopped, result: result))

        // Do NOT flush the MLX cache here. The model stays loaded across stream
        // stops, so the per-category cache budget already bounds scratch growth
        // between streams. The prior `Memory.clearCache()` was process-global
        // and fired on every recording, evicting a coexisting LLM's warm
        // buffers and forcing a cold rebuild each cycle — the main driver of the
        // Parakeet + TouchUp slowdown. Residency (and any flush) is owned by
        // `stop()` / backend switches via `MLXResidency`.

        return result
    }

    /// Stop streaming synchronously (returns immediately)
    public func stopStreamSync() -> ParakeetResult {
        lock.lock()
        let context = streamingContext
        streamingContext = nil
        lock.unlock()

        let result = context?.finalize() ?? currentResult

        DispatchQueue.main.async {
            self.isStreaming = false
            self.currentResult = result
        }

        return result
    }

    /// Reset the stream (start fresh, clears all accumulated context)
    public func resetStream() {
        lock.lock()
        let context = streamingContext
        streamingContext = nil
        lock.unlock()

        // Full reset clears accumulated context
        context?.reset()

        DispatchQueue.main.async {
            self.isStreaming = false
            self.currentResult = .empty
        }
    }

    /// Add audio samples to the transcriber
    /// - Parameter samples: Float32 audio samples at 16kHz
    public func addAudio(samples: [Float]) {
        lock.lock()

        guard let model = loadedModel?.model else {
            lock.unlock()
            let errorMsg = "Cannot add audio: model not loaded. Call start() first."
            NSLog("YoozSTTEngine: %@", errorMsg)
            DispatchQueue.main.async {
                self.lastError = errorMsg
            }
            onError?(errorMsg)
            return
        }

        // Auto-start stream if needed
        if streamingContext == nil {
            NSLog("YoozSTTEngine: Auto-starting stream")
            streamingContext = StreamingTranscriber(
                model: model,
                partialEmissionInterval: EngineConfig.streamingPartialIntervalSec
            )
            DispatchQueue.main.async {
                self.isStreaming = true
            }
        }

        let context = streamingContext!
        lock.unlock()

        // Add audio and get result
        NSLog("YoozSTTEngine: Adding %d samples", samples.count)
        let result = context.addAudio(samples: samples)
        NSLog("%@", Self.transcriptionLog(.streamUpdate, result: result))

        DispatchQueue.main.async {
            self.currentResult = result
        }

        onTranscription?(result)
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
        case streamStopped
        case streamUpdate
    }

    static func transcriptionLog(_ event: TranscriptionLogEvent, result: ParakeetResult) -> String {
        let label: String
        switch event {
        case .batchComplete(let mode): label = "Batch transcription complete (\(mode.rawValue))"
        case .streamStopped: label = "Stream stopped"
        case .streamUpdate: label = "Stream updated"
        }
        return "YoozSTTEngine: \(label) chars=\(result.text.count) "
            + "finalizedChars=\(result.finalized.count) draftChars=\(result.draft.count)"
    }

    // MARK: - Batch Transcription

    /// Resolve immutable request-local C2.2 biasing parameters for a single
    /// batch transcription call (DEC-301 / ENG-305).
    ///
    /// Returns `nil` (exact unmodified unbiased greedy path, zero biasing work)
    /// when any gate fails: non-Parakeet backend, non-English language, absent
    /// or unknown `biasingIntent`, engine-process kill-switch veto
    /// (`YOOZ_ASR_BIASING_ENABLED=0` or `YOOZ_PARAKEET_BIASING_MODE=off`/unknown),
    /// empty validated hotwords, empty audio, or digital silence below
    /// `ParakeetBiasingConfig.frozenProductionC22.silenceRMSThreshold`.
    public static func resolveParakeetBatchBiasing(
        backend: STTBackendID,
        language: STTLanguage,
        samples: [Float],
        context: STTContext?,
        biasingIntent: String?,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> ParakeetRequestBiasing? {
        guard backend.asrBiasingEnabled(
            language: language,
            context: context,
            biasingIntent: biasingIntent,
            environment: environment
        ) else {
            return nil
        }
        guard !samples.isEmpty else { return nil }
        let audioRMS = ParakeetBiasingContext.computeAudioRMS(samples)
        let config = ParakeetBiasingConfig.frozenProductionC22
        guard audioRMS >= config.silenceRMSThreshold else { return nil }
        guard let hotwords = context?.validated().hotwords, !hotwords.isEmpty else {
            return nil
        }
        return ParakeetRequestBiasing(
            config: config,
            context: ParakeetBiasingContext(hotwords: hotwords, audioRMS: audioRMS)
        )
    }

    /// Encode and decode one batch audio buffer using single-pass preprocessing
    /// matching `StreamingTranscriber.processAllAudio()` (200ms trailing silence
    /// padding + subsampling alignment) with strictly request-local immutable
    /// C2.2 biasing when authorized, or the unbiased greedy TDT path otherwise
    /// (FP32 CPU on the Core ML ANE path; BF16 MLX on the MLX path).
    private func decodeParakeetBatchTokens(
        samples: [Float],
        mode: AudioMode,
        language: STTLanguage?,
        context: STTContext?,
        biasingIntent: String?
    ) throws -> [AlignedToken] {
        guard let snapshot = modelSnapshot() else {
            throw YoozSTTError.notReady
        }
        let effectiveLanguage = language ?? snapshot.language
        // Another load can win between start() and decode. Surface a
        // retryable not-ready error when that load published different weights.
        guard snapshot.language.modelIdentifier == effectiveLanguage.modelIdentifier else {
            throw YoozSTTError.notReady
        }
        let activeModel = snapshot.model
        guard !samples.isEmpty else {
            return []
        }

        let sampleRate = activeModel.config.preprocessor.sampleRate
        let subsamplingFactor = activeModel.config.encoder.subsamplingFactor
        let silencePadding = [Float](repeating: 0.0, count: sampleRate / 5)
        let paddedAudio = samples + silencePadding

        let requestBiasing: ParakeetRequestBiasing? = currentBackend == .parakeet
            ? Self.resolveParakeetBatchBiasing(
                backend: snapshot.backend,
                language: effectiveLanguage,
                samples: samples,
                context: context,
                biasingIntent: biasingIntent
            )
            : nil

        // Core ML ANE path (`<= 1512` mel frames / `<= ~15s`):
        // Check expected aligned mel frames from sample count BEFORE running CPU mel
        // so utterances > 1512 frames skip wasted CPU FFT/mel work.
        // Pure-CPU Accelerate mel + Core ML CPU/ANE encoder + pure-CPU TDT / C2.2
        // so 0 Metal GPU dispatches and 0 MLX allocator calls occur.
        if snapshot.backend == .parakeet, let coreMLEncoder = snapshot.coreMLEncoder {
            let expectedAlignedFrames = CPUMelSpectrogram.expectedAlignedFrames(
                forSampleCount: paddedAudio.count,
                config: activeModel.config.preprocessor,
                subsamplingFactor: subsamplingFactor
            )
            guard expectedAlignedFrames > 0 else {
                return []
            }
            if expectedAlignedFrames <= CoreMLParakeetEncoder.maxMelFrames {
                let cpuMel = activeModel.cpuMelSpectrogram(mode: mode).compute(
                    samples: paddedAudio,
                    subsamplingFactor: subsamplingFactor
                )
                guard cpuMel.alignedFrames > 0 else {
                    return []
                }
                do {
                    let encoded = try coreMLEncoder.encode(
                        mel: cpuMel.mel,
                        melFrames: cpuMel.alignedFrames,
                        featIn: cpuMel.featIn
                    )
                    if let requestBiasing {
                        return try activeModel.tdtDecodeBiasedCPU(
                            features: encoded.features,
                            frames: encoded.validFrames,
                            dModel: encoded.dModel,
                            context: requestBiasing.context,
                            config: requestBiasing.config
                        ).tokens
                    }
                    return try activeModel.tdtDecodeCPU(
                        features: encoded.features,
                        frames: encoded.validFrames,
                        dModel: encoded.dModel
                    )
                } catch {
                    if snapshot.encoderBackendPolicy == .coreml {
                        throw error
                    }
                    lock.withLock {
                        if let current = loadedModel, current.id == snapshot.id {
                            loadedModel = current.withCoreMLEncoder(nil)
                        }
                    }
                    NSLog(
                        "YoozSTTEngine: Core ML ANE failed under .auto (%@); detaching Core ML encoder and falling back to MLX Conformer (mlx_gpu)",
                        error.localizedDescription
                    )
                }
            } else {
                // Utterances > 1512 mel frames (> ~15s) exceed the Core ML ANE bucket ceiling.
                // Fall back cleanly to MLX Conformer (waking Metal GPU) rather than truncating speech.
                NSLog(
                    "YoozSTTEngine: utterance has %d mel frames (> %d); falling back to MLX Conformer without truncation",
                    expectedAlignedFrames,
                    CoreMLParakeetEncoder.maxMelFrames
                )
            }
        }

        // MLX Conformer path (used when `.mlx`, `.mlmodelc` absent, background ANE
        // warmup still in flight, FastConformer, or utterance > 1512 mel frames).
        var preprocessConfig = activeModel.config.preprocessor
        preprocessConfig.audioMode = mode
        let preprocessor = AudioPreprocessor(config: preprocessConfig)
        let mel = preprocessor.logMelSpectrogram(MLXArray(paddedAudio))
        guard mel.dim(1) > 0 else {
            return []
        }

        let melLength = mel.dim(1)
        let remainder = melLength % subsamplingFactor
        let alignedMel: MLXArray
        if remainder == 0 {
            alignedMel = mel
        } else {
            let padSize = subsamplingFactor - remainder
            let padding = MLXArray.zeros([mel.dim(0), padSize, mel.dim(2)])
            alignedMel = concatenated([mel, padding], axis: 1)
        }
        guard alignedMel.dim(1) > 0 else {
            return []
        }

        let (features, _) = activeModel.encoder(alignedMel)
        eval(features)
        let encoderLength = features.dim(1)

        if let requestBiasing {
            return activeModel.tdtDecodeBiased(
                features: features,
                length: encoderLength,
                context: requestBiasing.context,
                config: requestBiasing.config
            ).tokens
        }

        return activeModel.tdtDecode(
            features: features,
            length: encoderLength
        )
    }

    /// Transcribe audio in batch mode, independent from any active streaming session
    ///
    /// Use this for accurate transcription of complete audio segments while streaming
    /// continues for real-time preview. The batch transcription runs in parallel without
    /// affecting the streaming session state.
    ///
    /// - Parameter samples: Audio samples at 16kHz
    /// - Returns: Transcription result with finalized text
    public func batchTranscribe(
        samples: [Float],
        mode: AudioMode = .normal,
        language: STTLanguage? = nil,
        context: STTContext? = nil,
        biasingIntent: String? = nil
    ) async -> ParakeetResult {
        do {
            return try await batchTranscribeText(
                samples: samples, mode: mode, language: language, context: context, biasingIntent: biasingIntent
            )
        } catch {
            print("YoozSTTEngine: Cannot batch transcribe - model not loaded for the requested language")
            return .empty
        }
    }

    /// Text-only batch for transports that surface an unavailable model as an error.
    public func batchTranscribeText(
        samples: [Float],
        mode: AudioMode = .normal,
        language: STTLanguage? = nil,
        context: STTContext? = nil,
        biasingIntent: String? = nil
    ) async throws -> ParakeetResult {
        let tokens = try decodeParakeetBatchTokens(
            samples: samples,
            mode: mode,
            language: language,
            context: context,
            biasingIntent: biasingIntent
        )

        let text = tokens.map(\.text).joined()
            .trimmingCharacters(in: .whitespaces)
        let result = ParakeetResult(text: text, finalized: text, draft: "")

        print(Self.transcriptionLog(.batchComplete(mode), result: result))
        return result
    }

    /// Transcribe audio with word-level timestamps
    ///
    /// Use this for accurate transcription with timing information. Each token includes
    /// start time and duration in seconds. Useful for:
    /// - Overlapping context transcription (filter tokens by timestamp)
    /// - Word-level highlighting
    /// - Subtitle generation
    ///
    /// - Parameter samples: Audio samples at 16kHz
    /// - Returns: TranscriptionResult with aligned tokens containing timestamps
    /// - Throws: `YoozSTTError.notReady` when no model is loaded. The text-only
    ///   `batchTranscribe` path preserves legacy empty-return behaviour, but the
    ///   aligned path (engine#34) refuses to silently impersonate a silent
    ///   transcription — callers get an explicit error instead of a 200 OK with
    ///   empty tokens that would be indistinguishable from genuine silence.
    public func batchTranscribeAligned(
        samples: [Float],
        mode: AudioMode = .normal,
        language: STTLanguage? = nil,
        context: STTContext? = nil,
        biasingIntent: String? = nil
    ) async throws -> TranscriptionResult {
        let tokens = try decodeParakeetBatchTokens(
            samples: samples,
            mode: mode,
            language: language,
            context: context,
            biasingIntent: biasingIntent
        )

        let result = TranscriptionResult(tokens: tokens)

        print("YoozSTTEngine: Batch transcription with timestamps complete (\(mode.rawValue)): \(result.tokens.count) tokens")
        return result
    }

    /// Install or clear a pre-loaded `ParakeetModel` (with optional Core ML encoder)
    /// without invoking `MLX.Memory.clearCache()`. Exposed only via `@_spi(Testing)`
    /// for dev benchmarks (`YoozEngineXPCHarness`) and unit tests comparing
    /// `mlx_gpu` and `coreml_ane` against identical weights.
    @_spi(Testing)
    @discardableResult
    public func setLoadedParakeetModel(
        _ model: ParakeetModel?,
        language: STTLanguage = .english,
        coreMLEncoder: (any ParakeetCoreMLEncoding)? = nil,
        encoderBackendPolicy: ParakeetEncoderBackend = .auto
    ) -> UUID? {
        let newLoaded = model.map {
            LoadedModel(
                model: $0,
                language: language,
                modelDirectory: nil,
                encoderBackendPolicy: encoderBackendPolicy,
                coreMLEncoder: coreMLEncoder
            )
        }
        lock.lock()
        let prevWarmup = coreMLWarmupTask
        coreMLWarmupTask = nil
        loadedModel = newLoaded
        lock.unlock()
        prevWarmup?.cancel()
        let ready = model != nil
        if Thread.isMainThread {
            self.isReady = ready
            self.currentLanguage = language
        } else {
            DispatchQueue.main.sync {
                self.isReady = ready
                self.currentLanguage = language
            }
        }
        return newLoaded?.id
    }

    /// Test-only hook installing or clearing a synthetic `ParakeetModel`
    /// without invoking `MLX.Memory.clearCache()` (safe under headless `swift test`
    /// on CPU where `default.metallib` is absent).
    @discardableResult
    internal func installModelForTesting(
        _ testModel: ParakeetModel?,
        language: STTLanguage = .english,
        coreMLEncoder: (any ParakeetCoreMLEncoding)? = nil,
        encoderBackendPolicy: ParakeetEncoderBackend = .auto
    ) -> UUID? {
        setLoadedParakeetModel(
            testModel,
            language: language,
            coreMLEncoder: coreMLEncoder,
            encoderBackendPolicy: encoderBackendPolicy
        )
    }

    /// Create an independent transcriber for batch or per-connection streaming.
    ///
    /// Used by the API server to create per-WebSocket streaming sessions
    /// without interfering with the singleton streaming state.
    /// The current TDT decoders use their existing decoding strategy. The
    /// request-scoped context is available here for contextual decoding.
    public func createBatchTranscriber(
        mode: AudioMode = .normal, context _: STTContext? = nil
    ) -> StreamingTranscriber? {
        lock.lock()
        defer { lock.unlock() }

        guard let model = loadedModel?.model else {
            return nil
        }

        // Create config with mode-specific settings
        // audioMode affects: preemphasis (0.99 whispered vs 0.97 normal) and spectral tilt compensation
        var config = model.config.preprocessor
        config.audioMode = mode

        return StreamingTranscriber(
            model: model,
            partialEmissionInterval: EngineConfig.streamingPartialIntervalSec,
            preprocessConfig: config
        )
    }

    // MARK: - Qwen3 Backend

    /// Load the Qwen3-ASR pipeline for the given language. The
    /// pipeline auto-detects language at runtime, so the language
    /// parameter is mostly informational (recorded as
    /// `currentLanguage`). Requires the model directory to be ready
    /// on disk; callers run `Qwen3ASRModelFetcher` first if needed.
    private func startQwen3Backend(language: STTLanguage) async throws {
        guard
            STTBackendID.qwen3ASRPreview.supportedLanguages.contains(language)
        else {
            throw YoozSTTError.languageNotSupported(language)
        }

        let modelDir = Qwen3ASRModelFetcher.defaultModelDir
        guard FileManager.default.fileExists(
            atPath: modelDir.appendingPathComponent("config.json").path
        ) else {
            throw YoozSTTError.modelNotFound(
                "Qwen3-ASR model directory not ready at "
                + "\(modelDir.path) — run model fetch first"
            )
        }

        // Already loaded from this directory? Update language metadata only and
        // skip the residency register, so a repeated start() on the Qwen3
        // backend does not double-count `.stt` (mirrors loadParakeetModel's
        // already-loaded guard). A single unregister on the next teardown would
        // otherwise leave `.stt` phantom-resident and suppress flush-when-empty.
        if await Qwen3ASRBackend.shared.isLoaded,
           await Qwen3ASRBackend.shared.currentModelDirectory?.standardizedFileURL
               == modelDir.standardizedFileURL {
            await MainActor.run {
                self.isReady = true
                self.currentLanguage = language
            }
            return
        }

        // Register STT as a resident MLX category and size the global cache to
        // the sum across resident categories, before the Qwen3 pipeline
        // allocates. `Qwen3ASRBackend` is a separate SPM target that does not
        // depend on EngineCore, so residency for the Qwen3 STT model is owned
        // here (this method has both EngineCore and MLX) and released in
        // `setBackend` after `Qwen3ASRBackend.unload()`. See `MLXResidency`.
        applyMLXResidency(MLXResidency.shared.register(.stt))

        do {
            try await Qwen3ASRBackend.shared.ensureLoaded(modelDir: modelDir)
            await MainActor.run {
                self.isReady = true
                self.currentLanguage = language
            }
            NSLog(
                "YoozSTTEngine: Qwen3-ASR ready (language=%@)",
                language.rawValue
            )
        } catch is CancellationError {
            // Deliberate stop — roll back the residency and propagate
            // cancellation cleanly rather than wrapping it as a load failure,
            // which would surface a red error banner for a user-requested stop
            // (mirrors loadParakeetModel's CancellationError handling).
            applyMLXResidency(MLXResidency.shared.unregister(.stt))
            throw CancellationError()
        } catch {
            // Roll back the residency registered above: the Qwen3 load failed,
            // so no model is resident — balance the `register(.stt)`.
            applyMLXResidency(MLXResidency.shared.unregister(.stt))
            let msg = "Failed to load Qwen3-ASR pipeline: \(error)"
            NSLog("YoozSTTEngine: ERROR - %@", msg)
            await MainActor.run {
                self.lastError = msg
            }
            onError?(msg)
            throw YoozSTTError.modelLoadFailed(msg)
        }
    }

    /// Run a Qwen3-ASR batch transcription. Returns a `ParakeetResult`
    /// so callers (the existing HTTP layer) don't have to branch on
    /// the backend type. Errors are SWALLOWED — the swallow is
    /// historical (preserved for callers that don't care about
    /// distinguishing failure modes); new code should call
    /// `batchTranscribeQwen3Throwing(...)` and map the typed error.
    @available(
        *, deprecated,
        // swiftlint:disable:next line_length
        message: "Errors are silently swallowed as `.empty`; SDK consumers see blank text on every failure mode. Prefer batchTranscribeQwen3Throwing(samples:language:) and map the typed Qwen3ASRError."
    )
    public func batchTranscribeQwen3(
        samples: [Float],
        language: STTLanguage
    ) async -> ParakeetResult {
        do {
            return try await batchTranscribeQwen3Throwing(
                samples: samples,
                language: language
            )
        } catch {
            NSLog(
                "YoozSTTEngine: Qwen3 batch transcribe failed: %@",
                String(describing: error)
            )
            return .empty
        }
    }

    /// Immutable request-local Track C1 prompt conditioning plan resolved per
    /// Qwen3-ASR batch transcription call (ENG-501). Never stored on
    /// `Qwen3ASRBackend` or `YoozSTTEngine` across requests.
    public struct Qwen3RequestPromptConditioning: Sendable, Equatable {
        public let promptConfig: Qwen3ASRContextPromptConfig
        public let audioRMS: Float

        public init(promptConfig: Qwen3ASRContextPromptConfig, audioRMS: Float) {
            self.promptConfig = promptConfig
            self.audioRMS = audioRMS
        }
    }

    /// Resolve immutable request-local Track C1 contextual prompt conditioning
    /// for a single Qwen3-ASR batch transcription call (ENG-501).
    ///
    /// Returns `nil` (exact unconditioned `K=0` `systemContent == ""`) when any
    /// gate fails: non-Qwen3 backend, unsupported language, absent or unknown
    /// `biasingIntent` (must equal `"qwen_batch_context"`), engine-process
    /// kill-switch veto (`YOOZ_ASR_BIASING_ENABLED=0` or
    /// `YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED=0`), empty validated hotwords,
    /// empty audio, or digital silence below `silenceRMSThreshold` (`1e-4`).
    public static func resolveQwenBatchPromptConditioning(
        backend: STTBackendID,
        language: STTLanguage,
        samples: [Float],
        context: STTContext?,
        biasingIntent: String?,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Qwen3RequestPromptConditioning? {
        guard backend.asrBiasingEnabled(
            language: language,
            context: context,
            biasingIntent: biasingIntent,
            environment: environment
        ) else {
            return nil
        }
        guard !samples.isEmpty else { return nil }
        let config = Qwen3ASRContextPromptConfig.frozenProductionC1
        let audioRMS = Qwen3ASRContextPromptBuilder.computeRMS(samples)
        guard audioRMS >= config.silenceRMSThreshold else { return nil }
        return Qwen3RequestPromptConditioning(promptConfig: config, audioRMS: audioRMS)
    }

    /// Run a Qwen3-ASR batch transcription, propagating the typed
    /// `Qwen3ASRError` (or any other underlying error) so the
    /// HTTP layer can map cases to the right status code.
    public func batchTranscribeQwen3Throwing(
        samples: [Float],
        language: STTLanguage,
        context: STTContext? = nil,
        biasingIntent: String? = nil
    ) async throws -> ParakeetResult {
        let resolved = Self.resolveQwenBatchPromptConditioning(
            backend: .qwen3ASRPreview,
            language: language,
            samples: samples,
            context: context,
            biasingIntent: biasingIntent
        )
        // Always pass an explicit request-local override so unauthorized calls
        // enforce K=0 regardless of shared Qwen3ASRBackend state, and
        // authorized calls never mutate shared backend configuration.
        let overrideConfig = resolved?.promptConfig ?? Qwen3ASRContextPromptConfig(enabled: false)
        // `STTLanguage.qwen3LanguageHint` is the single source of
        // truth for this mapping, shared with
        // `Qwen3ASRPreviewBackendAdapter`.
        let result = try await Qwen3ASRBackend.shared.transcribe(
            pcm: samples,
            language: language.qwen3LanguageHint,
            context: resolved != nil ? context : nil,
            overridePromptConfig: overrideConfig
        )
        return ParakeetResult(
            text: result.text,
            finalized: result.text,
            draft: ""
        )
    }

    // MARK: - Warmup (engine#252)
    //
    // Pays the first-ever Metal/MLX shader JIT compilation cost (measured
    // ~105s vs ~4s warm) ahead of the caller's first real request, instead
    // of on it. `XPCService/main.swift` calls `warmupIfNeeded` once at
    // service startup; `InProcessTransport.handleBatch` / `openSTTStream`
    // call `awaitWarmupIfNeeded` before their own dispatch so a real
    // request racing the warmup waits for it instead of contending with it
    // for the GPU (PR #255 review, finding C2: the load-only coalescing via
    // `enqueueLoad` below resolves as soon as `start()` returns, BEFORE the
    // warmup's own JIT-compiling dummy transcription finishes — without
    // this second wait, a request in that window would run its own
    // first-ever inference concurrently with the warmup's).

    /// In-flight (or most-recently-started) warmup, if any. Guarded by
    /// `lock` like `loadedModel` / `streamingContext`.
    private var warmupTask: Task<Void, Never>?

    /// Kick off a proactive load + one silent dummy transcription for
    /// `language`, off the caller's own request path. Fire-and-forget —
    /// call once at process/service startup; the `Task` runs independently.
    /// A second call while one is already in flight is a silent no-op (this
    /// warmup is a one-shot per process, not a repeating background job).
    ///
    /// No-ops (silently, without creating a `Task` at all) when
    /// `currentBackend` is not MLX-backed — Apple STT is OS-provided and has
    /// no Metal JIT cost to pay.
    public func warmupIfNeeded(language: STTLanguage) {
        guard currentBackend == .parakeet || currentBackend == .fastConformer else { return }
        lock.lock()
        guard warmupTask == nil else { lock.unlock(); return }
        let task = Task { await self.runWarmup(language: language) }
        warmupTask = task
        lock.unlock()
    }

    /// Await any in-flight warmup, bounded by `deadlineSeconds`, before a
    /// real request proceeds with its own dispatch (finding C2). No-op
    /// (returns immediately) if no warmup is in flight: already finished
    /// (the common case once warm), never started (a non-MLX backend, or a
    /// call before `warmupIfNeeded` ever ran), or skipped because the
    /// weights were not cached (see `runWarmup`). Does not throw — a
    /// timed-out or failed warmup is not this caller's failure; it falls
    /// through to its own normal load path exactly as if no warmup had run.
    public func awaitWarmupIfNeeded(deadlineSeconds: Double) async {
        lock.lock()
        let task = warmupTask
        lock.unlock()
        guard let task else { return }
        await Self.race(against: deadlineSeconds) { await task.value }
    }

    /// Warm up `encoder` and verify its output hidden dimension (`dModel`) matches
    /// the loaded `ParakeetModel` before attaching. Throws
    /// `CoreMLParakeetEncoderError.encoderDimensionMismatch` on mismatch so `.auto`
    /// stays safely on MLX and `.coreml` fails load cleanly.
    internal static func warmupAndValidateCoreMLEncoder(
        _ encoder: any ParakeetCoreMLEncoding,
        expectedDModel: Int
    ) throws {
        let output = try encoder.warmup()
        guard output.dModel == expectedDModel else {
            throw CoreMLParakeetEncoderError.encoderDimensionMismatch(
                expected: expectedDModel,
                got: output.dModel
            )
        }
    }

    /// Background load + silent `504`-frame (`5s`) ANE warmup for `.auto` mode.
    /// Runs off the request hot path without blocking `awaitWarmupIfNeeded`, so
    /// incoming batch requests are served immediately by MLX `Conformer` until
    /// ANE specialization completes, `dModel` is verified, and the encoder attaches
    /// cleanly to `targetModelID`.
    @discardableResult
    internal func startBackgroundCoreMLWarmup(
        forModelID targetModelID: UUID,
        model: ParakeetModel,
        encoderLoader: @escaping @Sendable () throws -> (any ParakeetCoreMLEncoding)?
    ) -> Task<Void, Never> {
        let expectedDModel = model.config.encoder.dModel
        let task = Task.detached(priority: .utility) { [weak self] in
            guard let self else { return }
            do {
                try Task.checkCancellation()
                guard let encoder = try encoderLoader() else {
                    return
                }
                try Task.checkCancellation()
                try Self.warmupAndValidateCoreMLEncoder(
                    encoder,
                    expectedDModel: expectedDModel
                )
                try Task.checkCancellation()
                model.prepareCPUDecoder()
                try Task.checkCancellation()

                var attached = false
                self.lock.withLock {
                    guard let current = self.loadedModel, current.id == targetModelID else {
                        return
                    }
                    self.loadedModel = current.withCoreMLEncoder(encoder)
                    attached = true
                }
                if attached {
                    NSLog("YoozSTTEngine: background Core ML ANE 504-frame warmup complete (coreml_ane active)")
                }
            } catch is CancellationError {
                NSLog("YoozSTTEngine: background Core ML ANE warmup cancelled")
            } catch {
                NSLog(
                    "YoozSTTEngine: background Core ML ANE load/warmup failed (%@); staying on MLX Conformer (mlx_gpu)",
                    error.localizedDescription
                )
            }
        }
        lock.lock()
        let previous = coreMLWarmupTask
        coreMLWarmupTask = task
        lock.unlock()
        previous?.cancel()
        return task
    }

    private func runWarmup(language: STTLanguage) async {
        // Findings C1 + 6: check the cache FIRST, before touching
        // `loadState` via `enqueueLoad`/`start` at all. A cache miss is a
        // silent no-op — never a download (downloads happen only from
        // explicit user action, e.g. `/v1/stt/load` or a real request; a
        // background warmup consuming multiple GB with zero consent is a
        // product-policy violation), and never a `loadState`/
        // `lastLoadError` mutation a `/v1/stt/status` poll could observe
        // from an otherwise-untouched, freshly-spawned service.
        guard await isModelCached(language: language) else {
            NSLog("YoozSTTEngine: warmup skipped for %@ — weights not cached", language.rawValue)
            return
        }
        do {
            // Routes through the same `enqueueLoad` coalescing primitive
            // `InProcessTransport.handleBatch` / `openSTTStream` use, so a
            // real request's own `enqueueLoad` call for the same language
            // (already in flight here) shares this exact load instead of
            // independently paying `ParakeetModel.fromDirectory`'s full
            // cost. `allowFetch: false` is defense in depth (finding C1):
            // even though `isModelCached` just confirmed a cache hit, this
            // closes the check-then-act window and guarantees this call
            // can never download regardless of what changed on disk
            // in between.
            let loadTask = await enqueueLoad(language: language) {
                try await self.start(language: language, allowFetch: false)
            }
            try await loadTask.value
            // If `.coreml` already attached and warmed Core ML ANE synchronously
            // inside `start(...)`, skip the MLX Metal dummy pass so warmup stays
            // GPU-free. Under `.auto`, `start(...)` has already launched the
            // silent 504-frame Core ML ANE warmup in the background, while this
            // short MLX dummy pass ensures MLX Conformer is immediately ready to
            // serve any request that arrives before ANE specialization finishes
            // (zero stall).
            let snapshot = modelSnapshot()
            if snapshot?.coreMLEncoder == nil {
                await Self.race(against: EngineConfig.modelLoadDeadlineSeconds) {
                    _ = await self.batchTranscribe(
                        samples: [Float](repeating: 0, count: 16_000), mode: .normal
                    )
                }
            }
            NSLog("YoozSTTEngine: warmup complete for %@", language.rawValue)
        } catch {
            NSLog("YoozSTTEngine: warmup failed for %@: %@", language.rawValue, String(describing: error))
        }
    }

    /// Whether `language`'s weights are already materialized on disk,
    /// without ever downloading. Reuses `getModelDirectory`'s existing
    /// `allowFetch: false` offline-only path (which throws
    /// `HubCacheError.cachedPathResolutionFailed` on a cache miss) rather
    /// than duplicating cache-location logic.
    private func isModelCached(language: STTLanguage) async -> Bool {
        (try? await getModelDirectory(for: language, allowFetch: false)) != nil
    }

    /// Race `work` against a `seconds` timeout; whichever finishes first
    /// wins, and the other side is cancelled. Cancelling a losing `work`
    /// only stops this call from continuing to wait on it — it does NOT
    /// interrupt already-running synchronous MLX compute (see callers'
    /// docs), so this bounds how long a CALLER waits, not how long the
    /// underlying work actually runs.
    private static func race(against seconds: Double, _ work: @escaping () async -> Void) async {
        await withTaskGroup(of: Void.self) { group in
            group.addTask { await work() }
            group.addTask { try? await Task.sleep(for: .seconds(max(0, seconds))) }
            await group.next()
            group.cancelAll()
        }
    }

    /// Preference order (PR #255 review, finding I3): the engine-persisted
    /// active STT selection (`ModelSelectionStore`, engine#226) if one
    /// exists and parses as an implemented language, else
    /// `EngineConfig.defaultSTTLanguage` (`YOOZ_DEFAULT_STT_LANG`), else
    /// English (that env var's own documented fallback).
    ///
    /// Nothing currently WRITES an `"stt"` entry to `ModelSelectionStore`
    /// (only `TouchUpEngine` does today) — checked anyway so warmup picks
    /// up a persisted STT selection transparently if a future change adds
    /// one, with no warmup-side update needed.
    ///
    /// Env-var caveat, verified empirically for this XPC packaging: a
    /// shell-exported probe variable (and `HF_HUB_CACHE`) was confirmed
    /// ABSENT from a freshly-spawned `NSXPCListener.service()` process's
    /// own environment (`ps eww <pid>` on the spawned service showed
    /// neither), so `YOOZ_DEFAULT_STT_LANG` set in a launching shell does
    /// NOT reach this XPC service today. `EngineConfig.defaultSTTLanguage`
    /// still degrades safely to `.english` in that case (its own
    /// documented fallback), so this preference chain stays correct
    /// either way; the env var only takes effect for the loopback host app
    /// (which inherits its own launch environment normally) unless a
    /// future change threads it through the XPC service's Info.plist
    /// (`LSEnvironment`) or an explicit `launchctl setenv`.
    public static func resolveWarmupLanguage(
        selectionStore: ModelSelectionStore = .shared
    ) async -> STTLanguage {
        if let activeId = await selectionStore.activeId(for: "stt"),
           let language = STTLanguage.fromCode(activeId), language.isImplemented {
            return language
        }
        return EngineConfig.defaultSTTLanguage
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
    private func getModelDirectory(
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
