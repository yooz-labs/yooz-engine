// STTEndpoints.swift
// STTModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import HuggingFace
import os
#if canImport(Qwen3ASR)
import Qwen3ASR
#endif
import YoozEngineWire

private let sttForensicsLogger = Logger(subsystem: "live.yooz.engine", category: "xpc")

/// Fully-resolved arguments for one `POST /v1/stt/batch` call (ENG-202 / ENG-305),
/// built by `STTEndpoints.resolvedBatchCallArguments(from:)`.
public struct BatchSTTCallArguments: Equatable, Sendable {
    public let samples: [Float]
    public let language: STTLanguage
    public let languageCode: String
    public let mode: AudioMode
    public let aligned: Bool
    public let context: STTContext?
    public let biasingIntent: String?
    public let expectedBackend: String?

    public init(
        samples: [Float],
        language: STTLanguage,
        languageCode: String,
        mode: AudioMode,
        aligned: Bool,
        context: STTContext?,
        biasingIntent: String?,
        expectedBackend: String?
    ) {
        self.samples = samples
        self.language = language
        self.languageCode = languageCode
        self.mode = mode
        self.aligned = aligned
        self.context = context
        self.biasingIntent = biasingIntent
        self.expectedBackend = expectedBackend
    }
}

/// Bridge closures for the optional `AppleSTTModule` so `STTEndpoints`
/// (`STTModule`) serves `.appleSTT` requests identically on both loopback and
/// in-process transports without importing `AppleSTTModule`.
public struct AppleSTTBridge: Sendable {
    public let status: @Sendable () async throws -> STTStatus
    public let load: @Sendable (_ languageCode: String) async throws -> Void
    public let batch: @Sendable (
        _ samples: [Float],
        _ languageCode: String,
        _ aligned: Bool,
        _ context: STTContext?
    ) async throws -> YoozEngineWire.TranscriptionResult

    public init(
        status: @escaping @Sendable () async throws -> STTStatus,
        load: @escaping @Sendable (_ languageCode: String) async throws -> Void,
        batch: @escaping @Sendable (
            _ samples: [Float],
            _ languageCode: String,
            _ aligned: Bool,
            _ context: STTContext?
        ) async throws -> YoozEngineWire.TranscriptionResult
    ) {
        self.status = status
        self.load = load
        self.batch = batch
    }
}

/// Optional test/observability hooks injected by `InProcessTransport` for
/// headless unit tests (no GPU / model weights required).
public struct STTBatchHooks: Sendable {
    public let qwen3BatchRunner: (@Sendable ([Float], STTLanguage) async throws -> ParakeetResult)?
    public let batchContextObserver: (@Sendable (BatchSTTCallArguments) async -> Void)?
    public let batchRunner: (@Sendable (BatchSTTCallArguments) async throws -> YoozEngineWire.TranscriptionResult)?
    public let logSink: (@Sendable (String) -> Void)?

    public init(
        qwen3BatchRunner: (@Sendable ([Float], STTLanguage) async throws -> ParakeetResult)? = nil,
        batchContextObserver: (@Sendable (BatchSTTCallArguments) async -> Void)? = nil,
        batchRunner: (@Sendable (BatchSTTCallArguments) async throws -> YoozEngineWire.TranscriptionResult)? = nil,
        logSink: (@Sendable (String) -> Void)? = nil
    ) {
        self.qwen3BatchRunner = qwen3BatchRunner
        self.batchContextObserver = batchContextObserver
        self.batchRunner = batchRunner
        self.logSink = logSink
    }

    public static let none = STTBatchHooks()
}

/// Table endpoints for the `/v1/stt/*` family (engine#225 Phase B):
/// `GET/POST /v1/stt/engine`, `GET /v1/stt/languages`, `GET /v1/stt/status`,
/// `POST /v1/stt/load`, and `POST /v1/stt/batch`.
///
/// Unifies `APIServer` and `InProcessTransport`, closing all STT drifts:
/// MiB sizing (`1_048_576`), `< 1` download progress filter, unified `?wait=`
/// parsing, `YOOZ_QWEN3_ASR_DIR` override protection, single Qwen3 download
/// progress loop, bounded `awaitLoadTask` deadlines, and legacy `{"engine": ...}`
/// tolerance for Crisp / SuperYooz.
public enum STTEndpoints {
    /// Minimum checkpoint artifacts that must exist in an explicit
    /// `YOOZ_QWEN3_ASR_DIR` override before tokenizer prep and pipeline load.
    private static let qwen3OverrideRequiredFiles = [
        "config.json",
        "model.safetensors",
    ]

    public static func endpoints(
        appleSTT: AppleSTTBridge? = nil,
        hooks: STTBatchHooks = .none,
        onBackendChanged: (@Sendable (STTBackendID) async -> Void)? = nil
    ) -> [Endpoint] {
        [
            engineEndpoint(),
            setEngineEndpoint(onBackendChanged: onBackendChanged),
            languagesEndpoint(),
            statusEndpoint(appleSTT: appleSTT),
            loadEndpoint(appleSTT: appleSTT),
            batchEndpoint(appleSTT: appleSTT, hooks: hooks),
        ]
    }

    // MARK: - Route builders

    private static func engineEndpoint() -> Endpoint {
        Endpoint(EndpointSpecs.sttEngine) { _ in
            let engine = YoozSTTEngine.shared
            let active = engine.currentBackend
            let activeLoaded = await engine.isCurrentBackendLoaded()
            let downloadedIds = await STTDownloadCoordinator.shared
                .downloadedBackendIds(language: engine.currentLanguage)
            let fractions = await STTDownloadCoordinator.shared.inFlightFractions()
            let backends = STTBackendID.allCases.map { backend in
                backendInfo(
                    for: backend,
                    active: active,
                    activeLoaded: activeLoaded,
                    downloadedIds: downloadedIds,
                    downloadFractions: fractions
                )
            }
            return try WireResponse.json(STTBackendsResponse(
                backends: backends,
                activeId: active.rawValue
            ))
        }
    }

    private static func setEngineEndpoint(
        onBackendChanged: (@Sendable (STTBackendID) async -> Void)?
    ) -> Endpoint {
        Endpoint(EndpointSpecs.sttSetEngine) { request in
            let body: LegacySTTSetBackendRequest
            do {
                body = try JSONDecoder().decode(LegacySTTSetBackendRequest.self, from: request.body)
            } catch {
                throw WireError.invalidRequest(error)
            }
            let resolvedID = try body.resolveBackendID()
            guard let backend = STTBackendID(rawValue: resolvedID) else {
                let available = STTBackendID.allCases.map(\.rawValue).joined(separator: ", ")
                throw WireError(
                    status: 400,
                    code: "invalid_model",
                    message: "Unknown engine '\(resolvedID)'. Available: \(available)"
                )
            }
            let engine = YoozSTTEngine.shared
            await engine.setBackend(backend)
            await onBackendChanged?(backend)
            let activeLoaded = await engine.isCurrentBackendLoaded()
            return try WireResponse.json(backendInfo(
                for: engine.currentBackend,
                active: engine.currentBackend,
                activeLoaded: activeLoaded
            ))
        }
    }

    private static func languagesEndpoint() -> Endpoint {
        Endpoint(EndpointSpecs.sttLanguages) { _ in
            let sttBundled = await ModuleRegistry.shared.isBundled("stt")
            let appleBundled = await ModuleRegistry.shared.isBundled("apple_stt")
            guard sttBundled || appleBundled else {
                return try WireResponse.moduleNotBundled("stt")
            }
            let infos = YoozSTTEngine.shared.availableLanguages.map {
                STTLanguageInfo(
                    code: $0.rawValue,
                    name: $0.displayName,
                    implemented: $0.isImplemented,
                    family: $0.modelFamily.rawValue
                )
            }
            return try WireResponse.json(STTLanguagesResponse(languages: infos))
        }
    }

    private static func statusEndpoint(appleSTT: AppleSTTBridge?) -> Endpoint {
        Endpoint(EndpointSpecs.sttStatus) { _ in
            let engine = YoozSTTEngine.shared
            if engine.currentBackend == .appleSTT {
                guard appleSTT != nil, await ModuleRegistry.shared.isBundled("apple_stt") else {
                    return try WireResponse.moduleNotBundled("apple_stt")
                }
            } else {
                guard await ModuleRegistry.shared.isBundled("stt") else {
                    return try WireResponse.moduleNotBundled("stt")
                }
            }
            return try WireResponse.json(try await currentSTTStatus(appleSTT: appleSTT))
        }
    }

    private static func loadEndpoint(appleSTT: AppleSTTBridge?) -> Endpoint {
        Endpoint(EndpointSpecs.sttLoad) { request in
            let engine = YoozSTTEngine.shared
            if engine.currentBackend != .appleSTT {
                guard await ModuleRegistry.shared.isBundled("stt") else {
                    return try WireResponse.moduleNotBundled("stt")
                }
            }
            let body: STTLoadRequest
            do {
                body = try JSONDecoder().decode(STTLoadRequest.self, from: request.body)
            } catch {
                throw WireError.invalidRequest(error)
            }
            let allowFetch = body.allowFetch ?? true
            let wait = request.waitQueryFlag

            switch engine.currentBackend {
            case .appleSTT:
                guard let appleSTT, await ModuleRegistry.shared.isBundled("apple_stt") else {
                    return try WireResponse.moduleNotBundled("apple_stt")
                }
                try await appleSTT.load(body.language)
                return try WireResponse.json(try await appleSTT.status())

            case .qwen3ASRPreview:
                let language = try parseSTTLanguage(body.language)
                guard STTBackendID.qwen3ASRPreview.supportedLanguages.contains(language) else {
                    throw WireError(
                        status: 400,
                        code: "language_not_supported",
                        message: "Language '\(body.language)' is not supported by Qwen3-ASR"
                    )
                }
                let targetDir = Qwen3ASRModelFetcher.defaultModelDir.standardizedFileURL
                let task = await engine.enqueueLoad(
                    language: language,
                    loadKey: YoozSTTEngine.qwen3CheckpointLoadKey(for: targetDir)
                ) {
                    try await runQwen3Load(
                        modelDir: targetDir,
                        language: language,
                        allowFetch: allowFetch
                    )
                }
                if wait {
                    try await awaitLoadOrWireError(
                        task,
                        deadlineSeconds: EngineConfig.modelLoadDeadlineSeconds,
                        fallbackCode: "stt_qwen3_failed"
                    )
                    return try WireResponse.json(STTStatus(
                        loaded: true,
                        language: language.rawValue,
                        streaming: false,
                        progress: nil,
                        state: .ready,
                        lastError: nil,
                        encoderBackend: engine.activeEncoderBackendLabel
                    ))
                }
                NSLog(
                    "STTEndpoints: Qwen3-ASR load dispatched fire-and-forget for %@; poll /v1/stt/status for completion",
                    language.rawValue
                )
                return try WireResponse.json(
                    STTStatus(
                        loaded: false,
                        language: language.rawValue,
                        streaming: false,
                        progress: nil,
                        state: .loading,
                        lastError: nil
                    ),
                    status: 202
                )

            case .parakeet, .fastConformer:
                let language = try parseSTTLanguage(body.language)
                guard language.isImplemented else {
                    throw WireError(
                        status: 400,
                        code: "language_not_implemented",
                        message: "Language '\(language.displayName)' is not yet implemented"
                    )
                }
                let task = await engine.enqueueLoad(language: language) {
                    try await engine.start(language: language, allowFetch: allowFetch)
                }
                if wait {
                    try await awaitLoadOrWireError(
                        task,
                        deadlineSeconds: EngineConfig.modelLoadDeadlineSeconds,
                        fallbackCode: "model_load_failed"
                    )
                    return try WireResponse.json(STTStatus(
                        loaded: true,
                        language: language.rawValue,
                        streaming: false,
                        progress: nil,
                        state: .ready,
                        lastError: nil,
                        encoderBackend: engine.activeEncoderBackendLabel
                    ))
                }
                NSLog(
                    "STTEndpoints: STT load dispatched fire-and-forget for %@; poll /v1/stt/status for completion",
                    language.rawValue
                )
                return try WireResponse.json(
                    STTStatus(
                        loaded: false,
                        language: language.rawValue,
                        streaming: false,
                        progress: nil,
                        state: .loading,
                        lastError: nil
                    ),
                    status: 202
                )
            }
        }
    }

    private static func batchEndpoint(
        appleSTT: AppleSTTBridge?,
        hooks: STTBatchHooks
    ) -> Endpoint {
        Endpoint(EndpointSpecs.sttBatch) { request in
            let arguments = try resolvedBatchCallArguments(from: request.body)
            let start = ContinuousClock.now
            let enterMessage = formatBatchEnterLogMessage(
                samplesCount: arguments.samples.count,
                mode: arguments.mode,
                languageCode: arguments.languageCode,
                aligned: arguments.aligned,
                context: arguments.context,
                biasingIntent: arguments.biasingIntent
            )
            emitLog(enterMessage, sink: hooks.logSink)
            await hooks.batchContextObserver?(arguments)

            let engine = YoozSTTEngine.shared
            // Read once: the backend that passes the `expectedBackend` check is
            // the one dispatched to, even if a switch lands in between.
            let activeBackend = engine.currentBackend
            if let expectedBackend = arguments.expectedBackend,
               expectedBackend != activeBackend.rawValue {
                throw WireError(
                    status: 409,
                    code: "backend_mismatch",
                    message: "Expected STT backend '\(expectedBackend)' but active backend is '\(activeBackend.rawValue)'"
                )
            }

            if let batchRunner = hooks.batchRunner {
                let response = try await batchRunner(arguments)
                let exitMessage = "stt.batch.exit chars=\(response.text.count) "
                    + "elapsedMs=\(start.duration(to: .now).millisecondsDouble) aligned=\(arguments.aligned)"
                emitLog(exitMessage, sink: hooks.logSink)
                return try WireResponse.json(response)
            }

            switch activeBackend {
            case .appleSTT:
                guard let appleSTT, await ModuleRegistry.shared.isBundled("apple_stt") else {
                    return try WireResponse.moduleNotBundled("apple_stt")
                }
                let response = try await appleSTT.batch(
                    arguments.samples,
                    arguments.languageCode,
                    arguments.aligned,
                    arguments.context
                )
                let exitMessage = "stt.batch.exit backend=apple_stt chars=\(response.text.count) "
                    + "elapsedMs=\(start.duration(to: .now).millisecondsDouble) aligned=\(arguments.aligned)"
                emitLog(exitMessage, sink: hooks.logSink)
                return try WireResponse.json(response)

            case .qwen3ASRPreview:
                guard await ModuleRegistry.shared.isBundled("stt") else {
                    return try WireResponse.moduleNotBundled("stt")
                }
                return try await handleQwen3Batch(
                    arguments: arguments,
                    start: start,
                    hooks: hooks
                )

            case .parakeet, .fastConformer:
                guard await ModuleRegistry.shared.isBundled("stt") else {
                    return try WireResponse.moduleNotBundled("stt")
                }
                guard arguments.language.isImplemented else {
                    throw WireError(
                        status: 400,
                        code: "language_not_implemented",
                        message: "Language '\(arguments.language.displayName)' is not yet implemented"
                    )
                }
                await engine.awaitWarmupIfNeeded(
                    deadlineSeconds: EngineConfig.modelLoadDeadlineSeconds
                )
                let loadTask = await engine.enqueueLoad(language: arguments.language) {
                    try await engine.start(language: arguments.language)
                }
                try await awaitLoadOrWireError(
                    loadTask,
                    deadlineSeconds: EngineConfig.modelLoadDeadlineSeconds,
                    fallbackCode: "model_load_failed"
                )

                let response: YoozEngineWire.TranscriptionResult
                do {
                    if arguments.aligned {
                        let result = try await engine.batchTranscribeAligned(
                            samples: arguments.samples,
                            mode: arguments.mode,
                            language: arguments.language,
                            context: arguments.context,
                            biasingIntent: arguments.biasingIntent
                        )
                        response = YoozEngineWire.TranscriptionResult(
                            text: result.text,
                            finalized: result.text,
                            draft: "",
                            language: arguments.languageCode,
                            tokens: result.tokens.map {
                                YoozEngineWire.AlignedToken(text: $0.text, start: $0.start, end: $0.end)
                            }
                        )
                    } else {
                        let result = try await engine.batchTranscribeText(
                            samples: arguments.samples,
                            mode: arguments.mode,
                            language: arguments.language,
                            context: arguments.context,
                            biasingIntent: arguments.biasingIntent
                        )
                        response = YoozEngineWire.TranscriptionResult(
                            text: result.text,
                            finalized: result.finalized,
                            draft: result.draft,
                            language: arguments.languageCode,
                            tokens: nil
                        )
                    }
                } catch YoozSTTError.notReady {
                    throw WireError(
                        status: 503,
                        code: "stt_not_loaded",
                        message: "STT model failed to load for language '\(arguments.languageCode)'"
                    )
                } catch {
                    throw WireError(
                        status: 500,
                        code: arguments.aligned ? "stt_aligned_failed" : "stt_batch_failed",
                        message: error.localizedDescription
                    )
                }
                let exitMessage = "stt.batch.exit chars=\(response.text.count) "
                    + "elapsedMs=\(start.duration(to: .now).millisecondsDouble) aligned=\(arguments.aligned)"
                emitLog(exitMessage, sink: hooks.logSink)
                return try WireResponse.json(response)
            }
        }
    }

    // MARK: - Shared Helpers

    /// Build the canonical picker row for an STT backend using consistent MiB
    /// sizing (`1_048_576`) across both transports.
    public static func backendInfo(
        for backend: STTBackendID,
        active: STTBackendID,
        activeLoaded: Bool,
        downloadedIds: Set<String> = [],
        downloadFractions: [String: Double] = [:]
    ) -> STTBackendInfo {
        let isActive = backend == active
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
            sizeBytes: backend.estimatedDownloadMB.map { Int64($0) * 1_048_576 },
            loadState: loadState,
            isActive: isActive,
            downloadProgress: downloadFractions[backend.rawValue],
            supportsBatch: backend.supportsBatch,
            supportsStreaming: backend.supportsStreaming,
            supportedLanguages: backend.supportedLanguages.map(\.rawValue)
        )
    }

    /// Snapshot current `STTStatus` atomically, filtering `1.0` progress out
    /// while materializing so neither transport freezes at "Downloading 100%".
    public static func currentSTTStatus(
        appleSTT: AppleSTTBridge?
    ) async throws -> STTStatus {
        let engine = YoozSTTEngine.shared
        if engine.currentBackend == .appleSTT {
            guard let appleSTT else {
                throw WireError(
                    status: 501,
                    code: "module_not_bundled",
                    message: "Module 'apple_stt' not bundled in this build variant (\(BuildVariant.current.rawValue))"
                )
            }
            return try await appleSTT.status()
        }
        guard await ModuleRegistry.shared.isBundled("stt") else {
            throw WireError(
                status: 501,
                code: "module_not_bundled",
                message: "Module 'stt' not bundled in this build variant (\(BuildVariant.current.rawValue))"
            )
        }
        let loaded = await engine.isCurrentBackendLoaded()
        let (rawProgress, engineState, engineError) = await MainActor.run {
            (engine.downloadProgress, engine.loadState, engine.lastLoadError)
        }
        let resolvedState: LoadState = loaded ? .ready : engineState
        return STTStatus(
            loaded: loaded,
            language: engine.currentLanguage.rawValue,
            streaming: engine.isStreaming,
            progress: loaded ? nil : (rawProgress > 0 && rawProgress < 1 ? rawProgress : nil),
            state: resolvedState,
            lastError: loaded ? nil : engineError,
            encoderBackend: loaded ? engine.activeEncoderBackendLabel : nil
        )
    }

    /// Decode `body` as `BatchSTTRequest` and resolve validated call arguments.
    public static func resolvedBatchCallArguments(from body: Data) throws -> BatchSTTCallArguments {
        let request: BatchSTTRequest
        do {
            request = try BatchSTTRequest.decodeWire(body)
        } catch {
            throw WireError.invalidRequest(error)
        }
        guard let language = STTLanguage.fromCode(request.language) else {
            throw WireError(
                status: 400,
                code: "invalid_language",
                message: "Unknown STT language '\(request.language)'"
            )
        }
        let mode = AudioMode(rawValue: request.mode) ?? .normal
        return BatchSTTCallArguments(
            samples: request.samples,
            language: language,
            languageCode: request.language,
            mode: mode,
            aligned: request.aligned == true,
            context: request.context?.validated(),
            biasingIntent: request.biasingIntent,
            expectedBackend: request.expectedBackend
        )
    }

    /// Format the redacted `stt.batch.enter` forensic line (counts + generation
    /// only, never raw hotwords or `domainHint`).
    public static func formatBatchEnterLogMessage(
        samplesCount: Int,
        mode: AudioMode,
        languageCode: String,
        aligned: Bool,
        context: STTContext?,
        biasingIntent: String? = nil
    ) -> String {
        let redactedContext = context?.description ?? "none"
        let intentTag: String
        switch biasingIntent {
        case nil:
            intentTag = "none"
        case BatchSTTRequest.enPTTFinalBiasingIntent:
            intentTag = BatchSTTRequest.enPTTFinalBiasingIntent
        case BatchSTTRequest.qwenBatchContextBiasingIntent:
            intentTag = BatchSTTRequest.qwenBatchContextBiasingIntent
        default:
            intentTag = "other"
        }
        return "stt.batch.enter samples=\(samplesCount) mode=\(mode.rawValue) "
            + "language=\(languageCode) aligned=\(aligned) intent=\(intentTag) context=\(redactedContext)"
    }

    private static func emitLog(_ message: String, sink: (@Sendable (String) -> Void)?) {
        sttForensicsLogger.log("\(message, privacy: .public)")
        sink?(message)
    }

    private static func parseSTTLanguage(_ code: String) throws -> STTLanguage {
        guard let language = STTLanguage.fromCode(code) else {
            throw WireError(
                status: 400,
                code: "invalid_language",
                message: "Unknown STT language '\(code)'"
            )
        }
        return language
    }

    // MARK: - Qwen3-ASR Load & Batch

    private static func handleQwen3Batch(
        arguments: BatchSTTCallArguments,
        start: ContinuousClock.Instant,
        hooks: STTBatchHooks
    ) async throws -> WireResponse {
        let language = arguments.language
        guard STTBackendID.qwen3ASRPreview.supportedLanguages.contains(language) else {
            throw WireError(
                status: 400,
                code: "language_not_supported",
                message: "Language '\(arguments.languageCode)' is not supported by Qwen3-ASR"
            )
        }
        guard !arguments.samples.isEmpty else {
            throw WireError(
                status: 400,
                code: "invalid_input",
                message: "Qwen3ASRPipeline.transcribe: pcm buffer is empty"
            )
        }

        let targetDir = Qwen3ASRModelFetcher.defaultModelDir.standardizedFileURL
        let isLoaded = await Qwen3ASRBackend.shared.isLoaded
        let loadedDir = await Qwen3ASRBackend.shared.currentModelDirectory?.standardizedFileURL
        let alreadyLoaded = isLoaded && loadedDir == targetDir
        if !alreadyLoaded {
            let loadTask = await YoozSTTEngine.shared.enqueueLoad(
                language: language,
                loadKey: YoozSTTEngine.qwen3CheckpointLoadKey(for: targetDir)
            ) {
                try await runQwen3Load(
                    modelDir: targetDir,
                    language: language,
                    allowFetch: false
                )
            }
            try await awaitLoadOrWireError(
                loadTask,
                deadlineSeconds: EngineConfig.modelLoadDeadlineSeconds,
                fallbackCode: "stt_qwen3_failed"
            )
        }

        let result: ParakeetResult
        if let qwen3BatchRunner = hooks.qwen3BatchRunner {
            do {
                result = try await qwen3BatchRunner(arguments.samples, language)
            } catch {
                throw mapSTTError(error, fallbackCode: "stt_qwen3_failed")
            }
        } else {
            guard await Qwen3ASRBackend.shared.isLoaded else {
                throw WireError(
                    status: 503,
                    code: "pipeline_not_loaded",
                    message: "Qwen3-ASR pipeline is not loaded; call /v1/stt/load before /v1/stt/batch."
                )
            }
            do {
                result = try await YoozSTTEngine.shared.batchTranscribeQwen3Throwing(
                    samples: arguments.samples,
                    language: language,
                    context: arguments.context,
                    biasingIntent: arguments.biasingIntent
                )
            } catch {
                throw mapSTTError(error, fallbackCode: "stt_qwen3_failed")
            }
        }

        let response = YoozEngineWire.TranscriptionResult(
            text: result.text,
            finalized: result.finalized,
            draft: result.draft,
            language: arguments.languageCode,
            tokens: arguments.aligned ? [] : nil
        )
        let exitMessage = "stt.batch.exit backend=qwen3_asr_preview chars=\(result.text.count) "
            + "elapsedMs=\(start.duration(to: .now).millisecondsDouble) aligned=\(arguments.aligned)"
        emitLog(exitMessage, sink: hooks.logSink)
        return try WireResponse.json(response)
    }

    /// Materialize (when `allowFetch` is true), validate tokenizer readiness,
    /// and load the Qwen3-ASR pipeline. Honors `YOOZ_QWEN3_ASR_DIR` overrides
    /// without overwriting them with the canonical checkpoint, and uses the
    /// single shared `Qwen3ASRModelFetcher.downloadWithProgress` helper.
    public static func runQwen3Load(
        modelDir: URL = Qwen3ASRModelFetcher.defaultModelDir,
        language: STTLanguage,
        allowFetch: Bool
    ) async throws {
        let engine = YoozSTTEngine.shared
        let fetcher = Qwen3ASRModelFetcher.shared
        let fm = FileManager.default
        let hasEnvOverride = ProcessInfo.processInfo.environment["YOOZ_QWEN3_ASR_DIR"] != nil

        if hasEnvOverride {
            let missingFiles = qwen3OverrideRequiredFiles.filter { fileName in
                var isDirectory: ObjCBool = false
                let path = modelDir.appendingPathComponent(fileName).path
                return !(fm.fileExists(atPath: path, isDirectory: &isDirectory) && !isDirectory.boolValue)
            }
            if !missingFiles.isEmpty {
                throw YoozSTTError.modelNotFound(
                    "YOOZ_QWEN3_ASR_DIR override at \(modelDir.path) is incomplete "
                        + "(missing: \(missingFiles.joined(separator: ", "))); "
                        + "refusing to fetch canonical checkpoint into override directory."
                )
            }
            try await Qwen3ASRTokenizerPrep.prepare(modelDir: modelDir)
        } else {
            let ready = await fetcher.isModelDirReady(modelDir)
            if !ready {
                if !allowFetch {
                    throw YoozSTTError.modelNotFound(
                        "Qwen3-ASR model not on disk and allow_fetch=false; "
                            + "bring the model directory into place first."
                    )
                }
                await engine.setDownloadProgress(0)
                try await fetcher.downloadWithProgress(
                    into: modelDir,
                    publishStep: 0.005,
                    maxFraction: 1.0
                ) { fraction in
                    await engine.setDownloadProgress(fraction)
                }
                await engine.setDownloadProgress(1.0)
            } else {
                try await Qwen3ASRTokenizerPrep.prepare(modelDir: modelDir)
            }
        }

        try await engine.start(language: language, allowFetch: allowFetch)
    }

    private static func awaitLoadOrWireError(
        _ task: Task<Void, Error>,
        deadlineSeconds: Double,
        fallbackCode: String = "model_load_failed"
    ) async throws {
        do {
            try await awaitLoadTask(task, deadlineSeconds: deadlineSeconds)
        } catch is LoadDeadlineExceeded {
            throw WireError(
                status: 504,
                code: "load_deadline_exceeded",
                message: "STT model load did not complete within \(Int(deadlineSeconds))s"
            )
        } catch {
            throw mapSTTError(error, fallbackCode: fallbackCode)
        }
    }

    /// Unified error mapper for STT load & Qwen3 batch paths, returning a typed
    /// `WireError` consumed identically by `APIServer` and `InProcessTransport`.
    public static func mapSTTError(
        _ error: Error,
        fallbackCode: String = "model_load_failed"
    ) -> WireError {
        if let wireError = error as? WireError {
            return wireError
        }
        if error is CancellationError {
            return WireError(status: 499, code: "cancelled", message: "Load cancelled")
        }
        if let asrError = error as? Qwen3ASRError {
            return mapQwen3ASRError(asrError)
        }
        if let failure = error as? FetchFailure {
            return mapFetchFailure(failure, message: failure.description)
        }
        if let download = error as? STTHFDownloadError {
            switch download {
            case .unsupportedLanguage(let language):
                return WireError(
                    status: 501,
                    code: "language_unmirrored",
                    message: download.errorDescription ?? "Language unmirrored: \(language.rawValue)"
                )
            }
        }
        if let cacheError = error as? HubCacheError {
            switch cacheError {
            case .cachedPathResolutionFailed:
                return WireError(
                    status: 404,
                    code: "model_not_cached",
                    message: cacheError.errorDescription
                        ?? "STT model not in HF cache; retry with allow_fetch=true."
                )
            default:
                return WireError(
                    status: 500,
                    code: "model_cache_error",
                    message: cacheError.errorDescription ?? "HF cache error"
                )
            }
        }
        if let httpError = error as? HTTPClientError {
            return mapHTTPClientError(httpError)
        }
        if let urlError = error as? URLError {
            return WireError(
                status: 502,
                code: "model_fetch_network_error",
                message: urlError.localizedDescription
            )
        }
        if let sttError = error as? YoozSTTError {
            switch sttError {
            case .languageNotSupported:
                return WireError(
                    status: 400,
                    code: "language_not_supported",
                    message: sttError.errorDescription ?? "Language not supported"
                )
            case .modelNotFound(let message):
                return WireError(status: 404, code: "model_not_found", message: message)
            case .notReady:
                return WireError(
                    status: 503,
                    code: "stt_not_loaded",
                    message: sttError.errorDescription ?? "STT model not loaded"
                )
            case .modelLoadFailed, .streamError:
                return WireError(
                    status: 500,
                    code: "model_load_failed",
                    message: sttError.errorDescription ?? "Load failed"
                )
            }
        }
        return WireError(
            status: 500,
            code: fallbackCode,
            message: error.localizedDescription
        )
    }

    private static func mapQwen3ASRError(_ asrError: Qwen3ASRError) -> WireError {
        switch asrError {
        case .invalidInput(let detail):
            return WireError(status: 400, code: "invalid_input", message: detail)
        case .invalidConfig(let detail):
            return WireError(
                status: 500, code: "model_config_invalid",
                message: "Qwen3 config invalid: \(detail)"
            )
        case .pipelineNotLoaded:
            return WireError(
                status: 503, code: "pipeline_not_loaded",
                message: "Qwen3 pipeline is not loaded; call /v1/stt/load before /v1/stt/batch."
            )
        case .fileNotFound, .noAudioTowerWeights:
            return WireError(status: 503, code: "model_not_loaded", message: asrError.description)
        case .malformedSafetensors, .missingTensor, .shapeMismatch, .dtypeMismatch, .unexpectedTensor:
            return WireError(status: 500, code: "model_load_failed", message: asrError.description)
        case .fetchFailed(let failure):
            return mapFetchFailure(failure, message: asrError.description)
        case .tokenizerValidationFailed(let detail):
            return WireError(status: 500, code: "tokenizer_validation_failed", message: detail)
        }
    }

    private static func mapFetchFailure(_ failure: FetchFailure, message: String) -> WireError {
        switch failure {
        case .httpStatus(let code, _):
            switch code {
            case 401:
                return WireError(status: 401, code: "model_fetch_unauthorized", message: message)
            case 404:
                return WireError(status: 404, code: "model_fetch_not_found", message: message)
            case 500..<600:
                return WireError(status: 502, code: "model_fetch_upstream_5xx", message: message)
            default:
                return WireError(status: 502, code: "model_fetch_failed", message: message)
            }
        case .checksumMismatch, .sizeMismatch:
            return WireError(status: 422, code: "model_corruption_detected", message: message)
        case .rangeIgnored:
            return WireError(status: 409, code: "model_fetch_resume_failed", message: message)
        case .manifestDecode:
            return WireError(status: 502, code: "model_manifest_invalid", message: message)
        case .other:
            return WireError(status: 500, code: "model_fetch_internal_error", message: message)
        case .transport:
            return WireError(status: 502, code: "model_fetch_failed", message: message)
        }
    }

    private static func mapHTTPClientError(_ httpError: HTTPClientError) -> WireError {
        switch httpError {
        case .responseError(let response, let detail):
            let body = "\(detail) (HTTP \(response.statusCode) for \(response.url?.absoluteString ?? "unknown"))"
            switch response.statusCode {
            case 401:
                return WireError(status: 401, code: "model_fetch_unauthorized", message: body)
            case 404:
                return WireError(status: 404, code: "model_fetch_not_found", message: body)
            case 500..<600:
                return WireError(status: 502, code: "model_fetch_upstream_5xx", message: body)
            default:
                return WireError(status: 502, code: "model_fetch_failed", message: body)
            }
        case .requestError(let detail), .unexpectedError(let detail):
            return WireError(status: 502, code: "model_fetch_failed", message: detail)
        case .decodingError(let response, let detail):
            return WireError(
                status: 502, code: "model_fetch_failed",
                message: "\(detail) (HTTP \(response.statusCode))"
            )
        }
    }
}
