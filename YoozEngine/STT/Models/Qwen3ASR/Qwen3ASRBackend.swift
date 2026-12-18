// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import os.log
import YoozEngineWire

/// Singleton actor wrapping the `Qwen3ASRPipeline` so the engine
/// can hold one pipeline instance alive across many HTTP requests.
/// The pipeline itself is a `final class` carrying MLX state that is
/// not `Sendable`; isolating it inside an actor is the standard
/// pattern for non-Sendable native model state.
///
/// Lifecycle:
///   1. `prepare(modelDir:)` — verify the model directory is ready
///      (files present, tokenizer prepped). No network IO.
///   2. `ensureLoaded(modelDir:)` — lazy-load the pipeline. Repeated
///      calls with the same directory are no-ops.
///   3. `transcribe(pcm:language:)` — batch transcribe.
///   4. `unload()` — drop the pipeline, freeing MLX memory.
public actor Qwen3ASRBackend {

    // MARK: - Singleton

    public static let shared = Qwen3ASRBackend()

    // MARK: - State

    private let logger = Logger(
        subsystem: "live.yooz.engine",
        category: "Qwen3ASRBackend"
    )

    private var pipeline: Qwen3ASRPipeline?
    private var loadedDirectory: URL?
    /// Packaged CP3 keeps Qwen context prompting disabled by default (`false`).
    /// Direct `Qwen3ASRBackend.transcribe` and streaming callers may configure
    /// explicitly via `setContextPromptConfig(_:)`, subject to the
    /// `YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED=0` and `YOOZ_ASR_BIASING_ENABLED=0`
    /// off overrides; `YoozSTTEngine` batch paths always pass per-request overrides.
    private var contextPromptConfig: Qwen3ASRContextPromptConfig = Qwen3ASRContextPromptConfig()

    private init() {}

    // MARK: - Public surface

    /// Runtime kill-switch for `STTContext` prompt conditioning.
    /// Always returns `false` when `YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED` or
    /// `YOOZ_ASR_BIASING_ENABLED` is explicitly off.
    public var qwenContextPromptingEnabled: Bool {
        contextPromptConfig.applyingOffOverride().enabled
    }

    /// Current context prompt conditioning configuration.
    public var currentContextPromptConfig: Qwen3ASRContextPromptConfig {
        contextPromptConfig
    }

    /// Toggle `STTContext` prompt conditioning at runtime for direct
    /// `Qwen3ASRBackend.transcribe` and streaming callers (`YoozSTTEngine`
    /// batch paths use per-request overrides).
    public func setContextPromptingEnabled(_ enabled: Bool) {
        contextPromptConfig.enabled = enabled
        pipeline?.contextPromptConfig = contextPromptConfig
    }

    /// Update the full context prompt conditioning configuration at runtime
    /// for direct `Qwen3ASRBackend.transcribe` and streaming callers
    /// (`YoozSTTEngine` batch paths use per-request overrides).
    public func setContextPromptConfig(_ config: Qwen3ASRContextPromptConfig) {
        contextPromptConfig = config
        pipeline?.contextPromptConfig = config
    }

    /// Whether the backend has a pipeline loaded and ready to call.
    public var isLoaded: Bool {
        pipeline != nil
    }

    /// Directory the currently-loaded pipeline came from, if any.
    public var currentModelDirectory: URL? {
        loadedDirectory
    }

    /// Lazy-load the pipeline from `modelDir`. If a pipeline is
    /// already loaded from the same directory, returns immediately.
    /// If a pipeline is loaded from a different directory, the old
    /// one is unloaded first.
    public func ensureLoaded(modelDir: URL) async throws {
        if pipeline != nil,
           let loadedDirectory,
           loadedDirectory.standardizedFileURL == modelDir.standardizedFileURL {
            return
        }

        // Keep the hosting process alive through the load (engine#286):
        // no network here (weights are pre-fetched), but the cold
        // Metal/JIT compile runs from the detached warmup path with no
        // live client — same idle-exit hazard, same fix as
        // MLXLLMBackend.load's whole-load coverage.
        let keepAlive = ProcessInfo.processInfo.beginActivity(
            options: [.automaticTerminationDisabled, .suddenTerminationDisabled],
            reason: "Qwen3-ASR pipeline load"
        )
        defer { ProcessInfo.processInfo.endActivity(keepAlive) }

        // Different directory or nothing loaded — drop old, load new.
        if pipeline != nil {
            await unload()
        }

        logger.info("Loading Qwen3-ASR pipeline from \(modelDir.path, privacy: .public)")
        let loaded = try await Qwen3ASRPipeline.load(
            from: modelDir,
            contextPromptConfig: contextPromptConfig
        )
        self.pipeline = loaded
        self.loadedDirectory = modelDir
        logger.info("Qwen3-ASR pipeline ready")
    }

    /// Run the batch transcribe path. Throws
    /// `Qwen3ASRError.pipelineNotLoaded` if `ensureLoaded` hasn't been
    /// called yet. When `overridePromptConfig` (or the backend's own
    /// `qwenContextPromptingEnabled`) authorizes conditioning, sanitized
    /// `context` is conditioned via guarded `systemContent` without mutating
    /// shared backend configuration across calls.
    public func transcribe(
        pcm: [Float],
        language: String? = nil,
        maxNewTokens: Int = 8_192,
        context: STTContext? = nil,
        overridePromptConfig: Qwen3ASRContextPromptConfig? = nil
    ) throws -> Qwen3ASRTranscription {
        guard let pipeline else {
            throw Qwen3ASRError.pipelineNotLoaded
        }
        return try pipeline.transcribe(
            pcm: pcm,
            language: language,
            maxNewTokens: maxNewTokens,
            context: context,
            contextPromptConfig: overridePromptConfig ?? contextPromptConfig
        )
    }

    /// Test-only hook installing or clearing a synthetic `Qwen3ASRPipeline`
    /// (mirroring `YoozSTTEngine.installModelForTesting`) so headless unit
    /// tests can exercise `InProcessTransport` / `APIServer` -> `YoozSTTEngine`
    /// -> `Qwen3ASRBackend` -> `Qwen3ASRPipeline` on CPU without 3.5 GB weights.
    internal func installPipelineForTesting(
        _ testPipeline: Qwen3ASRPipeline?,
        modelDirectory: URL? = nil
    ) {
        pipeline = testPipeline
        loadedDirectory = testPipeline != nil ? modelDirectory : nil
    }

    /// Drop the pipeline and free MLX memory.
    /// - Returns: `true` if a pipeline was actually loaded and dropped, `false`
    ///   for a no-op. `YoozSTTEngine.setBackend` uses the return value to decide
    ///   whether to release this backend's `.stt` MLX residency, collapsing the
    ///   prior "check `isLoaded`, then `unload()`" into a single actor hop so a
    ///   concurrent load can't slip between the two and leak a registration.
    @discardableResult
    public func unload() async -> Bool {
        let hadPipeline = pipeline != nil
        if hadPipeline {
            logger.info("Unloading Qwen3-ASR pipeline")
        }
        pipeline = nil
        loadedDirectory = nil
        // Dropping the pipeline frees its weights; the buffers are returned to
        // the OS by `YoozSTTEngine`, which owns this backend's `.stt` MLX
        // residency and applies the cache-budget trim / flush AFTER awaiting
        // this `unload()` (see `YoozSTTEngine.setBackend`). This type can't call
        // `MLXResidency` itself — it is a separate SPM target with no EngineCore
        // dependency. The previous process-global `Memory.clearCache()` here
        // evicted a coexisting LLM's warm buffers; that cross-category stomp is
        // what the per-category residency budget removes.
        return hadPipeline
    }
}
