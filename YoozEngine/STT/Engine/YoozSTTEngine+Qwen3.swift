// YoozSTTEngine+Qwen3.swift
// STTModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
#if canImport(Qwen3ASR)
    import Qwen3ASR
#endif

extension YoozSTTEngine {
    // MARK: - Qwen3 Backend

    /// Load the Qwen3-ASR pipeline for the given language. The
    /// pipeline auto-detects language at runtime, so the language
    /// parameter is mostly informational (recorded as
    /// `currentLanguage`). Requires the model directory to be ready
    /// on disk; callers run `Qwen3ASRModelFetcher` first if needed.
    func startQwen3Backend(language: STTLanguage) async throws {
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
            throw YoozSTTError.modelLoadFailed(msg)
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
}
