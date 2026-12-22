// YoozSTTEngine+BatchDecode.swift
// STTModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation
import MLX

extension YoozSTTEngine {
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
}
