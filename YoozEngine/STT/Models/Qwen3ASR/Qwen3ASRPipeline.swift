// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import MLX
import MLXLMCommon
import MLXNN
import os.log
import YoozEngineWire

#if canImport(Tokenizers)
import Tokenizers
#endif

#if canImport(Qwen3ASRMelFrontend)
import Qwen3ASRMelFrontend
#endif

private let logger = Logger(
    subsystem: "live.yooz.engine",
    category: "Qwen3ASRPipeline"
)

// MARK: - Public output types

/// Result of a single transcription pass.
public struct Qwen3ASRTranscription: Sendable, Equatable {
    /// Decoded text (without the `language X<asr_text>` prefix).
    public let text: String
    /// Auto-detected (or supplied) language label, e.g. `English`,
    /// `Persian`, `Arabic`. Lower-case names are normalized to the
    /// canonical model label when present in `supportLanguages`.
    public let language: String
    /// Generated token IDs (post the `<asr_text>` separator).
    public let generatedTokens: [Int]
    /// Number of audio tokens consumed from the encoder output.
    public let numAudioTokens: Int
    /// End-to-end wall time including encode + prefill + generation.
    public let totalSeconds: Double

    public init(
        text: String,
        language: String,
        generatedTokens: [Int],
        numAudioTokens: Int,
        totalSeconds: Double
    ) {
        self.text = text
        self.language = language
        self.generatedTokens = generatedTokens
        self.numAudioTokens = numAudioTokens
        self.totalSeconds = totalSeconds
    }
}

// MARK: - Pipeline

/// End-to-end Qwen3-ASR transcription pipeline in pure Swift / MLX.
///
/// Owns:
///   - the mel frontend
///   - the audio_tower encoder
///   - the Qwen3 text decoder
///   - the HuggingFace tokenizer (loaded via `swift-transformers`)
///
/// Hides every MLX detail behind two entry points:
///   - `load(from:)` — construct from a checkpoint directory
///   - `transcribe(pcm:language:maxNewTokens:)` — full forward pass
///
/// The engine HTTP wiring calls `transcribe(...)` from the
/// `/v1/stt/batch` handler without ever touching MLX directly.
///
/// `@MainActor` is *not* applied here — the pipeline is meant to live
/// inside a dedicated STT actor in the engine (the way `MLXLLMBackend`
/// does for the LLM module). Callers that need cross-thread access
/// must wrap the instance themselves.
public final class Qwen3ASRPipeline {
    public let config: Qwen3ASRFullConfig
    public let modelDirectory: URL

    private let melFrontend: MelFrontend
    private let encoder: Qwen3AudioEncoder
    private let decoder: Qwen3ASRTextDecoder

    /// Fully-qualified to disambiguate from the Parakeet module's
    /// `Tokenizer` struct (the YoozEngine target imports both).
    private let tokenizer: any Tokenizers.Tokenizer

    /// Guarded `STTContext` prompt conditioning configuration.
    /// Off by default unless enabled programmatically or via
    /// `YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED`.
    public var contextPromptConfig: Qwen3ASRContextPromptConfig

    /// Test-only hook observing resolved per-call prompt conditioning inside
    /// `transcribe(...)` without mutating pipeline state. Nil in production.
    internal var promptObservationHook: (@Sendable (
        _ language: String?,
        _ effectiveConfig: Qwen3ASRContextPromptConfig,
        _ promptResult: Qwen3ASRContextPromptResult,
        _ echoFallbackUsed: Bool
    ) -> Void)?

    /// Runtime kill-switch for `STTContext` prompt conditioning in
    /// `systemContent`.
    public var qwenContextPromptingEnabled: Bool {
        get { contextPromptConfig.applyingOffOverride().enabled }
        set { contextPromptConfig.enabled = newValue }
    }

    /// EOS token IDs the loop stops at. Hard-coded to match the
    /// upstream `mlx_audio` reference (`151645 = <|im_end|>`,
    /// `151643 = <|endoftext|>`).
    static let eosTokenIDs: Set<Int> = [151_645, 151_643]

    /// Convenience entry point: load every component from a single
    /// HuggingFace-style checkpoint directory containing
    /// `config.json`, `tokenizer*.json`, `model.safetensors`, and the
    /// preprocessor metadata.
    public static func load(
        from directory: URL,
        contextPromptConfig: Qwen3ASRContextPromptConfig = .fromEnvironment()
    ) async throws -> Qwen3ASRPipeline {
        let configURL = directory.appendingPathComponent("config.json")
        guard FileManager.default.fileExists(atPath: configURL.path) else {
            throw Qwen3ASRError.fileNotFound(configURL)
        }
        let fullConfig = try Qwen3ASRFullConfig.load(from: configURL)

        let weightsURL = directory.appendingPathComponent(
            "model.safetensors"
        )
        guard FileManager.default.fileExists(atPath: weightsURL.path) else {
            throw Qwen3ASRError.fileNotFound(weightsURL)
        }

        let tokenizer = try await AutoTokenizer.from(modelFolder: directory)

        // Mel frontend defaults to Whisper's 128-bin, 25 ms window /
        // 10 ms hop, identical to the published preprocessor_config.
        let mel = MelFrontend(config: .qwen3ASR)

        let pipeline = Qwen3ASRPipeline(
            config: fullConfig,
            modelDirectory: directory,
            melFrontend: mel,
            tokenizer: tokenizer,
            contextPromptConfig: contextPromptConfig
        )

        try pipeline.loadWeights(from: weightsURL)
        return pipeline
    }

    /// Designated initializer. Builds untrained encoder + decoder
    /// modules; weights are applied separately via `loadWeights`.
    public init(
        config: Qwen3ASRFullConfig,
        modelDirectory: URL,
        melFrontend: MelFrontend,
        tokenizer: any Tokenizers.Tokenizer,
        contextPromptConfig: Qwen3ASRContextPromptConfig = .fromEnvironment()
    ) {
        self.config = config
        self.modelDirectory = modelDirectory
        self.melFrontend = melFrontend
        self.encoder = Qwen3AudioEncoder(config.audio)
        self.decoder = Qwen3ASRTextDecoder(config.text)
        self.tokenizer = tokenizer
        self.contextPromptConfig = contextPromptConfig
    }

    /// Test-only helper to install synthetic decoder weights on CPU without
    /// exposing `decoder` publicly.
    internal func updateDecoderParametersForTesting(
        _ parameters: ModuleParameters
    ) throws {
        try decoder.update(parameters: parameters, verify: .none)
        eval(decoder)
    }

    // MARK: - Weight loading

    /// Apply weights from a single safetensors file. Strips the
    /// `thinker.` prefix where present (some published checkpoints use
    /// it, others don't), routes `audio_tower.*` through the existing
    /// loader, and `model.*` into the decoder. Quantization is applied
    /// before the weight update so the decoder's Linear/Embedding
    /// layers are converted to their quantized variants in place.
    public func loadWeights(from url: URL) throws {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw Qwen3ASRError.fileNotFound(url)
        }

        let raw: [String: MLXArray]
        do {
            raw = try MLX.loadArrays(url: url)
        } catch {
            throw Qwen3ASRError.malformedSafetensors(
                url, String(describing: error)
            )
        }

        // 1) Strip optional `thinker.` prefix and split into audio /
        // text buckets.
        //
        // For tied-embedding checkpoints, `lm_head.*` is unused
        // (the decoder ties to `model.embed_tokens`). We feed those
        // keys into `textWeights` anyway and rely on the decoder's
        // `sanitize` step to drop them — keeping the bucket logic
        // straight rather than splitting a "drop-here vs drop-there"
        // decision across two places.
        var audioWeights: [String: MLXArray] = [:]
        var textWeights: [String: MLXArray] = [:]
        for (key, value) in raw {
            var k = key
            if k.hasPrefix("thinker.") {
                k = String(k.dropFirst("thinker.".count))
            }
            if k.hasPrefix("audio_tower.") {
                // Pass the full key through; the existing
                // `Qwen3SafetensorsLoader.applyAudioTowerWeights`
                // strips the `audio_tower.` prefix itself before the
                // parameter walk.
                audioWeights[k] = value
            } else if k.hasPrefix("model.") || k.hasPrefix("lm_head.") {
                // The decoder exposes `model` as a property; keeping
                // the original `model.*` (or `lm_head.*`) prefix lets
                // the MLXNN parameter walk line up with the
                // safetensors keys directly.
                textWeights[k] = value
            } else {
                // Unknown bucket — ignore but log so a future
                // checkpoint format change shows up in the engine log
                // rather than silently breaking parity.
                logger.notice(
                    "Qwen3ASRPipeline: ignoring unrecognized weight key \(k, privacy: .public)"
                )
            }
        }

        if audioWeights.isEmpty {
            throw Qwen3ASRError.noAudioTowerWeights(url)
        }

        // 2) Apply audio tower weights via the existing typed loader.
        try Qwen3SafetensorsLoader.applyAudioTowerWeights(
            audioWeights, to: encoder, sourceURL: url
        )

        // 3) Apply quantization to the text decoder before weight
        // update, mirroring MLXLMCommon.loadWeights. The filter only
        // returns a quantization tuple for layers that actually have
        // a `.scales` entry in the checkpoint — RMSNorms and other
        // non-quantizable modules return nil.
        let bits = config.quantBits
        let groupSize = config.quantGroupSize
        if let bits, let groupSize, bits > 0, groupSize > 0 {
            quantize(
                model: decoder,
                filter: { path, _ in
                    if textWeights["\(path).scales"] != nil {
                        return (
                            groupSize: groupSize,
                            bits: bits,
                            mode: QuantizationMode.affine
                        )
                    }
                    return nil
                }
            )
        }

        // 4) Drop tied lm_head weights, then apply.
        let sanitized = decoder.sanitize(weights: textWeights)
        let nested = ModuleParameters.unflattened(sanitized)
        try decoder.update(parameters: nested, verify: [.all])
        eval(decoder)
    }

    // MARK: - Public transcribe API

    /// Transcribe a 16 kHz mono PCM buffer.
    ///
    /// - Parameters:
    ///   - pcm: float samples in `[-1, 1]`. Must be 16 kHz mono.
    ///   - language: optional language hint (e.g. `English`, `Persian`,
    ///     `Arabic`). When `nil`, the model auto-detects via the
    ///     prefix `language X<asr_text>` it emits as the first tokens.
    ///   - maxNewTokens: cap on generated tokens (excludes the prompt).
    ///   - context: optional per-request contextual biasing metadata.
    ///     Ignored (producing a byte-identical `K=0` prompt) unless
    ///     `qwenContextPromptingEnabled` (or `contextPromptConfig.enabled`) is true.
    ///   - contextPromptConfig: optional per-call override for prompt conditioning
    ///     parameters (used by tests and ablation sweeps without mutating
    ///     pipeline state).
    /// - Returns: text + language + token IDs.
    public func transcribe(
        pcm: [Float],
        language: String? = nil,
        maxNewTokens: Int = 8_192,
        context: STTContext? = nil,
        contextPromptConfig overrideConfig: Qwen3ASRContextPromptConfig? = nil
    ) throws -> Qwen3ASRTranscription {
        let start = Date()

        guard !pcm.isEmpty else {
            throw Qwen3ASRError.invalidInput(
                "Qwen3ASRPipeline.transcribe: pcm buffer is empty"
            )
        }

        // 1) Mel features + attention mask -> audio_tower input.
        let mel = try melFrontend.computeFeatures(pcm: pcm, sampleRate: 16_000)
        let melArray = MLXArray(
            mel.features, [mel.numMelFilters, mel.numTotalFrames]
        )
        .expandedDimensions(axis: 0)  // (1, n_mels, n_frames)
        let attnMask = MLXArray(mel.attentionMask)
            .expandedDimensions(axis: 0)

        let audioFeatures = try encoder.forward(
            inputFeatures: melArray,
            featureAttentionMask: attnMask
        )
        eval(audioFeatures)

        let numAudioTokens = audioFeatures.dim(0)

        // 2) Build guarded system context (byte-identical "" when disabled,
        // K=0, empty, or digital silence) and decode.
        let effectivePromptConfig = (overrideConfig ?? contextPromptConfig).applyingOffOverride()
        let promptResult = buildContextPrompt(
            context: context,
            pcm: pcm,
            config: effectivePromptConfig
        )
        var decoded = try decode(
            audioFeatures: audioFeatures,
            language: language,
            maxNewTokens: maxNewTokens,
            systemContent: promptResult.systemContent
        )

        // 3) Empty-audio / prompt-echo verification guard: when a conditioned
        // transcript looks like a prompt echo, re-verify with an unconditioned
        // (K=0) decode reusing the already-computed `audioFeatures` (no audio
        // re-encoding). If the unconditioned model hears no speech, drop the
        // prompt echo cleanly.
        var echoFallbackUsed = false
        if effectivePromptConfig.enableEchoVerificationGuard, !promptResult.isEmpty {
            let suspicion = Qwen3ASRContextPromptBuilder.assessEchoSuspicion(
                transcript: decoded.text,
                promptResult: promptResult
            )
            if suspicion.isSuspected {
                let unconditioned = try decode(
                    audioFeatures: audioFeatures,
                    language: language,
                    maxNewTokens: maxNewTokens,
                    systemContent: ""
                )
                let decision = Qwen3ASRContextPromptBuilder.decideEchoFallback(
                    suspicion: suspicion,
                    conditionedText: decoded.text,
                    unconditionedText: unconditioned.text
                )
                switch decision {
                case .keepConditioned:
                    break
                case .useUnconditioned:
                    decoded = unconditioned
                    echoFallbackUsed = true
                case .useEmpty:
                    decoded = DecodedOutput(
                        text: "",
                        language: unconditioned.language,
                        contentTokens: [],
                        generatedCount: 0
                    )
                    echoFallbackUsed = true
                }
            }
        }

        let elapsed = Date().timeIntervalSince(start)
        promptObservationHook?(language, effectivePromptConfig, promptResult, echoFallbackUsed)
        let summary =
            "Qwen3ASRPipeline: \(pcm.count) samples, "
            + "\(String(format: "%.3f", elapsed))s, "
            + "\(decoded.generatedCount) gen tokens, lang=\(decoded.language), "
            + "ctxTerms=\(promptResult.includedTerms.count), "
            + "ctxTokens=\(promptResult.tokenCount), "
            + "echoGuard=\(echoFallbackUsed)"
        logger.debug("\(summary, privacy: .public)")

        return Qwen3ASRTranscription(
            text: decoded.text,
            language: decoded.language,
            generatedTokens: decoded.contentTokens,
            numAudioTokens: numAudioTokens,
            totalSeconds: elapsed
        )
    }

    private struct DecodedOutput {
        let text: String
        let language: String
        let contentTokens: [Int]
        let generatedCount: Int
    }

    private func decode(
        audioFeatures: MLXArray,
        language: String?,
        maxNewTokens: Int,
        systemContent: String
    ) throws -> DecodedOutput {
        let numAudioTokens = audioFeatures.dim(0)

        let promptIDs = try buildPromptTokenIDs(
            numAudioTokens: numAudioTokens,
            language: language,
            systemContent: systemContent
        )

        // Build the inputs_embeds tensor by looking up the prompt
        // and splicing the audio_tower hidden states into the
        // `<|audio_pad|>` slots.
        let promptArray = MLXArray(
            promptIDs.map { Int32($0) }
        ).expandedDimensions(axis: 0)
        let inputEmbeds = buildInputEmbeds(
            promptIDs: promptIDs,
            promptTensor: promptArray,
            audioFeatures: audioFeatures
        )

        // Greedy decode loop. `newCache` comes from the
        // `KVCacheDimensionProvider` extension and lives in MLXLMCommon.
        let cache: [MLXLMCommon.KVCache] = decoder.newCache(parameters: nil)
        var logits = decoder.callAsEmbeddings(inputEmbeds, cache: cache)
        eval(logits)

        var generated: [Int] = []
        generated.reserveCapacity(min(maxNewTokens, 256))
        var nextToken = greedyArgmax(lastTokenLogits: logits)

        while generated.count < maxNewTokens {
            if Self.eosTokenIDs.contains(nextToken) {
                break
            }
            generated.append(nextToken)

            // Feed the sampled token back; embed it via the same
            // (possibly quantized) embedding table used for the prompt.
            let tokenArr = MLXArray([Int32(nextToken)])
                .expandedDimensions(axis: 0)
            let stepEmbed = decoder.model.embedTokens(tokenArr)
            logits = decoder.callAsEmbeddings(stepEmbed, cache: cache)
            eval(logits)
            nextToken = greedyArgmax(lastTokenLogits: logits)
        }

        // Strip the language preamble: the model emits
        // `language <Lang>` <|asr_text|> <real text...>`.
        let (resolvedLanguage, contentTokens) = extractLanguageAndContent(
            tokens: generated,
            providedLanguage: language
        )
        let text = tokenizer.decode(
            tokens: contentTokens,
            skipSpecialTokens: true
        )
        .trimmingCharacters(in: .whitespacesAndNewlines)

        return DecodedOutput(
            text: text,
            language: resolvedLanguage,
            contentTokens: contentTokens,
            generatedCount: generated.count
        )
    }

    // MARK: - Internals (visible to tests)

    /// Build the guarded `systemContent` payload for `context` using this
    /// pipeline's tokenizer and model config.
    public func buildContextPrompt(
        context: STTContext?,
        pcm: [Float]? = nil,
        config overrideConfig: Qwen3ASRContextPromptConfig? = nil
    ) -> Qwen3ASRContextPromptResult {
        Qwen3ASRContextPromptBuilder.build(
            context: context,
            pcm: pcm,
            tokenizer: tokenizer,
            modelConfig: config,
            promptConfig: overrideConfig ?? contextPromptConfig
        )
    }

    /// Build the prompt token sequence the decoder expects:
    ///
    ///   `<|im_start|>system\n` [optional guarded `systemContent`] `<|im_end|>\n`
    ///   `<|im_start|>user\n<|audio_start|>` [audio_pad × N] `<|audio_end|><|im_end|>\n`
    ///   `<|im_start|>assistant\n` [optional `language X<asr_text>` prefix]
    ///
    /// When `systemContent` is empty (`""`, e.g. `K=0` or prompting disabled),
    /// the emitted prompt string and token sequence are byte-identical to the
    /// unconditioned Python reference.
    ///
    /// Returns the flat token ID list.
    func buildPromptTokenIDs(
        numAudioTokens: Int,
        language: String?,
        systemContent: String = ""
    ) throws -> [Int] {
        // Defense-in-depth: reject any raw reserved/special tokens in
        // `systemContent` even if a caller bypassed `Qwen3ASRContextPromptBuilder`.
        if !systemContent.isEmpty {
            if Qwen3ASRContextPromptBuilder.containsReservedTokenString(systemContent) {
                throw Qwen3ASRError.invalidInput(
                    "Qwen3ASRPipeline: systemContent contains a reserved token"
                )
            }
            let reservedIDs = Qwen3ASRContextPromptBuilder.reservedTokenIDs(
                tokenizer: tokenizer,
                modelConfig: config
            )
            let systemTokens = tokenizer.encode(
                text: systemContent, addSpecialTokens: false
            )
            if systemTokens.contains(where: { reservedIDs.contains($0) }) {
                throw Qwen3ASRError.invalidInput(
                    "Qwen3ASRPipeline: systemContent encoded to a reserved token ID"
                )
            }
        }

        let assistantPrefix: String
        if let language {
            let canonical = canonicalLanguageName(language)
            assistantPrefix = "language \(canonical)<asr_text>"
        } else {
            assistantPrefix = ""
        }

        let audioPadRun = String(
            repeating: "<|audio_pad|>", count: numAudioTokens
        )
        // Match the Python reference byte-for-byte when `systemContent` is "".
        // The exact form is:
        //   "<|im_start|>system\n{systemContent}<|im_end|>\n"
        //   "<|im_start|>user\n<|audio_start|>{pads}<|audio_end|><|im_end|>\n"
        //   "<|im_start|>assistant\n{prefix}"
        // with NO trailing newline after the prefix. Building it with
        // explicit `\n` interpolation avoids the trailing-newline trap
        // of multi-line Swift literals.
        let prompt =
            "<|im_start|>system\n\(systemContent)<|im_end|>\n"
            + "<|im_start|>user\n<|audio_start|>\(audioPadRun)"
            + "<|audio_end|><|im_end|>\n"
            + "<|im_start|>assistant\n\(assistantPrefix)"
        let tokens = tokenizer.encode(text: prompt, addSpecialTokens: false)

        // Sanity check the audio_pad count actually present.
        let padCount = tokens.filter { $0 == config.audioTokenId }.count
        guard padCount == numAudioTokens else {
            throw Qwen3ASRError.invalidInput(
                "Tokenizer emitted \(padCount) <|audio_pad|> tokens, "
                    + "expected \(numAudioTokens). Check the tokenizer "
                    + "config (special tokens must be registered)."
            )
        }

        // Verify chat/audio framing invariants were not altered by systemContent.
        let framingChecks: [(token: String, expected: Int)] = [
            ("<|im_start|>", 3),
            ("<|im_end|>", 2),
            ("<|audio_start|>", 1),
            ("<|audio_end|>", 1),
        ]
        for (token, expected) in framingChecks {
            guard let tokenID = tokenizer.convertTokenToId(token) else {
                throw Qwen3ASRError.invalidInput(
                    "Tokenizer is missing required special token \(token). "
                        + "Check the tokenizer config (special tokens must be registered)."
                )
            }
            let count = tokens.filter { $0 == tokenID }.count
            guard count == expected else {
                throw Qwen3ASRError.invalidInput(
                    "Prompt structure invariant violated: expected \(expected) \(token) tokens, got \(count)"
                )
            }
        }

        return tokens
    }

    /// Splice audio_tower hidden states into the prompt embedding
    /// sequence at every `<|audio_pad|>` position. The audio features
    /// are cast to the embedding dtype before substitution to match
    /// the Python reference exactly (otherwise bf16 + f32 mixing
    /// produces a small parity drift in the first few tokens).
    func buildInputEmbeds(
        promptIDs: [Int],
        promptTensor: MLXArray,
        audioFeatures: MLXArray
    ) -> MLXArray {
        let baseEmbeds = decoder.model.embedTokens(promptTensor)
        return Self.spliceAudioEmbeddings(
            baseEmbeds: baseEmbeds,
            promptIDs: promptIDs,
            audioTokenId: config.audioTokenId,
            audioFeatures: audioFeatures
        )
    }

    /// Contiguous segment concatenation that splices `audioFeatures` into
    /// `baseEmbeds` at `<|audio_pad|>` positions (`audioTokenId`).
    ///
    /// For the standard single `<|audio_pad|>` span this builds the 3-slice
    /// `MLX.concatenated([prefixEmbeds, audioCast, suffixEmbeds], axis: 0)`,
    /// and for leading, trailing, multi-span, or partial-pad inputs it emits
    /// one slice per contiguous run — avoiding per-token row stacking while
    /// preserving exact bit-identity with the reference loop.
    static func spliceAudioEmbeddings(
        baseEmbeds: MLXArray,
        promptIDs: [Int],
        audioTokenId: Int,
        audioFeatures: MLXArray
    ) -> MLXArray {
        // Find all audio_pad positions (Swift loop on host ints — the
        // prompt is short and this avoids a `.flatten().asType().asArray`
        // round-trip through MLX).
        let padIndices = promptIDs.enumerated().compactMap { idx, tok in
            tok == audioTokenId ? idx : nil
        }
        let maxAudio = audioFeatures.dim(0)
        if padIndices.isEmpty || maxAudio == 0 {
            return baseEmbeds
        }

        let audioCast = audioFeatures.asType(baseEmbeds.dtype)
        let seqLen = promptIDs.count
        let hiddenDim = baseEmbeds.dim(2)
        let flatBase = baseEmbeds.reshaped(seqLen, hiddenDim)

        var segments: [MLXArray] = []
        var textCursor = 0
        var audioCursor = 0
        var padPos = 0

        while padPos < padIndices.count && audioCursor < maxAudio {
            let spanStart = padIndices[padPos]
            if spanStart > textCursor {
                segments.append(flatBase[textCursor..<spanStart])
            }

            var spanLen = 1
            while padPos + spanLen < padIndices.count,
                  audioCursor + spanLen < maxAudio,
                  padIndices[padPos + spanLen] == spanStart + spanLen {
                spanLen += 1
            }

            let audioEnd = audioCursor + spanLen
            if audioCursor == 0 && audioEnd == maxAudio {
                segments.append(audioCast)
            } else {
                segments.append(audioCast[audioCursor..<audioEnd])
            }

            audioCursor = audioEnd
            textCursor = spanStart + spanLen
            padPos += spanLen
        }

        if textCursor < seqLen {
            segments.append(flatBase[textCursor..<seqLen])
        }

        let concatenated = segments.count == 1
            ? segments[0]
            : MLX.concatenated(segments, axis: 0)
        return concatenated.reshaped(1, seqLen, hiddenDim)
    }

    /// Pure host-side argmax over the last position of a logits
    /// tensor of shape `(batch, seqLen, vocab)`. The decoder's
    /// forward path always produces a non-empty logits tensor, so
    /// this never sees an empty argmax in practice; if it ever does,
    /// MLX's own `item(Int32.self)` precondition will surface a
    /// crash with the offending shape.
    func greedyArgmax(lastTokenLogits: MLXArray) -> Int {
        let lastSlice = lastTokenLogits[0, -1]  // (vocab,)
        let argmax = MLX.argMax(lastSlice, axis: -1)
        eval(argmax)
        return Int(argmax.item(Int32.self))
    }

    /// Strip the `language X<asr_text>` preamble Qwen3-ASR emits when
    /// `language: nil`. Returns `(language, contentTokens)`. When the
    /// caller supplied a language, we trust it and just slice off the
    /// `<asr_text>` separator if present.
    func extractLanguageAndContent(
        tokens: [Int],
        providedLanguage: String?
    ) -> (String, [Int]) {
        // Locate the <asr_text> separator (token id 151_704 in the
        // canonical tokenizer; resolved at runtime to stay correct
        // across tokenizer revisions).
        let asrTextId = tokenizer.convertTokenToId("<asr_text>")

        if let asrTextId, let cutPoint = tokens.firstIndex(of: asrTextId) {
            let preamble = Array(tokens[..<cutPoint])
            let body = Array(tokens[(cutPoint + 1)...])
            // Decode the preamble; extract the trailing language label
            // which sits after the literal "language ".
            let preambleText = tokenizer.decode(
                tokens: preamble, skipSpecialTokens: true
            )
            let language: String
            if let trimmed = preambleText
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .components(separatedBy: "language ")
                .last,
                !trimmed.isEmpty {
                language = canonicalLanguageName(trimmed)
            } else if let providedLanguage {
                language = canonicalLanguageName(providedLanguage)
            } else {
                language = "Unknown"
            }
            return (language, body)
        }

        // No <asr_text> seen — caller-supplied language wins;
        // otherwise fall back to "Unknown".
        let lang =
            providedLanguage.map { canonicalLanguageName($0) } ?? "Unknown"
        return (lang, tokens)
    }

    private func canonicalLanguageName(_ raw: String) -> String {
        let lowercased = raw.lowercased()
        for lang in config.supportLanguages where lang.lowercased() == lowercased {
            return lang
        }
        return raw
    }
}
