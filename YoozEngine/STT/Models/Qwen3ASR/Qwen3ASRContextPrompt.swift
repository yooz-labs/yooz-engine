// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import YoozEngineWire

#if canImport(Tokenizers)
import Tokenizers
#endif

// MARK: - Prompt conditioning configuration

/// Prompt formatting strategies evaluated in the Track C1 contextual biasing
/// shootout (ENG-302).
public enum Qwen3ASRContextPromptStyle: String, Codable, Sendable, Equatable, CaseIterable {
    /// Minimal comma-separated vocabulary list (`"NEMAR, FastAPI, ClickHouse"`).
    /// Zero boilerplate overhead; maximizes terms within tight token budgets.
    case terseVocab = "terse_vocab"

    /// Priority-ranked vertical entity list (`"Vocabulary:\n1. NEMAR\n2. FastAPI"`).
    case rankedEntityList = "ranked_entity_list"

    /// Short domain prefix paired with terse comma-separated vocabulary
    /// (`"Domain: coding. FastAPI, JSON"`). Falls back to terse vocabulary when
    /// no sanitized `domainHint` is supplied.
    case shortDomainHint = "short_domain_hint"

    /// Parse environment / CLI aliases (`terseVocab` or `terse_vocab`, etc.).
    public static func parse(_ raw: String) -> Qwen3ASRContextPromptStyle? {
        let normalized = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        switch normalized.lowercased() {
        case "terse_vocab", "tersevocab", "terse":
            return .terseVocab
        case "ranked_entity_list", "rankedentitylist", "ranked":
            return .rankedEntityList
        case "short_domain_hint", "shortdomainhint", "domain_hint", "domain":
            return .shortDomainHint
        default:
            return nil
        }
    }
}

/// Runtime configuration for Qwen3-ASR `systemContent` contextual prompt
/// conditioning.
///
/// Off by default (`enabled = false`) until DEC-301 / ENG-305 promotes a
/// passing configuration. Callers can opt in via `qwenContextPromptingEnabled`
/// or the `YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED` environment variable.
public struct Qwen3ASRContextPromptConfig: Codable, Sendable, Equatable {
    /// Default runtime flag (`qwenContextPromptingEnabled`).
    public static let defaultEnabled = false
    /// Default hotword cap when conditioning is enabled.
    public static let defaultMaxHotwords = 20
    /// Default `systemContent` token budget when conditioning is enabled.
    public static let defaultMaxPromptTokens = 128
    /// Maximum character count preserved for `domainHint`.
    public static let maxDomainHintLength = 40
    /// Conservative RMS floor below which audio is treated as digital silence
    /// and context injection is suppressed to prevent empty-audio echoes.
    public static let defaultSilenceRMSThreshold: Float = 1e-4

    /// Frozen Track C1 contextual prompt-conditioning configuration for
    /// explicit per-request Qwen3-ASR batch opt-in
    /// (`biasingIntent = "qwen_batch_context"`).
    public static let frozenProductionC1 = Qwen3ASRContextPromptConfig(
        enabled: true,
        style: .terseVocab,
        maxHotwords: 20,
        maxPromptTokens: 128,
        silenceRMSThreshold: 1e-4,
        enableEchoVerificationGuard: true
    )

    /// Master runtime kill-switch (`qwenContextPromptingEnabled`).
    public var enabled: Bool
    /// Formatting strategy used to render sanitized context into `systemContent`.
    public var style: Qwen3ASRContextPromptStyle
    /// Maximum number of hotword terms considered (`0...STTContext.maxHotwords`).
    /// Setting `0` guarantees an empty `systemContent` (byte-identical `K=0`).
    public var maxHotwords: Int {
        didSet {
            let clamped = Self.clampMaxHotwords(maxHotwords)
            if maxHotwords != clamped { maxHotwords = clamped }
        }
    }
    /// Maximum tokenizer token budget for `systemContent`. Enforced via
    /// whole-term truncation (never slices a term mid-word or mid-token).
    public var maxPromptTokens: Int {
        didSet {
            let clamped = Self.clampMaxPromptTokens(maxPromptTokens)
            if maxPromptTokens != clamped { maxPromptTokens = clamped }
        }
    }
    /// Audio RMS floor below which context prompting is suppressed.
    /// Non-finite values are clamped back to `defaultSilenceRMSThreshold`.
    public var silenceRMSThreshold: Float {
        didSet {
            let clamped = Self.clampSilenceRMSThreshold(silenceRMSThreshold)
            if silenceRMSThreshold.bitPattern != clamped.bitPattern {
                silenceRMSThreshold = clamped
            }
        }
    }
    /// When true, transcripts that look like a verbatim prompt echo are
    /// cross-checked against an unconditioned (`K=0`) decode reusing the
    /// already-computed encoder features so empty/breathing audio never echoes
    /// injected hotwords.
    public var enableEchoVerificationGuard: Bool

    static func clampMaxHotwords(_ value: Int) -> Int {
        max(0, min(value, STTContext.maxHotwords))
    }

    static func clampMaxPromptTokens(_ value: Int) -> Int {
        max(0, min(value, 1_024))
    }

    static func clampSilenceRMSThreshold(_ value: Float) -> Float {
        value.isFinite ? max(0, value) : defaultSilenceRMSThreshold
    }

    public init(
        enabled: Bool = Qwen3ASRContextPromptConfig.defaultEnabled,
        style: Qwen3ASRContextPromptStyle = .terseVocab,
        maxHotwords: Int = Qwen3ASRContextPromptConfig.defaultMaxHotwords,
        maxPromptTokens: Int = Qwen3ASRContextPromptConfig.defaultMaxPromptTokens,
        silenceRMSThreshold: Float = Qwen3ASRContextPromptConfig.defaultSilenceRMSThreshold,
        enableEchoVerificationGuard: Bool = true
    ) {
        self.enabled = enabled
        self.style = style
        self.maxHotwords = Self.clampMaxHotwords(maxHotwords)
        self.maxPromptTokens = Self.clampMaxPromptTokens(maxPromptTokens)
        self.silenceRMSThreshold = Self.clampSilenceRMSThreshold(silenceRMSThreshold)
        self.enableEchoVerificationGuard = enableEchoVerificationGuard
    }

    public init(from decoder: any Swift.Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let enabled = try container.decode(Bool.self, forKey: .enabled)
        let style = try container.decode(Qwen3ASRContextPromptStyle.self, forKey: .style)
        let maxHotwords = try container.decode(Int.self, forKey: .maxHotwords)
        let maxPromptTokens = try container.decode(Int.self, forKey: .maxPromptTokens)
        let silenceRMSThreshold = try container.decode(Float.self, forKey: .silenceRMSThreshold)
        let enableEchoVerificationGuard = try container.decode(
            Bool.self,
            forKey: .enableEchoVerificationGuard
        )
        self.init(
            enabled: enabled,
            style: style,
            maxHotwords: maxHotwords,
            maxPromptTokens: maxPromptTokens,
            silenceRMSThreshold: silenceRMSThreshold,
            enableEchoVerificationGuard: enableEchoVerificationGuard
        )
    }

    /// Resolve runtime configuration from process environment variables.
    ///
    /// Recognized variables:
    /// - `YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED`: `1`/`true`/`yes` or `0`/`false`/`no`
    /// - `YOOZ_QWEN_CONTEXT_PROMPT_STYLE`: `terse_vocab`, `ranked_entity_list`, `short_domain_hint`
    /// - `YOOZ_QWEN_CONTEXT_MAX_HOTWORDS`: integer in `0...50`
    /// - `YOOZ_QWEN_CONTEXT_MAX_TOKENS`: integer in `0...1024`
    /// - `YOOZ_QWEN_CONTEXT_SILENCE_RMS`: float >= 0
    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> Qwen3ASRContextPromptConfig {
        var config = Qwen3ASRContextPromptConfig()
        if let rawEnabled = env["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() {
            switch rawEnabled {
            case "1", "true", "yes", "on":
                config.enabled = true
            case "0", "false", "no", "off":
                config.enabled = false
            default:
                break
            }
        }
        if let rawStyle = env["YOOZ_QWEN_CONTEXT_PROMPT_STYLE"],
           let parsed = Qwen3ASRContextPromptStyle.parse(rawStyle) {
            config.style = parsed
        }
        if let rawK = env["YOOZ_QWEN_CONTEXT_MAX_HOTWORDS"],
           let parsedK = Int(rawK.trimmingCharacters(in: .whitespacesAndNewlines)) {
            config.maxHotwords = max(0, min(parsedK, STTContext.maxHotwords))
        }
        if let rawCap = env["YOOZ_QWEN_CONTEXT_MAX_TOKENS"],
           let parsedCap = Int(rawCap.trimmingCharacters(in: .whitespacesAndNewlines)) {
            config.maxPromptTokens = max(0, min(parsedCap, 1_024))
        }
        if let rawRMS = env["YOOZ_QWEN_CONTEXT_SILENCE_RMS"],
           let parsedRMS = Float(rawRMS.trimmingCharacters(in: .whitespacesAndNewlines)),
           parsedRMS.isFinite {
            config.silenceRMSThreshold = Self.clampSilenceRMSThreshold(parsedRMS)
        }
        return config
    }

    private static func isExplicitlyOff(_ value: String?) -> Bool {
        guard let value else { return false }
        return ["0", "false", "no", "off"].contains(
            value.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        )
    }

    func applyingOffOverride(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Self {
        guard enabled,
              Self.isExplicitlyOff(environment["YOOZ_QWEN_CONTEXT_PROMPTING_ENABLED"])
              || Self.isExplicitlyOff(environment["YOOZ_ASR_BIASING_ENABLED"])
        else {
            return self
        }
        var disabled = self
        disabled.enabled = false
        return disabled
    }
}

/// Output of `Qwen3ASRContextPromptBuilder.build(...)` carrying the guarded
/// `systemContent` string and non-sensitive telemetry counts.
///
/// Privacy: `CustomStringConvertible`, `CustomDebugStringConvertible`, and
/// `CustomReflectable` expose counts only — never raw vocabulary terms or
/// `systemContent`.
public struct Qwen3ASRContextPromptResult: Sendable, Equatable, CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    public let systemContent: String
    public let includedTerms: [String]
    public let includedDomainHint: String?
    public let rejectedTermCount: Int
    public let truncatedTermCount: Int
    public let tokenCount: Int
    public let suppressedForSilence: Bool

    public static let empty = Qwen3ASRContextPromptResult(
        systemContent: "",
        includedTerms: [],
        includedDomainHint: nil,
        rejectedTermCount: 0,
        truncatedTermCount: 0,
        tokenCount: 0,
        suppressedForSilence: false
    )

    public var isEmpty: Bool { systemContent.isEmpty }

    public var description: String {
        "Qwen3ASRContextPromptResult(terms: \(includedTerms.count), "
            + "hasDomainHint: \(includedDomainHint != nil), "
            + "rejected: \(rejectedTermCount), "
            + "truncated: \(truncatedTermCount), "
            + "tokens: \(tokenCount), "
            + "suppressedForSilence: \(suppressedForSilence))"
    }

    public var debugDescription: String { description }

    public var customMirror: Mirror {
        Mirror(
            self,
            children: [
                "includedTermCount": includedTerms.count,
                "hasDomainHint": includedDomainHint != nil,
                "rejectedTermCount": rejectedTermCount,
                "truncatedTermCount": truncatedTermCount,
                "tokenCount": tokenCount,
                "suppressedForSilence": suppressedForSilence,
            ],
            displayStyle: .struct
        )
    }
}

// MARK: - Guarded builder

/// Sanitizes untrusted `STTContext` metadata into a guarded Qwen3-ASR
/// `systemContent` string that preserves:
///   1. Byte-identical `K=0` / disabled / empty prompts (`systemContent == ""`).
///   2. Zero reserved/special/control tokens (both string-level and token-ID-level).
///   3. Exact whole-term truncation under `maxPromptTokens` (never slices a term).
///   4. Digital-silence suppression to prevent empty-audio prompt echoes.
public enum Qwen3ASRContextPromptBuilder {

    /// All non-pipe added/special tokens present in the canonical Qwen3-ASR
    /// tokenizer (`tokenizer.json` IDs 151643...151704). Any pipe-delimited
    /// marker (`<|` or `|>`) is blocked separately so partial delimiters cannot
    /// be smuggled across term boundaries.
    static let explicitReservedLiterals: [String] = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|object_ref_start|>",
        "<|object_ref_end|>",
        "<|box_start|>",
        "<|box_end|>",
        "<|quad_start|>",
        "<|quad_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|vision_pad|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|fim_prefix|>",
        "<|fim_middle|>",
        "<|fim_suffix|>",
        "<|fim_pad|>",
        "<|repo_name|>",
        "<|file_sep|>",
        "<|audio_start|>",
        "<|audio_end|>",
        "<|audio_pad|>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<think>",
        "</think>",
        "<tts_pad>",
        "<tts_text_bos>",
        "<tts_text_eod>",
        "<tts_text_bos_single>",
        "<non_speech>",
        "<asr_text>",
    ] + (1...27).map { "<blank\($0)>" }

    /// Structural delimiter substrings that are never allowed inside
    /// `systemContent` (blocks both complete and split `<|...|>` tokens).
    static let forbiddenDelimiters: [String] = ["<|", "|>"]

    /// Lowercased set of explicit non-pipe reserved tags checked case-insensitively.
    private static let lowercasedExplicitTags: [String] = explicitReservedLiterals
        .filter { !$0.hasPrefix("<|") }
        .map { $0.lowercased() }

    /// Collect every reserved token ID recognized by `tokenizer` plus the
    /// model's configured audio and EOS token IDs.
    public static func reservedTokenIDs(
        tokenizer: any Tokenizers.Tokenizer,
        modelConfig: Qwen3ASRFullConfig
    ) -> Set<Int> {
        var ids: Set<Int> = Qwen3ASRPipeline.eosTokenIDs
        ids.insert(modelConfig.audioTokenId)
        ids.insert(modelConfig.audioStartTokenId)
        ids.insert(modelConfig.audioEndTokenId)
        for literal in explicitReservedLiterals {
            if let id = tokenizer.convertTokenToId(literal) {
                ids.insert(id)
            }
        }
        return ids
    }

    /// True if `text` contains any Qwen3-ASR reserved token delimiter or tag.
    public static func containsReservedTokenString(_ text: String) -> Bool {
        for delimiter in forbiddenDelimiters where text.contains(delimiter) {
            return true
        }
        let lower = text.lowercased()
        for tag in lowercasedExplicitTags where lower.contains(tag) {
            return true
        }
        return false
    }

    /// Compute the root-mean-square amplitude of a PCM buffer.
    public static func computeRMS(_ pcm: [Float]) -> Float {
        guard !pcm.isEmpty else { return 0 }
        var sumSq: Double = 0
        for sample in pcm {
            let v = Double(sample)
            sumSq += v * v
        }
        return Float(sqrt(sumSq / Double(pcm.count)))
    }

    /// True when the audio buffer falls below `rmsThreshold` (digital silence).
    public static func isDigitalSilence(_ pcm: [Float], rmsThreshold: Float) -> Bool {
        guard rmsThreshold > 0 else { return false }
        guard !pcm.isEmpty else { return true }
        return computeRMS(pcm) < rmsThreshold
    }

    /// Sanitize a single untrusted term or domain hint.
    ///
    /// Returns `nil` if the term contains any reserved token pattern, encodes
    /// to any reserved token ID, or becomes empty after control-character
    /// stripping and whitespace normalization.
    static func sanitizeUnit(
        _ raw: String,
        maxLength: Int,
        tokenizer: any Tokenizers.Tokenizer,
        reservedIDs: Set<Int>
    ) -> String? {
        if containsReservedTokenString(raw) {
            return nil
        }

        // Replace control/newline characters with spaces and collapse runs of
        // whitespace so a single term cannot inject fake chat lines or list items.
        var scalars: [UnicodeScalar] = []
        scalars.reserveCapacity(raw.unicodeScalars.count)
        var lastWasSpace = true
        for scalar in raw.unicodeScalars {
            let isNewlineOrTab =
                scalar == "\n" || scalar == "\r" || scalar == "\t"
                || scalar == "\u{2028}" || scalar == "\u{2029}"
            if isNewlineOrTab || CharacterSet.whitespacesAndNewlines.contains(scalar) {
                if !lastWasSpace {
                    scalars.append(" ")
                    lastWasSpace = true
                }
            } else if isASCIIOrLatinControl(scalar) {
                // Drop C0/C1 control characters while preserving Unicode
                // format characters such as Persian ZWNJ (U+200C) and ZWJ (U+200D).
                continue
            } else {
                scalars.append(scalar)
                lastWasSpace = false
            }
        }
        while scalars.last == " " {
            scalars.removeLast()
        }

        let cleaned = String(String.UnicodeScalarView(scalars))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleaned.isEmpty else { return nil }

        let bounded = cleaned.count > maxLength
            ? String(cleaned.prefix(maxLength)).trimmingCharacters(in: .whitespacesAndNewlines)
            : cleaned
        guard !bounded.isEmpty else { return nil }

        // Re-check after stripping control chars in case control chars were
        // interleaved inside a reserved delimiter (e.g. "<\0|im_end|>").
        if containsReservedTokenString(bounded) {
            return nil
        }

        // Token-level defense in depth (catches NFC normalization tricks).
        let encoded = tokenizer.encode(text: bounded, addSpecialTokens: false)
        if encoded.contains(where: { reservedIDs.contains($0) }) {
            return nil
        }

        return bounded
    }

    /// True for C0/C1 control scalars (U+0000...U+001F, U+007F...U+009F) and
    /// Unicode bidirectional override controls, excluding ZWNJ/ZWJ.
    private static func isASCIIOrLatinControl(_ scalar: UnicodeScalar) -> Bool {
        let v = scalar.value
        if v <= 0x1F || (v >= 0x7F && v <= 0x9F) {
            return true
        }
        // Reject bidi isolate/override controls that could spoof visual text.
        if (v >= 0x202A && v <= 0x202E) || (v >= 0x2066 && v <= 0x2069) {
            return true
        }
        return false
    }

    /// Lightweight assessment of whether a conditioned transcript looks like a
    /// prompt echo of `promptResult.systemContent` and therefore warrants an
    /// unconditioned (`K=0`) verification decode on the cached encoder features.
    public struct EchoSuspicion: Sendable, Equatable {
        public let isSuspected: Bool
        public let matchedTermCount: Int
        public let promptTokenCoverage: Double
        public let transcriptTokenCount: Int
    }

    /// Tokenize a string into lowercased alphanumeric/Unicode word tokens,
    /// splitting on Persian ZWNJ (U+200C) and folding Arabic/Persian kaf/yeh
    /// variants (`ي`->`ی`, `ك`->`ک`) so ZWNJ-spaced or script-variant echoes
    /// still match injected hotwords.
    private static func normalizedWordTokens(_ text: String) -> [String] {
        var tokens: [String] = []
        var current = ""
        for scalar in text.lowercased().unicodeScalars {
            let normalizedScalar: UnicodeScalar
            switch scalar.value {
            case 0x064A: // ARABIC LETTER YEH -> FARSI YEH
                normalizedScalar = "\u{06CC}"
            case 0x0643: // ARABIC LETTER KAF -> KEHEH
                normalizedScalar = "\u{06A9}"
            default:
                normalizedScalar = scalar
            }
            if CharacterSet.alphanumerics.contains(normalizedScalar) {
                current.unicodeScalars.append(normalizedScalar)
            } else if !current.isEmpty {
                tokens.append(current)
                current.removeAll(keepingCapacity: true)
            }
        }
        if !current.isEmpty {
            tokens.append(current)
        }
        return tokens
    }

    private static func containsSubsequence(_ haystack: [String], _ needle: [String]) -> Bool {
        guard !needle.isEmpty, needle.count <= haystack.count else { return false }
        let limit = haystack.count - needle.count
        for i in 0...limit {
            var match = true
            for j in 0..<needle.count where haystack[i + j] != needle[j] {
                match = false
                break
            }
            if match { return true }
        }
        return false
    }

    /// Inspect `transcript` against the injected `promptResult` to detect
    /// likely prompt echoes without touching normal speech.
    public static func assessEchoSuspicion(
        transcript: String,
        promptResult: Qwen3ASRContextPromptResult
    ) -> EchoSuspicion {
        guard !promptResult.isEmpty else {
            return EchoSuspicion(
                isSuspected: false,
                matchedTermCount: 0,
                promptTokenCoverage: 0,
                transcriptTokenCount: 0
            )
        }
        let hypTokens = normalizedWordTokens(transcript)
        guard !hypTokens.isEmpty else {
            return EchoSuspicion(
                isSuspected: false,
                matchedTermCount: 0,
                promptTokenCoverage: 0,
                transcriptTokenCount: 0
            )
        }

        var promptTokenSet: Set<String> = []
        var matchedTerms = 0
        for term in promptResult.includedTerms {
            let termTokens = normalizedWordTokens(term)
            guard !termTokens.isEmpty else { continue }
            promptTokenSet.formUnion(termTokens)
            if containsSubsequence(hypTokens, termTokens) {
                matchedTerms += 1
            }
        }
        var matchedDomainHint = false
        if let hint = promptResult.includedDomainHint {
            let hintTokens = normalizedWordTokens(hint)
            promptTokenSet.formUnion(hintTokens)
            promptTokenSet.insert("domain")
            if promptResult.includedTerms.isEmpty,
               !hintTokens.isEmpty,
               containsSubsequence(hypTokens, hintTokens) {
                matchedDomainHint = true
            }
        }
        promptTokenSet.insert("vocabulary")
        if promptResult.systemContent.hasPrefix("Vocabulary:\n") {
            for i in 1...max(1, promptResult.includedTerms.count) {
                promptTokenSet.insert("\(i)")
            }
            for word in ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"] {
                promptTokenSet.insert(word)
            }
        }

        let covered = hypTokens.filter { promptTokenSet.contains($0) }.count
        let coverage = Double(covered) / Double(hypTokens.count)

        let suspected =
            (matchedTerms >= 2 && coverage >= 0.5)
            || (matchedTerms >= 1 && hypTokens.count <= 4 && coverage >= 0.5)
            || (hypTokens.count >= 4 && coverage >= 0.85 && matchedTerms >= 1)
            || (matchedDomainHint && coverage >= 0.5)

        return EchoSuspicion(
            isSuspected: suspected,
            matchedTermCount: matchedTerms,
            promptTokenCoverage: coverage,
            transcriptTokenCount: hypTokens.count
        )
    }

    /// Action taken after cross-checking a suspected prompt echo against the
    /// unconditioned (`K=0`) decode on the same audio features.
    public enum EchoFallbackDecision: Sendable, Equatable {
        /// Keep the conditioned transcript (acoustic content corroborates speech).
        case keepConditioned
        /// Replace with the unconditioned (`K=0`) transcript.
        case useUnconditioned
        /// Suppress completely to empty text (unconditioned decode itself hit a
        /// degenerate silence/noise repetition loop).
        case useEmpty
    }

    /// True when `tokens` exhibit a degenerate greedy repetition loop
    /// (e.g. a single filler word repeated 5+ consecutive times or <35% unique
    /// tokens across 6+ words, as observed on non-speech noise/breathing).
    static func isDegenerateRepetition(_ tokens: [String]) -> Bool {
        guard tokens.count >= 5 else { return false }
        var runLength = 1
        for i in 1..<tokens.count {
            if tokens[i] == tokens[i - 1] {
                runLength += 1
                if runLength >= 5 { return true }
            } else {
                runLength = 1
            }
        }
        if tokens.count >= 6 {
            let uniqueRatio = Double(Set(tokens).count) / Double(tokens.count)
            if uniqueRatio < 0.35 {
                return true
            }
        }
        return false
    }

    /// Sørensen–Dice similarity over character bigrams (case-folded).
    static func characterBigramDice(_ lhs: String, _ rhs: String) -> Double {
        let a = Array(lhs.lowercased())
        let b = Array(rhs.lowercased())
        guard !a.isEmpty, !b.isEmpty else { return 0 }
        if a == b { return 1.0 }
        if a.count < 2 || b.count < 2 {
            return a == b ? 1.0 : 0.0
        }
        var countsA: [String: Int] = [:]
        for i in 0..<(a.count - 1) {
            let key = String([a[i], a[i + 1]])
            countsA[key, default: 0] += 1
        }
        var overlap = 0
        for i in 0..<(b.count - 1) {
            let key = String([b[i], b[i + 1]])
            if let remaining = countsA[key], remaining > 0 {
                overlap += 1
                countsA[key] = remaining - 1
            }
        }
        return Double(2 * overlap) / Double((a.count - 1) + (b.count - 1))
    }

    /// Decide whether to keep a suspected prompt-echo transcript, fall back to
    /// the unconditioned (`K=0`) verification decode, or return empty text.
    public static func decideEchoFallback(
        suspicion: EchoSuspicion,
        conditionedText: String,
        unconditionedText: String
    ) -> EchoFallbackDecision {
        guard suspicion.isSuspected else {
            return .keepConditioned
        }
        let uncondTokens = normalizedWordTokens(unconditionedText)
        if uncondTokens.isEmpty {
            return .useUnconditioned
        }
        if isDegenerateRepetition(uncondTokens) {
            return .useEmpty
        }
        let condJoined = normalizedWordTokens(conditionedText).joined(separator: " ")
        let uncondJoined = uncondTokens.joined(separator: " ")
        let similarity = characterBigramDice(condJoined, uncondJoined)

        // Suspected echo on silence/breathing where unconditioned heard an
        // unrelated 1-2 word noise filler (e.g. "The." vs "ClickHouse.",
        // "این." vs "کیشیناو." which share a single accidental bigram "ین"
        // for Dice = 0.25, or "Vocabulary: 1. ClickHouse" / "Domain: ...").
        // Genuine 1-word contextual fixes remain well above 0.35 (typically >= 0.50).
        if uncondTokens.count <= 2 && similarity < 0.35 {
            return .useUnconditioned
        }
        // Multi-term prompt echo where unconditioned heard either a tiny filler
        // or a semantically unrelated utterance.
        if suspicion.matchedTermCount >= 2 && suspicion.promptTokenCoverage >= 0.50 {
            if uncondTokens.count <= 2 || similarity < 0.35 {
                return .useUnconditioned
            }
        }
        return .keepConditioned
    }

    /// Convenience boolean wrapper used by tests.
    public static func shouldPreferUnconditioned(
        suspicion: EchoSuspicion,
        conditionedText: String = "",
        unconditionedText: String
    ) -> Bool {
        decideEchoFallback(
            suspicion: suspicion,
            conditionedText: conditionedText,
            unconditionedText: unconditionedText
        ) != .keepConditioned
    }

    /// Format a candidate `systemContent` string for the given style.
    static func format(
        terms: [String],
        domainHint: String?,
        style: Qwen3ASRContextPromptStyle
    ) -> String {
        switch style {
        case .terseVocab:
            guard !terms.isEmpty else { return "" }
            return terms.joined(separator: ", ")

        case .rankedEntityList:
            guard !terms.isEmpty else { return "" }
            let lines = terms.enumerated().map { idx, term in
                "\(idx + 1). \(term)"
            }
            return "Vocabulary:\n" + lines.joined(separator: "\n")

        case .shortDomainHint:
            switch (domainHint, terms.isEmpty) {
            case (let hint?, false):
                return "Domain: \(hint). " + terms.joined(separator: ", ")
            case (nil, false):
                return terms.joined(separator: ", ")
            case (let hint?, true):
                return "Domain: \(hint)."
            case (nil, true):
                return ""
            }
        }
    }

    /// Build a guarded `systemContent` payload for `Qwen3ASRPipeline`.
    ///
    /// Guarantees:
    /// - Returns `.empty` (`systemContent == ""`) whenever `promptConfig.enabled`
    ///   is `false`, `context == nil`, `promptConfig.maxHotwords == 0`,
    ///   `promptConfig.maxPromptTokens == 0`, or the audio is digital silence.
    /// - Rejects any term/hint containing reserved tokens (string or token-ID).
    /// - Enforces `maxPromptTokens` strictly by whole-term truncation.
    public static func build(
        context: STTContext?,
        pcm: [Float]? = nil,
        tokenizer: any Tokenizers.Tokenizer,
        modelConfig: Qwen3ASRFullConfig,
        promptConfig: Qwen3ASRContextPromptConfig
    ) -> Qwen3ASRContextPromptResult {
        guard promptConfig.enabled, let context else {
            return .empty
        }
        guard promptConfig.maxHotwords > 0, promptConfig.maxPromptTokens > 0 else {
            return .empty
        }

        if let pcm, isDigitalSilence(pcm, rmsThreshold: promptConfig.silenceRMSThreshold) {
            return Qwen3ASRContextPromptResult(
                systemContent: "",
                includedTerms: [],
                includedDomainHint: nil,
                rejectedTermCount: 0,
                truncatedTermCount: 0,
                tokenCount: 0,
                suppressedForSilence: true
            )
        }

        let validated = context.validated()
        let reservedIDs = reservedTokenIDs(tokenizer: tokenizer, modelConfig: modelConfig)

        var rejectedCount = 0
        var sanitizedDomainHint: String?
        if promptConfig.style == .shortDomainHint, let rawHint = validated.domainHint {
            let trimmedHint = rawHint.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmedHint.isEmpty {
                if let cleanHint = sanitizeUnit(
                    trimmedHint,
                    maxLength: Qwen3ASRContextPromptConfig.maxDomainHintLength,
                    tokenizer: tokenizer,
                    reservedIDs: reservedIDs
                ) {
                    sanitizedDomainHint = cleanHint
                } else {
                    rejectedCount += 1
                }
            }
        }

        var eligibleTerms: [String] = []
        var seenTerms: Set<String> = []
        if let rawTerms = validated.hotwords {
            eligibleTerms.reserveCapacity(min(rawTerms.count, promptConfig.maxHotwords))
            for raw in rawTerms {
                guard let clean = sanitizeUnit(
                    raw,
                    maxLength: STTContext.maxHotwordLength,
                    tokenizer: tokenizer,
                    reservedIDs: reservedIDs
                ) else {
                    rejectedCount += 1
                    continue
                }
                if seenTerms.insert(clean).inserted {
                    eligibleTerms.append(clean)
                }
            }
        }

        let cappedByK: [String]
        let kTruncated: Int
        if eligibleTerms.count > promptConfig.maxHotwords {
            cappedByK = Array(eligibleTerms.prefix(promptConfig.maxHotwords))
            kTruncated = eligibleTerms.count - promptConfig.maxHotwords
        } else {
            cappedByK = eligibleTerms
            kTruncated = 0
        }

        // Verify domain hint alone fits when no hotwords remain.
        if cappedByK.isEmpty {
            guard let hint = sanitizedDomainHint else {
                return Qwen3ASRContextPromptResult(
                    systemContent: "",
                    includedTerms: [],
                    includedDomainHint: nil,
                    rejectedTermCount: rejectedCount,
                    truncatedTermCount: kTruncated,
                    tokenCount: 0,
                    suppressedForSilence: false
                )
            }
            let candidate = format(terms: [], domainHint: hint, style: promptConfig.style)
            let tokens = tokenizer.encode(text: candidate, addSpecialTokens: false)
            if tokens.count <= promptConfig.maxPromptTokens,
               !tokens.contains(where: { reservedIDs.contains($0) }) {
                return Qwen3ASRContextPromptResult(
                    systemContent: candidate,
                    includedTerms: [],
                    includedDomainHint: hint,
                    rejectedTermCount: rejectedCount,
                    truncatedTermCount: kTruncated,
                    tokenCount: tokens.count,
                    suppressedForSilence: false
                )
            }
            return Qwen3ASRContextPromptResult(
                systemContent: "",
                includedTerms: [],
                includedDomainHint: nil,
                rejectedTermCount: rejectedCount,
                truncatedTermCount: kTruncated,
                tokenCount: 0,
                suppressedForSilence: false
            )
        }

        // Whole-term prefix packing under `maxPromptTokens`.
        var included: [String] = []
        included.reserveCapacity(cappedByK.count)
        var acceptedContent = ""
        var acceptedTokenCount = 0
        var tokenTruncated = 0

        for (index, term) in cappedByK.enumerated() {
            let nextTerms = included + [term]
            let candidate = format(
                terms: nextTerms,
                domainHint: sanitizedDomainHint,
                style: promptConfig.style
            )
            let tokens = tokenizer.encode(text: candidate, addSpecialTokens: false)
            if tokens.contains(where: { reservedIDs.contains($0) }) {
                // Boundary interaction produced a reserved token — reject term.
                rejectedCount += 1
                continue
            }
            if tokens.count > promptConfig.maxPromptTokens {
                tokenTruncated = cappedByK.count - index
                break
            }
            included = nextTerms
            acceptedContent = candidate
            acceptedTokenCount = tokens.count
        }

        // If no hotword fit alongside the domain hint, check whether the domain
        // hint alone fits cleanly without mid-word truncation.
        var finalDomainHint = included.isEmpty ? nil : sanitizedDomainHint
        if included.isEmpty, let hint = sanitizedDomainHint {
            let domainOnly = format(terms: [], domainHint: hint, style: promptConfig.style)
            let tokens = tokenizer.encode(text: domainOnly, addSpecialTokens: false)
            if tokens.count <= promptConfig.maxPromptTokens,
               !tokens.contains(where: { reservedIDs.contains($0) }) {
                acceptedContent = domainOnly
                acceptedTokenCount = tokens.count
                finalDomainHint = hint
            }
        }

        return Qwen3ASRContextPromptResult(
            systemContent: acceptedContent,
            includedTerms: included,
            includedDomainHint: finalDomainHint,
            rejectedTermCount: rejectedCount,
            truncatedTermCount: kTruncated + tokenTruncated,
            tokenCount: acceptedTokenCount,
            suppressedForSilence: false
        )
    }
}
