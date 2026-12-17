// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import MLX
import YoozEngineWire

// MARK: - Runtime Configuration

/// Runtime configuration for Track C0 context-constrained second-pass span
/// rescoring (`SecondPassRescorer`).
///
/// Strictly behind `secondPassRescoringEnabled = false` by default during the
/// shootout (ENG-303 Decided Design). Can be enabled programmatically or via
/// `YOOZ_SECOND_PASS_RESCORING_ENABLED=1`.
public struct SecondPassRescoringConfig: Codable, Sendable, Equatable {
    /// Master default kill-switch (`false` during shootout).
    public static let defaultEnabled = false
    /// Default phonetic similarity retrieval threshold in `[0, 1]`.
    public static let defaultMinPhoneticSimilarity = 0.66
    /// Default minimum strictly-positive context-conditioned acoustic margin
    /// required before replacing a span (`acousticMargin > minAcousticMargin`).
    public static let defaultMinAcousticMargin: Float = 0.15
    /// Default length-normalized Internal Language Model (ILM) subtraction
    /// weight for HAT/ILME acoustic evidence estimation.
    public static let defaultILMWeight: Float = 0.25
    /// Default Bayesian contextual log-prior boost (in nats) for an explicit
    /// hotword in `STTContext.hotwords`. Always bounded by
    /// `maxJointLogProbDrop` so acoustically unsupported distractors are
    /// hard-rejected regardless of prior boost.
    public static let defaultContextPriorBoost: Float = 3.5
    /// Default maximum allowed raw transducer joint log-likelihood drop
    /// (`jointMargin >= -maxJointLogProbDrop`) so an acoustically unsupported
    /// candidate cannot win via ILM subtraction or contextual prior.
    public static let defaultMaxJointLogProbDrop: Float = 3.5
    /// Default positive raw joint log-likelihood margin required to override a
    /// non-isolated lowercase common-word homophone.
    public static let defaultHomophoneJointMargin: Float = 0.5
    /// Default local encoder window padding in frames on each side of a span.
    public static let defaultAcousticContextPadFrames = 2
    /// Default cap on candidate hotwords acoustically scored per triggered span.
    public static let defaultMaxCandidatesPerSpan = 3
    /// Conservative RMS floor below which audio is treated as digital silence
    /// and rescoring is suppressed (guarantees 0 empty-audio echoes).
    public static let defaultSilenceRMSThreshold: Float = 1e-4

    /// Master runtime flag (`secondPassRescoringEnabled`).
    public var secondPassRescoringEnabled: Bool
    /// Maximum number of hotwords indexed (`0...STTContext.maxHotwords`).
    public var maxHotwords: Int
    /// Minimum phonetic similarity in `[0, 1]` for candidate retrieval.
    public var minPhoneticSimilarity: Double
    /// Minimum strictly positive acoustic margin (`> minAcousticMargin`)
    /// required to apply a span replacement.
    public var minAcousticMargin: Float
    /// HAT/ILME length-normalized internal language model subtraction weight (`>= 0`).
    public var ilmWeight: Float
    /// Bayesian contextual log-prior boost (nats, `>= 0`) for explicit context hotwords.
    public var contextPriorBoost: Float
    /// Maximum raw joint log-prob drop allowed before hard rejection.
    public var maxJointLogProbDrop: Float
    /// Minimum raw joint margin required for non-isolated common-word homophones.
    public var homophoneJointMargin: Float
    /// Encoder frame padding on each side of the span window.
    public var acousticContextPadFrames: Int
    /// Maximum candidate hotwords scored per triggered span.
    public var maxCandidatesPerSpan: Int
    /// Audio RMS floor below which rescoring is suppressed.
    public var silenceRMSThreshold: Float
    /// When `true` (default), enforces `HomophoneGuard` to block unsupported
    /// isolated common-word homophone flips (`main`/`Maine`, `there`/`their`).
    public var protectIsolatedCommonHomophones: Bool

    public init(
        secondPassRescoringEnabled: Bool = SecondPassRescoringConfig.defaultEnabled,
        maxHotwords: Int = STTContext.maxHotwords,
        minPhoneticSimilarity: Double = SecondPassRescoringConfig.defaultMinPhoneticSimilarity,
        minAcousticMargin: Float = SecondPassRescoringConfig.defaultMinAcousticMargin,
        ilmWeight: Float = SecondPassRescoringConfig.defaultILMWeight,
        contextPriorBoost: Float = SecondPassRescoringConfig.defaultContextPriorBoost,
        maxJointLogProbDrop: Float = SecondPassRescoringConfig.defaultMaxJointLogProbDrop,
        homophoneJointMargin: Float = SecondPassRescoringConfig.defaultHomophoneJointMargin,
        acousticContextPadFrames: Int = SecondPassRescoringConfig.defaultAcousticContextPadFrames,
        maxCandidatesPerSpan: Int = SecondPassRescoringConfig.defaultMaxCandidatesPerSpan,
        silenceRMSThreshold: Float = SecondPassRescoringConfig.defaultSilenceRMSThreshold,
        protectIsolatedCommonHomophones: Bool = true
    ) {
        self.secondPassRescoringEnabled = secondPassRescoringEnabled
        self.maxHotwords = max(0, min(maxHotwords, STTContext.maxHotwords))
        self.minPhoneticSimilarity = min(1.0, max(0.0, minPhoneticSimilarity))
        self.minAcousticMargin = max(0.0, minAcousticMargin.isFinite ? minAcousticMargin : Self.defaultMinAcousticMargin)
        self.ilmWeight = max(0.0, min(1.0, ilmWeight.isFinite ? ilmWeight : Self.defaultILMWeight))
        self.contextPriorBoost = max(0.0, min(10.0, contextPriorBoost.isFinite ? contextPriorBoost : Self.defaultContextPriorBoost))
        self.maxJointLogProbDrop = max(0.0, maxJointLogProbDrop.isFinite ? maxJointLogProbDrop : Self.defaultMaxJointLogProbDrop)
        self.homophoneJointMargin = max(0.0, homophoneJointMargin.isFinite ? homophoneJointMargin : Self.defaultHomophoneJointMargin)
        self.acousticContextPadFrames = max(0, min(acousticContextPadFrames, 12))
        self.maxCandidatesPerSpan = max(1, min(maxCandidatesPerSpan, 10))
        self.silenceRMSThreshold = silenceRMSThreshold.isFinite ? max(0.0, silenceRMSThreshold) : Self.defaultSilenceRMSThreshold
        self.protectIsolatedCommonHomophones = protectIsolatedCommonHomophones
    }

    /// Resolve configuration from process environment variables.
    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> SecondPassRescoringConfig {
        var config = SecondPassRescoringConfig()
        if let raw = env["YOOZ_SECOND_PASS_RESCORING_ENABLED"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
            .lowercased() {
            switch raw {
            case "1", "true", "yes", "on":
                config.secondPassRescoringEnabled = true
            case "0", "false", "no", "off":
                config.secondPassRescoringEnabled = false
            default:
                break
            }
        }
        if let rawSim = env["YOOZ_C0_MIN_PHONETIC_SIM"], let v = Double(rawSim) {
            config.minPhoneticSimilarity = min(1.0, max(0.0, v))
        }
        if let rawMargin = env["YOOZ_C0_MIN_ACOUSTIC_MARGIN"], let v = Float(rawMargin), v.isFinite {
            config.minAcousticMargin = max(0.0, v)
        }
        if let rawILM = env["YOOZ_C0_ILM_WEIGHT"], let v = Float(rawILM), v.isFinite {
            config.ilmWeight = max(0.0, min(1.0, v))
        }
        if let rawPrior = env["YOOZ_C0_CONTEXT_PRIOR_BOOST"], let v = Float(rawPrior), v.isFinite {
            config.contextPriorBoost = max(0.0, min(10.0, v))
        }
        if let rawDrop = env["YOOZ_C0_MAX_JOINT_DROP"], let v = Float(rawDrop), v.isFinite {
            config.maxJointLogProbDrop = max(0.0, v)
        }
        return config
    }
}

// MARK: - Telemetry & Decision Records (Privacy-Safe)

/// Outcome classification for one evaluated span candidate.
public enum SpanRescoringOutcome: String, Codable, Sendable, Equatable {
    case accepted
    case rejectedInsufficientAcousticMargin = "rejected_insufficient_acoustic_margin"
    case rejectedExcessiveJointDrop = "rejected_excessive_joint_drop"
    case rejectedOverlapConflict = "rejected_overlap_conflict"
    case rejectedScoringUnavailable = "rejected_scoring_unavailable"
    case blockedIsolatedHomophone = "blocked_isolated_homophone"
    case blockedCommonHomophone = "blocked_common_homophone"
}

/// Decision audit record for a single phonetically retrieved candidate span.
///
/// Privacy: `CustomStringConvertible`, `CustomDebugStringConvertible`, and
/// `CustomReflectable` intentionally omit raw span text and hotword strings.
public struct SpanRescoringDecision: Sendable, Equatable, CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    public let wordRange: Range<Int>
    public let tokenRange: Range<Int>
    public let originalSpanText: String
    public let candidateHotword: String
    public let phoneticSimilarity: Double
    public let acousticMargin: Float?
    public let jointMargin: Float?
    public let originalJointLogProb: Float?
    public let originalILMLogProb: Float?
    public let candidateJointLogProb: Float?
    public let candidateILMLogProb: Float?
    public let outcome: SpanRescoringOutcome

    public init(
        wordRange: Range<Int>,
        tokenRange: Range<Int>,
        originalSpanText: String,
        candidateHotword: String,
        phoneticSimilarity: Double,
        acousticMargin: Float?,
        jointMargin: Float?,
        originalJointLogProb: Float? = nil,
        originalILMLogProb: Float? = nil,
        candidateJointLogProb: Float? = nil,
        candidateILMLogProb: Float? = nil,
        outcome: SpanRescoringOutcome
    ) {
        self.wordRange = wordRange
        self.tokenRange = tokenRange
        self.originalSpanText = originalSpanText
        self.candidateHotword = candidateHotword
        self.phoneticSimilarity = phoneticSimilarity
        self.acousticMargin = acousticMargin
        self.jointMargin = jointMargin
        self.originalJointLogProb = originalJointLogProb
        self.originalILMLogProb = originalILMLogProb
        self.candidateJointLogProb = candidateJointLogProb
        self.candidateILMLogProb = candidateILMLogProb
        self.outcome = outcome
    }

    public var accepted: Bool { outcome == .accepted }

    public var description: String {
        "SpanRescoringDecision(words: \(wordRange.lowerBound)..<\(wordRange.upperBound), "
            + "phoneticSim: \(String(format: "%.3f", phoneticSimilarity)), "
            + "acousticMargin: \(acousticMargin.map { String(format: "%.3f", $0) } ?? "nil"), "
            + "jointMargin: \(jointMargin.map { String(format: "%.3f", $0) } ?? "nil"), "
            + "outcome: \(outcome.rawValue))"
    }

    public var debugDescription: String { description }

    public var customMirror: Mirror {
        Mirror(
            self,
            children: [
                "wordRange": wordRange,
                "tokenRange": tokenRange,
                "phoneticSimilarity": phoneticSimilarity,
                "acousticMargin": acousticMargin as Any,
                "jointMargin": jointMargin as Any,
                "outcome": outcome.rawValue,
            ],
            displayStyle: .struct
        )
    }
}

/// Output of `SecondPassRescorer` carrying final text, tokens, and non-sensitive
/// trigger/latency/replacement telemetry.
///
/// Privacy: `CustomStringConvertible`, `CustomDebugStringConvertible`, and
/// `CustomReflectable` expose counts and timings only — never transcript text
/// or hotwords.
public struct SecondPassRescoringResult: Sendable, Equatable, CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
    public let text: String
    public let tokens: [AlignedToken]
    /// Whether second-pass phonetic retrieval triggered acoustic evaluation.
    public let triggered: Bool
    /// Whether rescoring was bypassed because audio RMS was below silence floor.
    public let suppressedForSilence: Bool
    /// Number of distinct word spans that triggered phonetic retrieval.
    public let candidateSpansEvaluated: Int
    /// Total `(span, hotword)` pairs scored acoustically.
    public let candidatesScored: Int
    /// Number of non-overlapping span replacements actually applied.
    public let replacementsApplied: Int
    /// Number of candidate flips blocked by `HomophoneGuard`.
    public let blockedHomophoneFlips: Int
    /// Wall-clock duration of the second-pass rescoring step in milliseconds.
    public let rescoringLatencyMs: Double
    /// Per-candidate decision trace.
    public let decisions: [SpanRescoringDecision]

    public var description: String {
        "SecondPassRescoringResult(triggered: \(triggered), "
            + "suppressedForSilence: \(suppressedForSilence), "
            + "spansEvaluated: \(candidateSpansEvaluated), "
            + "candidatesScored: \(candidatesScored), "
            + "replacements: \(replacementsApplied), "
            + "blockedHomophones: \(blockedHomophoneFlips), "
            + "latencyMs: \(String(format: "%.2f", rescoringLatencyMs)))"
    }

    public var debugDescription: String { description }

    public var customMirror: Mirror {
        Mirror(
            self,
            children: [
                "tokenCount": tokens.count,
                "triggered": triggered,
                "suppressedForSilence": suppressedForSilence,
                "candidateSpansEvaluated": candidateSpansEvaluated,
                "candidatesScored": candidatesScored,
                "replacementsApplied": replacementsApplied,
                "blockedHomophoneFlips": blockedHomophoneFlips,
                "rescoringLatencyMs": rescoringLatencyMs,
            ],
            displayStyle: .struct
        )
    }
}

/// Combined first-pass + Track C0 second-pass output from single-encode transcription.
public struct TranscribeAndRescoreOutput: Sendable {
    public let firstPass: TranscriptionResult
    public let rescored: SecondPassRescoringResult
    public let firstPassLatencyMs: Double
}

// MARK: - Second-Pass Rescorer (Track C0)

/// Track C0: Context-Constrained Second-Pass Span Rescorer.
///
/// Pipeline:
/// 1. Short-circuit with zero overhead when `secondPassRescoringEnabled == false`,
///    audio is digital silence, or `STTContext.hotwords` is empty.
/// 2. Use `PhoneticIndexer` strictly for candidate retrieval over word spans
///    reconstructed from Parakeet's first-pass `[AlignedToken]`.
/// 3. For triggered spans only, run local-window acoustic span rescoring via
///    `ParakeetTDTSpanScorer` (reusing already-computed Conformer encoder features)
///    or an injected `SpanAcousticScoring` test scorer.
/// 4. Enforce `HomophoneGuard` (0 unsupported isolated common-word homophone
///    flips) and require strictly positive acoustic margin before applying any
///    non-overlapping span replacement.
public enum SecondPassRescorer {

    /// Compute root-mean-square energy of 16 kHz PCM samples.
    public static func audioRMS(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        var sumSq: Double = 0
        for s in samples {
            let d = Double(s)
            sumSq += d * d
        }
        return Float(sqrt(sumSq / Double(samples.count)))
    }

    /// Run single-encode Parakeet transcription followed conditionally by
    /// Track C0 second-pass span rescoring.
    ///
    /// Computes mel spectrogram and Conformer encoder features ONCE, runs
    /// unmodified `model.tdtDecode(features:length:)` for the first pass, and
    /// reuses those exact encoder features for local-window TDT span rescoring
    /// only when enabled and phonetically triggered.
    public static func transcribeAndRescore(
        samples: [Float],
        model: ParakeetModel,
        context: STTContext?,
        config: SecondPassRescoringConfig = SecondPassRescoringConfig()
    ) -> TranscribeAndRescoreOutput {
        let rms = audioRMS(samples)
        let t0 = ContinuousClock.now
        let preprocessor = AudioPreprocessor(config: model.config.preprocessor)
        let mel = preprocessor.logMelSpectrogram(MLXArray(samples))
        let (features, lengths) = model.encoder(mel)
        eval(features, lengths)
        let totalFrames = Int(lengths[0].item(Int32.self))
        let tokens = model.tdtDecode(features: features, length: totalFrames)
        let firstPass = TranscriptionResult(tokens: tokens)
        let firstPassMs = elapsedMs(since: t0)

        let scorer = ParakeetTDTSpanScorer(
            model: model,
            encoderFeatures: features,
            totalFrames: totalFrames
        )

        let rescored = rescore(
            tokens: tokens,
            context: context,
            scorer: scorer,
            config: config,
            audioRMS: rms
        )
        return TranscribeAndRescoreOutput(
            firstPass: firstPass,
            rescored: rescored,
            firstPassLatencyMs: firstPassMs
        )
    }

    /// Run single-encode FastConformer (Arabic/Persian) transcription followed
    /// conditionally by Track C0 second-pass span rescoring.
    public static func transcribeAndRescore(
        samples: [Float],
        model: FastConformerModel,
        context: STTContext?,
        config: SecondPassRescoringConfig = SecondPassRescoringConfig()
    ) -> TranscribeAndRescoreOutput {
        let rms = audioRMS(samples)
        let t0 = ContinuousClock.now
        let preprocessor = AudioPreprocessor(config: model.config.preprocessor)
        let mel = preprocessor.logMelSpectrogram(MLXArray(samples))
        let (features, lengths) = model.encoder(mel)
        eval(features, lengths)
        let totalFrames = Int(lengths[0].item(Int32.self))
        let tokens = model.rnntDecode(features: features, length: totalFrames)
        let firstPass = TranscriptionResult(tokens: tokens)
        let firstPassMs = elapsedMs(since: t0)

        let scorer = ParakeetTDTSpanScorer(
            model: model,
            encoderFeatures: features,
            totalFrames: totalFrames
        )

        let rescored = rescore(
            tokens: tokens,
            context: context,
            scorer: scorer,
            config: config,
            audioRMS: rms
        )
        return TranscribeAndRescoreOutput(
            firstPass: firstPass,
            rescored: rescored,
            firstPassLatencyMs: firstPassMs
        )
    }

    /// Conditionally rescore first-pass `[AlignedToken]` output against
    /// `STTContext.hotwords` using `scorer` for acoustic verification.
    public static func rescore(
        tokens: [AlignedToken],
        context: STTContext?,
        scorer: any SpanAcousticScoring,
        config: SecondPassRescoringConfig = SecondPassRescoringConfig(),
        audioRMS: Float? = nil
    ) -> SecondPassRescoringResult {
        let startClock = ContinuousClock.now
        let rawText = tokens.map(\.text).joined().trimmingCharacters(in: .whitespaces)

        // 1. Runtime flag gate: default OFF during shootout.
        guard config.secondPassRescoringEnabled else {
            return passthroughResult(text: rawText, tokens: tokens, suppressedForSilence: false, start: startClock)
        }

        // 2. Digital silence guard: never hallucinate or echo hotwords on empty audio.
        if let rms = audioRMS, rms < config.silenceRMSThreshold {
            return passthroughResult(text: rawText, tokens: tokens, suppressedForSilence: true, start: startClock)
        }

        // 3. Sanitize context hotwords via STTContext.validated().
        guard !tokens.isEmpty,
              let sanitized = context?.validated().hotwords,
              !sanitized.isEmpty,
              config.maxHotwords > 0 else {
            return passthroughResult(text: rawText, tokens: tokens, suppressedForSilence: false, start: startClock)
        }

        let cappedHotwords = Array(sanitized.prefix(config.maxHotwords))
        let words = PhoneticIndexer.extractWordSpans(from: tokens)
        guard !words.isEmpty else {
            return passthroughResult(text: rawText, tokens: tokens, suppressedForSilence: false, start: startClock)
        }

        // 4. Phonetic candidate retrieval ONLY (never used directly to flip spans).
        let indexer = PhoneticIndexer(hotwords: cappedHotwords)
        let candidates = indexer.retrieveCandidates(
            words: words,
            minSimilarity: config.minPhoneticSimilarity,
            maxCandidatesPerSpan: config.maxCandidatesPerSpan
        )
        guard !candidates.isEmpty else {
            return passthroughResult(text: rawText, tokens: tokens, suppressedForSilence: false, start: startClock)
        }

        // 5. Acoustic verification over triggered spans.
        var evaluatedSpans: Set<Range<Int>> = []
        var candidatesScored = 0
        var blockedHomophones = 0
        var candidateDecisions: [SpanRescoringDecision] = []
        candidateDecisions.reserveCapacity(candidates.count)

        for cand in candidates {
            evaluatedSpans.insert(cand.wordRange)

            // Pre-scoring isolated common-word homophone block: in a 1-word
            // utterance, exact homophones (main/Maine, there/their) have zero
            // distinguishing acoustic evidence and must never be flipped.
            if config.protectIsolatedCommonHomophones,
               cand.isCommonWordHomophonePair,
               cand.isIsolatedUtterance {
                blockedHomophones += 1
                candidateDecisions.append(SpanRescoringDecision(
                    wordRange: cand.wordRange,
                    tokenRange: cand.tokenRange,
                    originalSpanText: cand.originalSpanText,
                    candidateHotword: cand.hotword,
                    phoneticSimilarity: cand.phoneticSimilarity,
                    acousticMargin: nil,
                    jointMargin: nil,
                    outcome: .blockedIsolatedHomophone
                ))
                continue
            }

            candidatesScored += 1
            let request = SpanScoringRequest(
                originalTokens: tokens,
                spanTokenRange: cand.tokenRange,
                candidateText: cand.hotword,
                startTime: cand.startTime,
                endTime: cand.endTime,
                ilmWeight: config.ilmWeight,
                contextPadFrames: config.acousticContextPadFrames
            )
            guard let comparison = scorer.scoreSpanCandidate(request) else {
                candidateDecisions.append(SpanRescoringDecision(
                    wordRange: cand.wordRange,
                    tokenRange: cand.tokenRange,
                    originalSpanText: cand.originalSpanText,
                    candidateHotword: cand.hotword,
                    phoneticSimilarity: cand.phoneticSimilarity,
                    acousticMargin: nil,
                    jointMargin: nil,
                    outcome: .rejectedScoringUnavailable
                ))
                continue
            }

            let jointMargin = comparison.jointMargin
            let acousticMargin = comparison.acousticMargin + config.contextPriorBoost
            let origJoint = comparison.originalScore.jointLogProb
            let origILM = comparison.originalScore.ilmLogProb
            let candJoint = comparison.candidateScore.jointLogProb
            let candILM = comparison.candidateScore.ilmLogProb

            // Post-scoring common-word homophone guard (in-sentence lowercase
            // common homophones like "Merge the main branch", "The chess queen").
            // Evaluated strictly on raw jointMargin (never boosted by context prior).
            if config.protectIsolatedCommonHomophones,
               HomophoneGuard.isBlockedIsolatedHomophoneFlip(
                   original: cand.originalSpanText,
                   candidate: cand.hotword,
                   isIsolatedUtterance: cand.isIsolatedUtterance,
                   rawJointMargin: jointMargin,
                   requiredHomophoneJointMargin: config.homophoneJointMargin
               ) {
                blockedHomophones += 1
                candidateDecisions.append(SpanRescoringDecision(
                    wordRange: cand.wordRange,
                    tokenRange: cand.tokenRange,
                    originalSpanText: cand.originalSpanText,
                    candidateHotword: cand.hotword,
                    phoneticSimilarity: cand.phoneticSimilarity,
                    acousticMargin: acousticMargin,
                    jointMargin: jointMargin,
                    originalJointLogProb: origJoint,
                    originalILMLogProb: origILM,
                    candidateJointLogProb: candJoint,
                    candidateILMLogProb: candILM,
                    outcome: .blockedCommonHomophone
                ))
                continue
            }

            // Guard against excessive raw transducer log-prob drop when ILM
            // subtraction is active.
            if jointMargin < -config.maxJointLogProbDrop {
                candidateDecisions.append(SpanRescoringDecision(
                    wordRange: cand.wordRange,
                    tokenRange: cand.tokenRange,
                    originalSpanText: cand.originalSpanText,
                    candidateHotword: cand.hotword,
                    phoneticSimilarity: cand.phoneticSimilarity,
                    acousticMargin: acousticMargin,
                    jointMargin: jointMargin,
                    originalJointLogProb: origJoint,
                    originalILMLogProb: origILM,
                    candidateJointLogProb: candJoint,
                    candidateILMLogProb: candILM,
                    outcome: .rejectedExcessiveJointDrop
                ))
                continue
            }

            // Require strictly positive acoustic margin (> config.minAcousticMargin).
            guard acousticMargin.isFinite, acousticMargin > config.minAcousticMargin else {
                candidateDecisions.append(SpanRescoringDecision(
                    wordRange: cand.wordRange,
                    tokenRange: cand.tokenRange,
                    originalSpanText: cand.originalSpanText,
                    candidateHotword: cand.hotword,
                    phoneticSimilarity: cand.phoneticSimilarity,
                    acousticMargin: acousticMargin,
                    jointMargin: jointMargin,
                    originalJointLogProb: origJoint,
                    originalILMLogProb: origILM,
                    candidateJointLogProb: candJoint,
                    candidateILMLogProb: candILM,
                    outcome: .rejectedInsufficientAcousticMargin
                ))
                continue
            }

            candidateDecisions.append(SpanRescoringDecision(
                wordRange: cand.wordRange,
                tokenRange: cand.tokenRange,
                originalSpanText: cand.originalSpanText,
                candidateHotword: cand.hotword,
                phoneticSimilarity: cand.phoneticSimilarity,
                acousticMargin: acousticMargin,
                jointMargin: jointMargin,
                originalJointLogProb: origJoint,
                originalILMLogProb: origILM,
                candidateJointLogProb: candJoint,
                candidateILMLogProb: candILM,
                outcome: .accepted
            ))
        }

        // 6. Non-overlapping span conflict resolution: pick highest acoustic
        //    margin first so overlapping windows never double-rewrite tokens.
        let provisionalAcceptedIndices = candidateDecisions.indices.filter {
            candidateDecisions[$0].outcome == .accepted
        }.sorted { lhs, rhs in
            let a = candidateDecisions[lhs]
            let b = candidateDecisions[rhs]
            let ma = a.acousticMargin ?? -.infinity
            let mb = b.acousticMargin ?? -.infinity
            if ma != mb { return ma > mb }
            if a.phoneticSimilarity != b.phoneticSimilarity {
                return a.phoneticSimilarity > b.phoneticSimilarity
            }
            return a.wordRange.lowerBound < b.wordRange.lowerBound
        }

        var claimedWords: Set<Int> = []
        var acceptedByStart: [Int: SpanRescoringDecision] = [:]

        for idx in provisionalAcceptedIndices {
            let decision = candidateDecisions[idx]
            let overlaps = decision.wordRange.contains { claimedWords.contains($0) }
            if overlaps {
                candidateDecisions[idx] = SpanRescoringDecision(
                    wordRange: decision.wordRange,
                    tokenRange: decision.tokenRange,
                    originalSpanText: decision.originalSpanText,
                    candidateHotword: decision.candidateHotword,
                    phoneticSimilarity: decision.phoneticSimilarity,
                    acousticMargin: decision.acousticMargin,
                    jointMargin: decision.jointMargin,
                    originalJointLogProb: decision.originalJointLogProb,
                    originalILMLogProb: decision.originalILMLogProb,
                    candidateJointLogProb: decision.candidateJointLogProb,
                    candidateILMLogProb: decision.candidateILMLogProb,
                    outcome: .rejectedOverlapConflict
                )
            } else {
                for w in decision.wordRange { claimedWords.insert(w) }
                acceptedByStart[decision.wordRange.lowerBound] = decision
            }
        }

        guard !acceptedByStart.isEmpty else {
            return SecondPassRescoringResult(
                text: rawText,
                tokens: tokens,
                triggered: true,
                suppressedForSilence: false,
                candidateSpansEvaluated: evaluatedSpans.count,
                candidatesScored: candidatesScored,
                replacementsApplied: 0,
                blockedHomophoneFlips: blockedHomophones,
                rescoringLatencyMs: elapsedMs(since: startClock),
                decisions: candidateDecisions
            )
        }

        // 7. Splice accepted replacements cleanly while preserving surrounding
        //    whitespace, punctuation, and token timing metadata.
        let (rebuiltText, rebuiltTokens) = applyReplacements(
            words: words,
            originalTokens: tokens,
            acceptedByStart: acceptedByStart
        )

        return SecondPassRescoringResult(
            text: rebuiltText,
            tokens: rebuiltTokens,
            triggered: true,
            suppressedForSilence: false,
            candidateSpansEvaluated: evaluatedSpans.count,
            candidatesScored: candidatesScored,
            replacementsApplied: acceptedByStart.count,
            blockedHomophoneFlips: blockedHomophones,
            rescoringLatencyMs: elapsedMs(since: startClock),
            decisions: candidateDecisions
        )
    }

    // MARK: - Helpers

    private static func passthroughResult(
        text: String,
        tokens: [AlignedToken],
        suppressedForSilence: Bool,
        start: ContinuousClock.Instant
    ) -> SecondPassRescoringResult {
        SecondPassRescoringResult(
            text: text,
            tokens: tokens,
            triggered: false,
            suppressedForSilence: suppressedForSilence,
            candidateSpansEvaluated: 0,
            candidatesScored: 0,
            replacementsApplied: 0,
            blockedHomophoneFlips: 0,
            rescoringLatencyMs: elapsedMs(since: start),
            decisions: []
        )
    }

    private static func applyReplacements(
        words: [DecodedWordSpan],
        originalTokens: [AlignedToken],
        acceptedByStart: [Int: SpanRescoringDecision]
    ) -> (String, [AlignedToken]) {
        var rebuiltParts: [String] = []
        rebuiltParts.reserveCapacity(words.count)
        var rebuiltTokens: [AlignedToken] = []
        rebuiltTokens.reserveCapacity(originalTokens.count)

        var wIdx = 0
        while wIdx < words.count {
            if let decision = acceptedByStart[wIdx] {
                let firstWord = words[decision.wordRange.lowerBound]
                let lastWord = words[decision.wordRange.upperBound - 1]
                let replacementRaw = firstWord.leadingWhitespace
                    + firstWord.leadingPunctuation
                    + decision.candidateHotword
                    + lastWord.trailingPunctuation
                rebuiltParts.append(replacementRaw)

                let spanStart = firstWord.startTime
                let spanDuration = max(0, lastWord.endTime - firstWord.startTime)
                let repID = originalTokens[decision.tokenRange.lowerBound].id
                rebuiltTokens.append(AlignedToken(
                    id: repID,
                    text: replacementRaw,
                    start: spanStart,
                    duration: spanDuration
                ))
                wIdx = decision.wordRange.upperBound
            } else {
                let word = words[wIdx]
                rebuiltParts.append(word.rawText)
                rebuiltTokens.append(contentsOf: originalTokens[word.tokenRange])
                wIdx += 1
            }
        }

        let text = rebuiltParts.joined().trimmingCharacters(in: .whitespaces)
        return (text, rebuiltTokens)
    }

    private static func elapsedMs(since start: ContinuousClock.Instant) -> Double {
        let d = start.duration(to: .now)
        return Double(d.components.seconds) * 1_000.0
            + Double(d.components.attoseconds) / 1e15
    }
}
