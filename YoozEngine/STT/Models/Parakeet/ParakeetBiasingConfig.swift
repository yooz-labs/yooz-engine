// Copyright 2026 Yooz Labs. All rights reserved.

import EngineCore
import Foundation

/// Runtime decoding mode for Track C2 Parakeet TDT contextual biasing.
///
/// Defaults strictly to `.off` (unbiased greedy TDT decoding unchanged until DEC-301).
public enum ParakeetBiasingMode: String, Codable, Sendable, Equatable {
    /// Unbiased greedy TDT decoding (production default).
    case off
    /// Track C2.1: Blank-guarded greedy biasing (never boosts blank; bounded eligibility).
    case blankGuardedGreedy = "c2_1"
    /// Track C2.2: Bounded time-synchronous completion-reward beam with EOS refund
    /// and retained unbiased hypothesis.
    case completionRewardBeam = "c2_2"
}

/// Sanitized runtime biasing context passed to Parakeet TDT decoding.
///
/// Implements redacted `CustomStringConvertible` so raw hotword strings are never logged.
public struct ParakeetBiasingContext: Sendable, Equatable, CustomStringConvertible {
    public let hotwords: [String]
    /// Optional RMS amplitude of the input audio used for digital silence suppression.
    public let audioRMS: Float?

    public init(hotwords: [String], audioRMS: Float? = nil) {
        self.hotwords = hotwords
        self.audioRMS = audioRMS
    }

    public var isEmpty: Bool {
        hotwords.isEmpty
    }

    public var description: String {
        let rmsText = audioRMS.map { String(format: "%.5f", $0) } ?? "nil"
        return "ParakeetBiasingContext(hotwordCount=\(hotwords.count), audioRMS=\(rmsText))"
    }

    /// Compute RMS amplitude of 16 kHz mono float PCM samples.
    public static func computeAudioRMS(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        var sumSq: Double = 0
        for s in samples {
            let d = Double(s)
            sumSq += d * d
        }
        return Float(sqrt(sumSq / Double(samples.count)))
    }
}

/// Runtime configuration for Parakeet TDT contextual biasing (Track C2).
///
/// All biasing stays behind explicit runtime flags with `.off` as the default.
public struct ParakeetBiasingConfig: Sendable, Equatable, CustomStringConvertible {
    /// Default runtime mode is strictly `.off` (DEC-301 / ENG-305).
    public static let defaultMode: ParakeetBiasingMode = .off

    /// Frozen DEC-301 / CP3 C2.2 parameter set for explicit EN Parakeet TDT v3
    /// final PTT batch opt-in (`biasingIntent = "en_ptt_final"`).
    ///
    /// Pins ENG-304's winning C2.2 hyperparameters verbatim: beam width 6,
    /// top-K nonblank 32, completion λ 2.4, potential β 1.2, blank/token
    /// margins 3.0/6.5, maximum acoustic drop 3.0, top-K durations 2,
    /// second-duration margin 1.5, and natural case variants enabled, while
    /// preserving retained unbiased hypothesis, length bounds, exact EOS refund,
    /// and the `0.0005` silence RMS guard.
    public static let frozenProductionC22 = ParakeetBiasingConfig(
        mode: .completionRewardBeam,
        silenceRMSThreshold: 0.0005,
        maxHotwords: 64,
        includeNaturalCaseVariants: true,
        minHotwordChars: 2,
        beamWidth: 6,
        topKNonBlank: 32,
        completionLambda: 2.4,
        potentialBeta: 1.2,
        maxPotentialDepth: 8,
        beamMaxBlankMargin: 3.0,
        beamMaxTokenMargin: 6.5,
        beamScorePruneMargin: 8.0,
        maxAcousticDropPerBiasedToken: 3.0,
        topKDurations: 2,
        secondDurationMargin: 1.5
    )

    /// Active biasing mode (`.off`, `.blankGuardedGreedy`, `.completionRewardBeam`).
    public var mode: ParakeetBiasingMode

    // MARK: - Shared Guards

    /// Suppress all biasing when audio RMS falls below this threshold (prevents empty-audio echoes).
    public var silenceRMSThreshold: Float

    /// Maximum number of hotwords compiled into the automaton (bounded latency/memory).
    public var maxHotwords: Int

    /// Include natural-cased (Title Case) pronunciation variants for ALL-CAPS phrases >= 4 letters
    /// (off by default unless C2.0 instrumentation demonstrates benefit).
    public var includeNaturalCaseVariants: Bool

    /// Minimum number of characters required for a hotword to enter the biasing trie.
    public var minHotwordChars: Int

    // MARK: - C2.1 Blank-Guarded Greedy Parameters

    /// Additive logit boost applied to eligible automaton continuation tokens in C2.1.
    public var greedyBoost: Float

    /// Maximum allowed `blankLogit - topNonBlankLogit` margin for C2.1 eligibility.
    /// If blank exceeds the top non-blank token by more than this margin, biasing is skipped.
    public var greedyMaxBlankMargin: Float

    /// Maximum allowed `topNonBlankLogit - candidateLogit` margin for C2.1 eligibility.
    /// Prevents forcing acoustically implausible tokens far below the acoustic top-1.
    public var greedyMaxTopTokenMargin: Float

    /// Optional rank cap (1-based among non-blank tokens) for C2.1 candidate eligibility.
    public var greedyMaxCandidateRank: Int

    // MARK: - C2.2 Time-Synchronous Completion-Reward Beam Parameters

    /// Maximum active hypotheses retained per frame (in addition to guaranteed unbiased hypothesis).
    public var beamWidth: Int

    /// Top-K non-blank acoustic tokens expanded per active hypothesis at each frame.
    public var topKNonBlank: Int

    /// Completion reward multiplier `λ` in `Δ_t = λ * R_complete(s, t) + Φ(s') - Φ(s)`.
    public var completionLambda: Float

    /// Per-step potential shaping coefficient `β` in `Φ(s) = β * min(depth(s), maxPotentialDepth)`.
    /// Invariant: `0 <= potentialBeta <= completionLambda` ensures non-negative completion steps.
    public var potentialBeta: Float

    /// Cap on depth used in `Φ(s)` and `R_complete` to avoid unbounded scaling on long phrases.
    public var maxPotentialDepth: Int

    /// Maximum allowed `blankLogProb - topNonBlankLogProb` for expanding automaton-boosted
    /// non-blank tokens in C2.2 (prevents speech hallucination on blank-dominated frames).
    public var beamMaxBlankMargin: Float

    /// Maximum allowed `topNonBlankLogProb - tokenLogProb` for automaton-targeted expansion in C2.2.
    public var beamMaxTokenMargin: Float

    /// Relative beam pruning threshold: prune biased hypotheses trailing the best hypothesis
    /// by more than `beamScorePruneMargin` log-prob units.
    public var beamScorePruneMargin: Float

    /// Maximum acoustic log-probability drop (compared to the retained unbiased hypothesis)
    /// that a winning biased hypothesis may incur per completed biased token.
    /// Set to `.infinity` to disable acoustic-drop veto.
    public var maxAcousticDropPerBiasedToken: Float

    /// Number of top durations expanded per non-blank transition (`1` or `2`).
    public var topKDurations: Int

    /// Minimum duration probability ratio (log-prob diff from argmax duration) required to
    /// expand a second duration branch when `topKDurations > 1`.
    public var secondDurationMargin: Float

    public init(
        mode: ParakeetBiasingMode = ParakeetBiasingConfig.defaultMode,
        silenceRMSThreshold: Float = 0.0005,
        maxHotwords: Int = 64,
        includeNaturalCaseVariants: Bool = false,
        minHotwordChars: Int = 2,
        greedyBoost: Float = 1.2,
        greedyMaxBlankMargin: Float = 1.5,
        greedyMaxTopTokenMargin: Float = 2.5,
        greedyMaxCandidateRank: Int = 16,
        beamWidth: Int = 6,
        topKNonBlank: Int = 32,
        completionLambda: Float = 2.4,
        potentialBeta: Float = 1.2,
        maxPotentialDepth: Int = 8,
        beamMaxBlankMargin: Float = 3.0,
        beamMaxTokenMargin: Float = 6.5,
        beamScorePruneMargin: Float = 8.0,
        maxAcousticDropPerBiasedToken: Float = 3.0,
        topKDurations: Int = 2,
        secondDurationMargin: Float = 1.5
    ) {
        self.mode = mode
        self.silenceRMSThreshold = silenceRMSThreshold
        self.maxHotwords = maxHotwords
        self.includeNaturalCaseVariants = includeNaturalCaseVariants
        self.minHotwordChars = minHotwordChars
        self.greedyBoost = greedyBoost
        self.greedyMaxBlankMargin = greedyMaxBlankMargin
        self.greedyMaxTopTokenMargin = greedyMaxTopTokenMargin
        self.greedyMaxCandidateRank = greedyMaxCandidateRank
        self.beamWidth = max(2, beamWidth)
        self.topKNonBlank = max(1, topKNonBlank)
        self.completionLambda = completionLambda
        self.potentialBeta = min(max(0, potentialBeta), max(0, completionLambda))
        self.maxPotentialDepth = max(1, maxPotentialDepth)
        self.beamMaxBlankMargin = beamMaxBlankMargin
        self.beamMaxTokenMargin = beamMaxTokenMargin
        self.beamScorePruneMargin = beamScorePruneMargin
        self.maxAcousticDropPerBiasedToken = maxAcousticDropPerBiasedToken
        self.topKDurations = max(1, min(topKDurations, 2))
        self.secondDurationMargin = secondDurationMargin
    }

    public var isEnabled: Bool {
        mode != .off
    }

    /// Build configuration from environment variables, defaulting strictly to `.off`.
    /// Unknown explicit mode values normalize to `.off`, and `YOOZ_ASR_BIASING_ENABLED=0`
    /// forces `.off`.
    public static func fromEnvironment(
        _ env: [String: String] = ProcessInfo.processInfo.environment
    ) -> ParakeetBiasingConfig {
        var cfg = ParakeetBiasingConfig()
        if EngineConfig.isASRBiasingVetoed(environment: env) {
            cfg.mode = .off
            return cfg
        }
        if let rawMode = env["YOOZ_PARAKEET_BIASING_MODE"]?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
            switch rawMode {
            case "c2_1", "c2.1", "greedy", "blank_guarded_greedy":
                cfg.mode = .blankGuardedGreedy
            case "c2_2", "c2.2", "beam", "completion_reward_beam":
                cfg.mode = .completionRewardBeam
            default:
                cfg.mode = .off
            }
        }
        if let v = env["YOOZ_PARAKEET_GREEDY_BOOST"].flatMap(Float.init) { cfg.greedyBoost = v }
        if let v = env["YOOZ_PARAKEET_GREEDY_MAX_BLANK_MARGIN"].flatMap(Float.init) { cfg.greedyMaxBlankMargin = v }
        if let v = env["YOOZ_PARAKEET_GREEDY_MAX_TOP_MARGIN"].flatMap(Float.init) { cfg.greedyMaxTopTokenMargin = v }
        if let v = env["YOOZ_PARAKEET_GREEDY_MAX_RANK"].flatMap(Int.init) { cfg.greedyMaxCandidateRank = v }
        if let v = env["YOOZ_PARAKEET_BEAM_WIDTH"].flatMap(Int.init) { cfg.beamWidth = max(2, v) }
        if let v = env["YOOZ_PARAKEET_BEAM_TOPK"].flatMap(Int.init) { cfg.topKNonBlank = max(1, v) }
        if let v = env["YOOZ_PARAKEET_COMPLETION_LAMBDA"].flatMap(Float.init) { cfg.completionLambda = v }
        if let v = env["YOOZ_PARAKEET_POTENTIAL_BETA"].flatMap(Float.init) {
            cfg.potentialBeta = min(max(0, v), max(0, cfg.completionLambda))
        }
        if let v = env["YOOZ_PARAKEET_BEAM_MAX_BLANK_MARGIN"].flatMap(Float.init) { cfg.beamMaxBlankMargin = v }
        if let v = env["YOOZ_PARAKEET_BEAM_MAX_TOKEN_MARGIN"].flatMap(Float.init) { cfg.beamMaxTokenMargin = v }
        if let v = env["YOOZ_PARAKEET_BEAM_PRUNE_MARGIN"].flatMap(Float.init) { cfg.beamScorePruneMargin = v }
        if let v = env["YOOZ_PARAKEET_MAX_ACOUSTIC_DROP"].flatMap(Float.init) { cfg.maxAcousticDropPerBiasedToken = v }
        if let v = env["YOOZ_PARAKEET_TOP_K_DURATIONS"].flatMap(Int.init) { cfg.topKDurations = max(1, min(v, 2)) }
        if let v = env["YOOZ_PARAKEET_SECOND_DUR_MARGIN"].flatMap(Float.init) { cfg.secondDurationMargin = v }
        if let v = env["YOOZ_PARAKEET_NATURAL_CASE_VARIANTS"]?.lowercased() {
            cfg.includeNaturalCaseVariants = (v == "1" || v == "true" || v == "yes")
        }
        return cfg
    }

    public var description: String {
        "ParakeetBiasingConfig(mode=\(mode.rawValue), greedyBoost=\(greedyBoost), "
            + "beamWidth=\(beamWidth), topK=\(topKNonBlank), lambda=\(completionLambda), "
            + "beta=\(potentialBeta))"
    }
}

/// Immutable request-local biasing plan resolved per batch transcription call.
/// Never stored on `ParakeetModel` or `YoozSTTEngine` across requests.
public struct ParakeetRequestBiasing: Sendable, Equatable {
    public let config: ParakeetBiasingConfig
    public let context: ParakeetBiasingContext

    public init(config: ParakeetBiasingConfig, context: ParakeetBiasingContext) {
        self.config = config
        self.context = context
    }
}
