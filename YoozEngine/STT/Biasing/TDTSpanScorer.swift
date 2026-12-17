// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import MLX
import MLXNN

// MARK: - Span Acoustic Score

/// Acoustic and transducer likelihood decomposition for one candidate token
/// sequence scored over a local encoder frame window.
public struct SpanAcousticScore: Sendable, Equatable {
    /// Exact TDT/RNNT forward log-likelihood `log P(Y | X_window, Y_prefix)`.
    public let jointLogProb: Float
    /// Internal Language Model log-likelihood `log P_ILM(Y | Y_prefix)` estimated
    /// by zeroing the encoder projection in the joint network (HAT/ILME).
    public let ilmLogProb: Float
    /// Length-normalized per-token ILM log-probability (`ilmLogProb / tokenCount`).
    public var meanILMLogProb: Float {
        ilmLogProb / Float(max(1, tokenCount))
    }
    /// ILM-adjusted acoustic evidence score over the local window.
    public let acousticEvidence: Float
    /// Number of subword tokens scored (including any right-context anchor).
    public let tokenCount: Int
    /// Number of encoder frames in the local scoring window.
    public let frameCount: Int

    public init(
        jointLogProb: Float,
        ilmLogProb: Float,
        acousticEvidence: Float,
        tokenCount: Int,
        frameCount: Int
    ) {
        self.jointLogProb = jointLogProb
        self.ilmLogProb = ilmLogProb
        self.acousticEvidence = acousticEvidence
        self.tokenCount = tokenCount
        self.frameCount = frameCount
    }
}

/// Pairwise acoustic comparison between a candidate hotword and the original
/// first-pass span over the same acoustic window.
public struct SpanRescoringComparison: Sendable, Equatable {
    public let originalScore: SpanAcousticScore
    public let candidateScore: SpanAcousticScore
    /// Raw transducer log-likelihood delta: `candidate.jointLogProb - original.jointLogProb`.
    public var jointMargin: Float {
        candidateScore.jointLogProb - originalScore.jointLogProb
    }
    /// Length-normalized ILM-adjusted acoustic margin:
    /// `candidate.acousticEvidence - original.acousticEvidence`.
    public var acousticMargin: Float {
        candidateScore.acousticEvidence - originalScore.acousticEvidence
    }

    public init(originalScore: SpanAcousticScore, candidateScore: SpanAcousticScore) {
        self.originalScore = originalScore
        self.candidateScore = candidateScore
    }
}

/// Parameters for a single local-window acoustic span comparison.
public struct SpanScoringRequest: Sendable {
    public let originalTokens: [AlignedToken]
    public let spanTokenRange: Range<Int>
    public let candidateText: String
    public let startTime: Float
    public let endTime: Float
    public let ilmWeight: Float
    public let contextPadFrames: Int

    public init(
        originalTokens: [AlignedToken],
        spanTokenRange: Range<Int>,
        candidateText: String,
        startTime: Float,
        endTime: Float,
        ilmWeight: Float,
        contextPadFrames: Int
    ) {
        self.originalTokens = originalTokens
        self.spanTokenRange = spanTokenRange
        self.candidateText = candidateText
        self.startTime = startTime
        self.endTime = endTime
        self.ilmWeight = ilmWeight
        self.contextPadFrames = contextPadFrames
    }
}

/// Protocol abstracting local-window acoustic span scoring so `SecondPassRescorer`
/// can run against live `ParakeetModel` / `FastConformerModel` MLX weights or a
/// deterministic test double.
public protocol SpanAcousticScoring: Sendable {
    /// Compare a candidate hotword against the original decoded span over the
    /// same acoustic window and left/right token context.
    func scoreSpanCandidate(_ request: SpanScoringRequest) -> SpanRescoringComparison?
}

// MARK: - SentencePiece BPE Vocabulary Encoder

/// Pure-Swift SentencePiece BPE encoder operating directly on a model's
/// `joint.vocabulary` array (no external tokenizer file required).
///
/// In NeMo SentencePiece BPE vocabularies (Parakeet TDT 0.6B v3, FastConformer),
/// piece IDs after special tokens are ordered by decreasing BPE merge priority,
/// so greedily merging the adjacent pair with the lowest vocabulary ID reproduces
/// SentencePiece BPE tokenization.
public struct SentencePieceVocabularyEncoder: Sendable {
    public let vocabulary: [String]
    private let pieceToID: [String: Int]
    private let maxPieceLength: Int

    public init(vocabulary: [String]) {
        self.vocabulary = vocabulary
        var map: [String: Int] = [:]
        map.reserveCapacity(vocabulary.count)
        var maxLen = 1

        for (id, piece) in vocabulary.enumerated() {
            // Exclude special control tokens (<unk>, <pad>, <|...|>) from lexical encoding.
            if piece.isEmpty { continue }
            if piece.hasPrefix("<") && piece.hasSuffix(">") && piece.count >= 3 {
                continue
            }
            if map[piece] == nil {
                map[piece] = id
                maxLen = max(maxLen, piece.count)
            }
        }
        self.pieceToID = map
        self.maxPieceLength = maxLen
    }

    /// Encode `text` into vocabulary token IDs using Viterbi minimum-token,
    /// priority-ranked segmentation (compatible with both SentencePiece BPE
    /// and Unigram vocabularies).
    ///
    /// - Parameters:
    ///   - text: Text to encode.
    ///   - prependWordStart: When `true`, prepends SentencePiece `"▁"` before
    ///     the first character (matching Parakeet/FastConformer word-start tokens).
    /// - Returns: Non-empty token ID sequence, or `nil` if any character cannot
    ///   be represented in the vocabulary.
    public func encode(_ text: String, prependWordStart: Bool = true) -> [Int]? {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return nil }

        // Normalize Persian/Arabic ZWNJ/ZWJ to word boundaries when not directly in vocab.
        let cleaned = trimmed
            .replacingOccurrences(of: "\u{200C}", with: pieceToID["\u{200C}"] == nil ? " " : "\u{200C}")
            .replacingOccurrences(of: "\u{200D}", with: pieceToID["\u{200D}"] == nil ? " " : "\u{200D}")

        let normalizedSpaces = cleaned
            .split(whereSeparator: \.isWhitespace)
            .joined(separator: "▁")
        let surface = prependWordStart ? ("▁" + normalizedSpaces) : normalizedSpaces
        let chars = Array(surface)
        let n = chars.count
        guard n > 0 else { return nil }

        let vocabScale = Double(max(1, vocabulary.count))
        var bestCost = [Double](repeating: .infinity, count: n + 1)
        var backPtr = [Int](repeating: -1, count: n + 1)
        var chosenID = [Int](repeating: -1, count: n + 1)
        bestCost[0] = 0.0

        for i in 0..<n {
            guard bestCost[i].isFinite else { continue }
            let upper = min(n, i + maxPieceLength)
            var candidate = ""
            candidate.reserveCapacity(upper - i)
            for j in (i + 1)...upper {
                candidate.append(chars[j - 1])
                if let id = pieceToID[candidate] {
                    // Prefer fewer tokens first, breaking ties by lower vocab ID
                    // (higher SentencePiece BPE/Unigram priority).
                    let cost = bestCost[i] + 1.0 + (Double(id) / (vocabScale * 10.0))
                    if cost < bestCost[j] {
                        bestCost[j] = cost
                        backPtr[j] = i
                        chosenID[j] = id
                    }
                } else if j == i + 1 && candidate == "▁" {
                    // Allow skipping bare word-boundary marker if vocab lacks standalone "▁".
                    let cost = bestCost[i] + 0.01
                    if cost < bestCost[j] {
                        bestCost[j] = cost
                        backPtr[j] = i
                        chosenID[j] = -2
                    }
                }
            }
        }

        guard bestCost[n].isFinite else { return nil }

        var ids: [Int] = []
        var cursor = n
        while cursor > 0 {
            let id = chosenID[cursor]
            if id >= 0 {
                ids.append(id)
            }
            cursor = backPtr[cursor]
            if cursor < 0 { return nil }
        }
        ids.reverse()
        return ids.isEmpty ? nil : ids
    }

    /// Generate faithful spelling-preserving tokenization variants for acoustic
    /// scoring (exact canonical casing, plus natural-cased / CamelCase-spaced
    /// variants when the canonical hotword is ALL-CAPS or CamelCase so the
    /// transducer isn't forced to score letter-by-letter spelling for pronounced
    /// names like `NEMAR` or `ClickHouse`).
    public func pronunciationTokenizations(
        for hotword: String,
        prependWordStart: Bool
    ) -> [[Int]] {
        var surfaces: [String] = [hotword]

        let trimmed = hotword.trimmingCharacters(in: .whitespacesAndNewlines)
        // If single all-caps word >= 4 chars (e.g. "NEMAR", "OSPO", "BIDS"),
        // also include Title Case and lowercase so SentencePiece can form
        // syllable subwords rather than individual capital letters.
        let asciiLetters = trimmed.filter { $0.isASCII && $0.isLetter }
        if !trimmed.contains(" "),
           asciiLetters.count >= 4,
           asciiLetters.allSatisfy(\.isUppercase) {
            let lowered = trimmed.lowercased()
            let titled = lowered.prefix(1).uppercased() + lowered.dropFirst()
            surfaces.append(titled)
            surfaces.append(lowered)
        }

        // If CamelCase compound (e.g. "ClickHouse", "FastAPI", "LiteLLM", "DuckDB"),
        // also include space-separated CamelCase segments preserving exact letters.
        let camelSpaced = Self.splitCamelCase(trimmed)
        if camelSpaced != trimmed {
            surfaces.append(camelSpaced)
            surfaces.append(camelSpaced.lowercased())
        }

        var encoded: [[Int]] = []
        var seen: Set<[Int]> = []
        for surface in surfaces {
            if let ids = encode(surface, prependWordStart: prependWordStart),
               seen.insert(ids).inserted {
                encoded.append(ids)
            }
        }
        return encoded
    }

    private static func splitCamelCase(_ text: String) -> String {
        let chars = Array(text)
        guard chars.count > 1 else { return text }
        var out = ""
        out.reserveCapacity(chars.count + 4)
        for i in 0..<chars.count {
            let ch = chars[i]
            if i > 0 {
                let prev = chars[i - 1]
                let next: Character? = (i + 1 < chars.count) ? chars[i + 1] : nil
                let lowerToUpper = prev.isLowercase && ch.isUppercase
                let acronymToWord = prev.isUppercase && ch.isUppercase && (next?.isLowercase == true)
                if lowerToUpper || acronymToWord {
                    out.append(" ")
                }
            }
            out.append(ch)
        }
        return out
    }
}

// MARK: - Transducer Forward DP (Exact TDT / RNNT)

/// Exact forward log-likelihood computation for TDT (Token-and-Duration
/// Transducer) and standard RNNT over a local `[T, U]` log-probability lattice.
public enum TransducerForwardDP {
    /// Flattened log-probability lattice for exact TDT/RNNT forward DP.
    public struct Lattice: Sendable {
        public let blankLogProbs: [Float]
        public let labelLogProbs: [Float]
        public let durationLogProbs: [Float]?
        public let durations: [Int]
        public let frameCount: Int
        public let labelCount: Int

        public init(
            blankLogProbs: [Float],
            labelLogProbs: [Float],
            durationLogProbs: [Float]?,
            durations: [Int],
            frameCount: Int,
            labelCount: Int
        ) {
            self.blankLogProbs = blankLogProbs
            self.labelLogProbs = labelLogProbs
            self.durationLogProbs = durationLogProbs
            self.durations = durations
            self.frameCount = frameCount
            self.labelCount = labelCount
        }
    }

    /// Compute exact forward log-likelihood `log P(Y | X_0..T-1)`.
    public static func forwardLogLikelihood(_ lattice: Lattice) -> Float {
        let T = lattice.frameCount
        let L = lattice.labelCount
        let blankLogProbs = lattice.blankLogProbs
        let labelLogProbs = lattice.labelLogProbs
        let durationLogProbs = lattice.durationLogProbs
        let durations = lattice.durations
        guard T > 0, L > 0 else { return -.infinity }

        let uStride = L + 1
        let negInf: Float = -.infinity
        var alpha = [Float](repeating: negInf, count: (T + 1) * uStride)
        alpha[0] = 0.0

        if let durLP = durationLogProbs, !durations.isEmpty {
            let D = durations.count
            for t in 0..<T {
                let rowBase = t * uStride
                for u in 0...L {
                    let cur = alpha[rowBase + u]
                    if !cur.isFinite { continue }

                    let tuIndex = t * uStride + u
                    let blankBase = cur + blankLogProbs[tuIndex]
                    let durBase = tuIndex * D

                    // Blank transitions: strictly positive durations d > 0.
                    for dIdx in 0..<D {
                        let d = durations[dIdx]
                        guard d > 0 else { continue }
                        let nextT = min(T, t + d)
                        let idx = nextT * uStride + u
                        alpha[idx] = logAddExp(alpha[idx], blankBase + durLP[durBase + dIdx])
                    }

                    // Label emission transitions: all durations d >= 0.
                    if u < L {
                        let labelBase = cur + labelLogProbs[t * L + u]
                        for dIdx in 0..<D {
                            let d = durations[dIdx]
                            guard d >= 0 else { continue }
                            let nextT = min(T, t + d)
                            let idx = nextT * uStride + (u + 1)
                            alpha[idx] = logAddExp(alpha[idx], labelBase + durLP[durBase + dIdx])
                        }
                    }
                }
            }
        } else {
            // Standard RNNT: blank advances (t+1, u); label emits (t, u+1).
            for t in 0..<T {
                let rowBase = t * uStride
                for u in 0...L {
                    let cur = alpha[rowBase + u]
                    if !cur.isFinite { continue }

                    let nextBlankIdx = (t + 1) * uStride + u
                    alpha[nextBlankIdx] = logAddExp(
                        alpha[nextBlankIdx],
                        cur + blankLogProbs[t * uStride + u]
                    )

                    if u < L {
                        let nextLabelIdx = rowBase + (u + 1)
                        alpha[nextLabelIdx] = logAddExp(
                            alpha[nextLabelIdx],
                            cur + labelLogProbs[t * L + u]
                        )
                    }
                }
            }
        }

        return alpha[T * uStride + L]
    }

    @inline(__always)
    static func logAddExp(_ a: Float, _ b: Float) -> Float {
        if a == -.infinity { return b }
        if b == -.infinity { return a }
        if a >= b {
            return a + log1pf(expf(b - a))
        } else {
            return b + log1pf(expf(a - b))
        }
    }
}

// MARK: - Live MLX TDT / RNNT Span Scorer

/// Local-window acoustic span scorer that operates directly on a loaded
/// `ParakeetModel` (TDT) or `FastConformerModel` (RNNT) using already-computed
/// Conformer encoder outputs — zero encoder recomputation and zero changes to
/// `TDTDecoder.swift`.
public final class ParakeetTDTSpanScorer: SpanAcousticScoring, @unchecked Sendable {
    private let decoder: PredictNetwork
    private let joint: JointNetwork
    private let encoderFeatures: MLXArray
    private let totalFrames: Int
    private let vocabulary: [String]
    private let durations: [Int]
    private let timeToSeconds: Float
    private let spEncoder: SentencePieceVocabularyEncoder
    private let cacheLock = NSLock()
    private var cachedAllEncProj: MLXArray?
    private var cachedPrefixTokens: [Int] = []
    private var cachedPrefixStates: [(MLXArray, MLXArray)] = []
    private var cachedOriginalScores: [OriginalScoreKey: SpanAcousticScore] = [:]

    private struct OriginalScoreKey: Hashable {
        let lowerBound: Int
        let upperBound: Int
        let tStart: Int
        let tEnd: Int
        let ilmWeightBits: UInt32
    }

    private struct WindowScoringContext {
        let encProj: MLXArray
        let windowFrames: Int
        let prefixLastToken: Int?
        let prefixHC: (MLXArray, MLXArray)?
        let targetDtype: DType
        let ilmWeight: Float
    }

    /// Initialize against a `ParakeetModel` and its already-encoded acoustic
    /// feature tensor `[1, totalFrames, dModel]`.
    public init(
        model: ParakeetModel,
        encoderFeatures: MLXArray,
        totalFrames: Int
    ) {
        self.decoder = model.decoder
        self.joint = model.joint
        self.encoderFeatures = encoderFeatures
        self.totalFrames = totalFrames
        self.vocabulary = model.config.joint.vocabulary
        self.durations = model.config.decoding.durations
        self.timeToSeconds = Float(model.config.encoder.subsamplingFactor)
            / Float(model.config.preprocessor.sampleRate)
            * Float(model.config.preprocessor.hopLength)
        self.spEncoder = SentencePieceVocabularyEncoder(vocabulary: model.config.joint.vocabulary)
    }

    /// Initialize against a `FastConformerModel` (RNNT, no duration outputs)
    /// and its already-encoded acoustic feature tensor `[1, totalFrames, dModel]`.
    public init(
        model: FastConformerModel,
        encoderFeatures: MLXArray,
        totalFrames: Int
    ) {
        self.decoder = model.decoder
        self.joint = model.joint
        self.encoderFeatures = encoderFeatures
        self.totalFrames = totalFrames
        self.vocabulary = model.config.joint.vocabulary
        self.durations = []
        self.timeToSeconds = Float(model.config.encoder.subsamplingFactor)
            / Float(model.config.preprocessor.sampleRate)
            * Float(model.config.preprocessor.hopLength)
        self.spEncoder = SentencePieceVocabularyEncoder(vocabulary: model.config.joint.vocabulary)
    }

    public func scoreSpanCandidate(_ request: SpanScoringRequest) -> SpanRescoringComparison? {
        let originalTokens = request.originalTokens
        let spanTokenRange = request.spanTokenRange
        guard totalFrames > 0,
              spanTokenRange.lowerBound >= 0,
              spanTokenRange.upperBound <= originalTokens.count,
              !spanTokenRange.isEmpty else {
            return nil
        }

        let origSpanIDs = originalTokens[spanTokenRange].map(\.id)
        guard !origSpanIDs.isEmpty else { return nil }

        // Determine whether the first token of the span started with whitespace.
        let firstTokenText = originalTokens[spanTokenRange.lowerBound].text
        let prependWordStart = firstTokenText.hasPrefix(" ") || spanTokenRange.lowerBound == 0

        let candidateTokenVariants = spEncoder.pronunciationTokenizations(
            for: request.candidateText,
            prependWordStart: prependWordStart
        )
        guard !candidateTokenVariants.isEmpty else { return nil }

        // Optional 1-token right-context anchor so the LSTM exit transition
        // out of the span is also verified against acoustic frames.
        let rightAnchorToken: AlignedToken? = spanTokenRange.upperBound < originalTokens.count
            ? originalTokens[spanTokenRange.upperBound]
            : nil

        let effectiveEndTime = rightAnchorToken.map { max(request.endTime, $0.end) } ?? request.endTime

        let rawStartFrame = Int(floor(request.startTime / timeToSeconds))
        let rawEndFrame = max(rawStartFrame + 1, Int(ceil(effectiveEndTime / timeToSeconds)))
        let tStart = max(0, rawStartFrame - max(0, request.contextPadFrames))
        let tEnd = min(totalFrames, rawEndFrame + max(0, request.contextPadFrames))
        let windowFrames = tEnd - tStart
        guard windowFrames > 0 else { return nil }

        // Lazily project the utterance encoder features ONCE across all spans.
        let allEncProj = projectedEncoderFeatures()
        let encProj = allEncProj[0..., tStart..<tEnd, 0...]
        let targetDtype = encProj.dtype

        // Compute (or reuse cached) prefix LSTM state up to `spanTokenRange.lowerBound`.
        let prefixIDs = Array(originalTokens[0..<spanTokenRange.lowerBound].map(\.id))
        let (prefixLastToken, prefixHC) = computePrefixState(
            prefixIDs: prefixIDs,
            targetDtype: targetDtype
        )

        let windowCtx = WindowScoringContext(
            encProj: encProj,
            windowFrames: windowFrames,
            prefixLastToken: prefixLastToken,
            prefixHC: prefixHC,
            targetDtype: targetDtype,
            ilmWeight: request.ilmWeight
        )

        let anchorSuffix = rightAnchorToken.map { [$0.id] } ?? []
        let origSeq = origSpanIDs + anchorSuffix

        let origKey = OriginalScoreKey(
            lowerBound: spanTokenRange.lowerBound,
            upperBound: spanTokenRange.upperBound,
            tStart: tStart,
            tEnd: tEnd,
            ilmWeightBits: request.ilmWeight.bitPattern
        )
        let originalScore: SpanAcousticScore
        if let cached = cachedOriginalScore(for: origKey) {
            originalScore = cached
        } else if let computed = scoreSequence(tokenIDs: origSeq, context: windowCtx) {
            storeOriginalScore(computed, for: origKey)
            originalScore = computed
        } else {
            return nil
        }

        // Score all faithful pronunciation tokenizations for the candidate and
        // pick the one with highest acoustic joint likelihood (breaking ties by
        // acoustic evidence) so shorter/cleaner subword variants are never
        // beaten by fragmented letter-by-letter variants.
        var bestCandidateScore: SpanAcousticScore?
        for variantIDs in candidateTokenVariants {
            let candSeq = variantIDs + anchorSuffix
            let score: SpanAcousticScore
            if candSeq == origSeq {
                score = originalScore
            } else if let computed = scoreSequence(tokenIDs: candSeq, context: windowCtx) {
                score = computed
            } else {
                continue
            }
            if let existing = bestCandidateScore {
                if score.jointLogProb > existing.jointLogProb
                    || (score.jointLogProb == existing.jointLogProb && score.acousticEvidence > existing.acousticEvidence) {
                    bestCandidateScore = score
                }
            } else {
                bestCandidateScore = score
            }
        }

        guard let candidateScore = bestCandidateScore else { return nil }
        return SpanRescoringComparison(
            originalScore: originalScore,
            candidateScore: candidateScore
        )
    }

    // MARK: - Private MLX Scoring Helpers

    private func projectedEncoderFeatures() -> MLXArray {
        cacheLock.lock()
        if let existing = cachedAllEncProj {
            cacheLock.unlock()
            return existing
        }
        cacheLock.unlock()

        let proj = joint.projectEncoder(encoderFeatures)
        eval(proj)

        cacheLock.lock()
        cachedAllEncProj = proj
        cacheLock.unlock()
        return proj
    }

    private func cachedOriginalScore(for key: OriginalScoreKey) -> SpanAcousticScore? {
        cacheLock.lock()
        defer { cacheLock.unlock() }
        return cachedOriginalScores[key]
    }

    private func storeOriginalScore(_ score: SpanAcousticScore, for key: OriginalScoreKey) {
        cacheLock.lock()
        cachedOriginalScores[key] = score
        cacheLock.unlock()
    }

    /// Replay `PredictNetwork` over `prefixIDs` matching `TDTDecoder`'s exact
    /// single-step `[1, 1]` semantics, caching intermediate prefix states across
    /// spans in the same utterance.
    private func computePrefixState(
        prefixIDs: [Int],
        targetDtype: DType
    ) -> (lastToken: Int?, hc: (MLXArray, MLXArray)?) {
        guard !prefixIDs.isEmpty else {
            return (nil, nil)
        }

        let neededStates = prefixIDs.count // state[0] = after SOS, state[k] = after prefixIDs[k-1]
        cacheLock.lock()
        let matchesCachedPrefix: Bool = {
            let common = min(cachedPrefixTokens.count, prefixIDs.count)
            for i in 0..<common where cachedPrefixTokens[i] != prefixIDs[i] {
                return false
            }
            return true
        }()
        if !matchesCachedPrefix {
            cachedPrefixTokens = []
            cachedPrefixStates = []
        }
        if cachedPrefixStates.count >= neededStates {
            let hc = cachedPrefixStates[neededStates - 1]
            cacheLock.unlock()
            return (prefixIDs.last, hc)
        }
        var states = cachedPrefixStates
        cacheLock.unlock()

        if states.isEmpty {
            let (_, (h0, c0)) = decoder(nil, hc: nil)
            let hc0: (MLXArray, MLXArray) = (
                h0.dtype == targetDtype ? h0 : h0.asType(targetDtype),
                c0.dtype == targetDtype ? c0 : c0.asType(targetDtype)
            )
            eval(hc0.0, hc0.1)
            states.append(hc0)
        }

        while states.count < neededStates {
            let tok = prefixIDs[states.count - 1]
            let input = MLXArray([Int32(tok)]).reshaped([1, 1])
            let (_, (hN, cN)) = decoder(input, hc: states[states.count - 1])
            let hcN: (MLXArray, MLXArray) = (
                hN.dtype == targetDtype ? hN : hN.asType(targetDtype),
                cN.dtype == targetDtype ? cN : cN.asType(targetDtype)
            )
            eval(hcN.0, hcN.1)
            states.append(hcN)
        }

        cacheLock.lock()
        if states.count >= cachedPrefixStates.count {
            cachedPrefixTokens = Array(prefixIDs.prefix(max(0, states.count - 1)))
            cachedPrefixStates = states
        }
        cacheLock.unlock()

        return (prefixIDs.last, states[neededStates - 1])
    }

    private func scoreSequence(
        tokenIDs: [Int],
        context: WindowScoringContext
    ) -> SpanAcousticScore? {
        let L = tokenIDs.count
        guard L > 0 else { return nil }
        let blankID = vocabulary.count
        let targetDtype = context.targetDtype

        // Build prediction outputs for u = 0 ... L using single-step [1, 1] calls
        // matching TDTDecoder's exact MultiLayerLSTM contract.
        var predSteps: [MLXArray] = []
        predSteps.reserveCapacity(L + 1)

        let u0Input: MLXArray? = context.prefixLastToken.map { MLXArray([Int32($0)]).reshaped([1, 1]) }
        let (pred0, (h0, c0)) = decoder(u0Input, hc: context.prefixHC)
        predSteps.append(pred0)
        var curHC: (MLXArray, MLXArray) = (
            h0.dtype == targetDtype ? h0 : h0.asType(targetDtype),
            c0.dtype == targetDtype ? c0 : c0.asType(targetDtype)
        )

        for tok in tokenIDs {
            let stepInput = MLXArray([Int32(tok)]).reshaped([1, 1])
            let (predStep, (hN, cN)) = decoder(stepInput, hc: curHC)
            predSteps.append(predStep)
            curHC = (
                hN.dtype == targetDtype ? hN : hN.asType(targetDtype),
                cN.dtype == targetDtype ? cN : cN.asType(targetDtype)
            )
        }

        var predAll = concatenated(predSteps, axis: 1) // [1, L + 1, predHidden]
        if predAll.dtype != targetDtype {
            predAll = predAll.asType(targetDtype)
        }

        // Vectorized joint lattice: [1, T, L + 1, V + 1 + D]
        let jointOut = joint.forwardWithProjectedEncoder(context.encProj, pred: predAll)
        let tokenLogits = jointOut[0, 0..., 0..., 0..<(blankID + 1)].asType(.float32)
        let tokenLogProbs = logSoftmax(tokenLogits, axis: -1) // [T, L + 1, V + 1]

        // Gather only the required blank and target-label log-probabilities on GPU.
        let blankLP = tokenLogProbs[0..., 0..., blankID] // [T, L + 1]

        var labelSlices: [MLXArray] = []
        labelSlices.reserveCapacity(L)
        for u in 0..<L {
            labelSlices.append(tokenLogProbs[0..., u, tokenIDs[u]]) // [T]
        }
        let labelLP = stacked(labelSlices, axis: 1) // [T, L]

        // Optional TDT duration log-probabilities: [T, L + 1, D]
        let durLP: MLXArray?
        if !durations.isEmpty {
            let durLogits = jointOut[0, 0..., 0..., (blankID + 1)...].asType(.float32)
            durLP = logSoftmax(durLogits, axis: -1)
        } else {
            durLP = nil
        }

        // HAT / ILME Internal Language Model log-probabilities via zeroed encoder.
        let zeroEnc = MLXArray.zeros([1, 1, context.encProj.dim(2)], dtype: targetDtype)
        let ilmJointOut = joint.forwardWithProjectedEncoder(zeroEnc, pred: predAll)
        let ilmLogits = ilmJointOut[0, 0, 0..., 0..<blankID].asType(.float32) // [L + 1, V]
        let ilmLogProbsAll = logSoftmax(ilmLogits, axis: -1)
        var ilmSlices: [MLXArray] = []
        ilmSlices.reserveCapacity(L)
        for u in 0..<L {
            ilmSlices.append(ilmLogProbsAll[u, tokenIDs[u]])
        }
        let ilmLP = stacked(ilmSlices, axis: 0) // [L]

        // Materialize tiny gathered arrays in a single GPU-CPU sync.
        if let durLP {
            eval(blankLP, labelLP, durLP, ilmLP)
        } else {
            eval(blankLP, labelLP, ilmLP)
        }

        let blankVals = blankLP.asArray(Float.self)
        let labelVals = labelLP.asArray(Float.self)
        let durVals = durLP?.asArray(Float.self)
        let ilmVals = ilmLP.asArray(Float.self)

        let jointLogProb = TransducerForwardDP.forwardLogLikelihood(
            TransducerForwardDP.Lattice(
                blankLogProbs: blankVals,
                labelLogProbs: labelVals,
                durationLogProbs: durVals,
                durations: durations,
                frameCount: context.windowFrames,
                labelCount: L
            )
        )
        let ilmLogProb = ilmVals.reduce(Float(0), +)
        // Length-normalized per-token ILM subtraction prevents fragmented
        // multi-token originals from receiving artificial ILM bonuses over
        // compact hotword spellings.
        let meanILM = ilmLogProb / Float(max(1, L))
        let clampedMeanILM = max(-20.0, min(0.0, meanILM))
        let acousticEvidence = jointLogProb - context.ilmWeight * clampedMeanILM

        return SpanAcousticScore(
            jointLogProb: jointLogProb,
            ilmLogProb: ilmLogProb,
            acousticEvidence: acousticEvidence,
            tokenCount: L,
            frameCount: context.windowFrames
        )
    }
}
