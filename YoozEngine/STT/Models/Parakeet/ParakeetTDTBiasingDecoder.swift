// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation
import MLX
import MLXNN

// MARK: - C2.0 Instrumentation Types

/// Observation of a specific queried token ID at one unbiased TDT decoding step.
public struct TDTTokenRankObservation: Sendable, Equatable {
    public let tokenID: Int
    /// 1-based rank among non-blank vocabulary tokens (`1` = top non-blank token).
    public let rankAmongNonBlank: Int
    /// 1-based rank across all tokens including blank (`0...blankToken`).
    public let rankAmongAll: Int
    public let logit: Float
    public let logProb: Float
    /// `topNonBlankLogit - logit` (`0` when this token is rank 1 non-blank).
    public let marginToTopNonBlank: Float
    /// `blankLogit - logit` (positive when blank has higher logit than this token).
    public let marginToBlank: Float
}

/// Top-K non-blank token entry recorded at a single decoding step.
public struct TDTTopKToken: Sendable, Equatable {
    public let tokenID: Int
    public let logit: Float
    public let logProb: Float
}

/// Full per-step diagnostic trace emitted by C2.0 unbiased TDT instrumentation.
public struct TDTStepInstrumentation: Sendable {
    public let stepIndex: Int
    public let frameIndex: Int
    public let emittedToken: Int
    public let isBlank: Bool
    public let durationIndex: Int
    public let durationFrames: Int
    public let zeroDurCount: Int
    public let blankLogit: Float
    public let blankLogProb: Float
    public let topNonBlankToken: Int
    public let topNonBlankLogit: Float
    public let topNonBlankLogProb: Float
    /// `blankLogit - topNonBlankLogit`.
    public let blankMarginLogit: Float
    /// `blankLogProb - topNonBlankLogProb`.
    public let blankMarginLogProb: Float
    public let durationLogProbs: [Float]
    public let topKNonBlank: [TDTTopKToken]
    public let queriedTokenRanks: [Int: TDTTokenRankObservation]
}

/// Complete C2.0 instrumentation result for one decoded utterance.
public struct TDTInstrumentationResult: Sendable {
    public let tokens: [AlignedToken]
    public let totalFrames: Int
    public let steps: [TDTStepInstrumentation]
}

// MARK: - C2.1 / C2.2 Decoding Telemetry & Hypothesis State

/// Explicit per-hypothesis state tuple for Track C2.2 bounded time-synchronous TDT beam search.
///
/// Carries `(predictor_state, last_token, frame_idx, duration, zero_dur_count, automaton_state, log_prob)`
/// alongside acoustic/biasing decomposition and the retained-unbiased marker.
public struct TDTBeamHypothesisState<PredictorState> {
    public var predictorState: PredictorState
    public var lastToken: Int
    public var frameIdx: Int
    public var duration: Int
    public var zeroDurCount: Int
    public var automatonState: Int
    /// Total hypothesis score: `acousticLogProb + biasingScore`.
    public var logProb: Float
    /// Pure unbiased TDT log-probability (`sum(log P(y|t,u) + log P(d|t,u))`).
    public var acousticLogProb: Float
    /// Cumulative potential + completion reward `sum(Δ_t)` (and `-Φ(s_T)` at EOS).
    public var biasingScore: Float
    /// Total biased tokens credited by completed hotwords on this hypothesis.
    public var completedBiasedTokens: Int
    /// True iff this hypothesis tracks the exact retained unbiased greedy trajectory.
    public var isUnbiased: Bool
    /// Emitted aligned tokens along this hypothesis.
    public var tokens: [AlignedToken]
}

/// Privacy-redacted telemetry returned alongside biased decoding output.
/// Never stores or logs raw hotword strings.
public struct TDTBiasedDecodeResult: Sendable {
    public let tokens: [AlignedToken]
    public let mode: ParakeetBiasingMode
    public let suppressedForSilence: Bool
    public let biasingActive: Bool
    public let usedUnbiasedFallback: Bool
    public let winningLogProb: Float
    public let winningAcousticLogProb: Float
    public let winningBiasingScore: Float
    public let unbiasedLogProb: Float
    public let eosRefundApplied: Float
    public let completedBiasedTokens: Int
    public let boostedStepCount: Int
    public let totalSteps: Int
}

// MARK: - Step Evaluator Seam (MLX + Deterministic Test Double)

/// Sparse joint-network log-probability output for one active beam hypothesis at frame `t`.
/// Carries only the exact quantities C2.2 reads (`blankLP`, `topNB`, `topK` cutoff,
/// 5 duration log-probs, and the `O(M)` automaton token log-probs), avoiding copying
/// or scanning the full 8,192-token vocabulary on CPU per frame.
public struct TDTSparseJointOutput: Sendable {
    public let blankLogProb: Float
    public let topNonBlankToken: Int
    public let topNonBlankLogProb: Float
    public let topKThresholdLogProb: Float
    public let durationLogProbs: [Float]
    public let queriedTokenLogProbs: [Float]
}

/// Abstraction over TDT prediction + joint evaluation so `C2.0`, `C2.1`, and `C2.2`
/// run identically on live MLX weights and deterministic synthetic logit tables.
public protocol TDTStepEvaluator {
    associatedtype PredictorState

    var maxLength: Int { get }
    var blankToken: Int { get }
    var durations: [Int] { get }
    var maxSymbols: Int { get }
    var timeToSeconds: Float { get }

    func initialPredictorState() -> PredictorState
    func stateKey(_ state: PredictorState) -> Int?
    func advancePredictor(from state: PredictorState, emittedToken: Int) -> PredictorState
    func advancePredictors(requests: [(state: PredictorState, emittedToken: Int)]) -> [PredictorState]
    func evaluateJoint(frame: Int, states: [PredictorState]) -> [(tokenLogits: [Float], durationLogits: [Float])]
    func evaluateJointLogProbs(
        frame: Int,
        states: [PredictorState]
    ) -> [(tokenLogProbs: [Float], durationLogProbs: [Float])]
    func evaluateJointSparse(
        frame: Int,
        states: [PredictorState],
        queriedTokenIDs: [Int],
        topK: Int
    ) -> [TDTSparseJointOutput]
}

public extension TDTStepEvaluator {
    func stateKey(_ state: PredictorState) -> Int? { nil }

    func advancePredictors(requests: [(state: PredictorState, emittedToken: Int)]) -> [PredictorState] {
        requests.map { advancePredictor(from: $0.state, emittedToken: $0.emittedToken) }
    }

    func evaluateJointLogProbs(
        frame: Int,
        states: [PredictorState]
    ) -> [(tokenLogProbs: [Float], durationLogProbs: [Float])] {
        evaluateJoint(frame: frame, states: states).map {
            (
                tokenLogProbs: ParakeetTDTBiasingAlgorithms.logSoftmax($0.tokenLogits),
                durationLogProbs: ParakeetTDTBiasingAlgorithms.logSoftmax($0.durationLogits)
            )
        }
    }

    func evaluateJointSparse(
        frame: Int,
        states: [PredictorState],
        queriedTokenIDs: [Int],
        topK: Int
    ) -> [TDTSparseJointOutput] {
        let blank = blankToken
        return evaluateJointLogProbs(frame: frame, states: states).map { row in
            let tokLP = row.tokenLogProbs
            let ranked = ParakeetTDTBiasingAlgorithms.topKIndices(tokLP, limit: blank, k: max(1, topK))
            let topNB = ranked[0]
            let kthLP = ranked.last?.value ?? topNB.value
            let queried = queriedTokenIDs.map { id -> Float in
                (id >= 0 && id < blank) ? tokLP[id] : -Float.infinity
            }
            return TDTSparseJointOutput(
                blankLogProb: tokLP[blank],
                topNonBlankToken: topNB.index,
                topNonBlankLogProb: topNB.value,
                topKThresholdLogProb: kthLP,
                durationLogProbs: row.durationLogProbs,
                queriedTokenLogProbs: queried
            )
        }
    }
}

// MARK: - MLX Step Evaluator (Batched Joint + Cached Predictor Projection)

/// Live MLX `TDTStepEvaluator` that caches predictor projections across blank steps
/// and batches joint network evaluation across all active beam hypotheses at frame `t`.
public final class MLXTDTStepEvaluator: TDTStepEvaluator {
    public struct State {
        public let stateID: Int
        public let lastToken: Int
        /// Predictor LSTM `(hidden, cell)` state fed *before* `lastToken`.
        public let decoderHidden: (MLXArray, MLXArray)?
        /// Cached `joint.projectPredictor(decoderOutput)` of shape `[1, 1, jointHidden]`.
        public let predProjected: MLXArray
        /// Resulting `(hidden, cell)` to pass into `decoder` when emitting the *next* non-blank token.
        public let nextHidden: (MLXArray, MLXArray)
    }

    public let maxLength: Int
    public let blankToken: Int
    public let durations: [Int]
    public let maxSymbols: Int
    public let timeToSeconds: Float

    private let allEncProjected: MLXArray
    private let targetDtype: DType
    private let decoder: PredictNetwork
    private let joint: JointNetwork
    private let totalJointOutputs: Int
    private var nextStateID: Int = 0
    private var evaluatedStateIDs: Set<Int> = []
    private var cachedQueriedTokenIDs: [Int] = []
    private var cachedQueriedIndexArray: MLXArray?

    private func allocateStateID() -> Int {
        let id = nextStateID
        nextStateID += 1
        return id
    }

    private func pendingHiddenTensors(for states: [State]) -> [MLXArray] {
        var pending: [MLXArray] = []
        for state in states where !evaluatedStateIDs.contains(state.stateID) {
            evaluatedStateIDs.insert(state.stateID)
            pending.append(state.nextHidden.0)
            pending.append(state.nextHidden.1)
        }
        return pending
    }

    public func stateKey(_ state: State) -> Int? {
        state.stateID
    }

    public init(
        features: MLXArray,
        maxLength: Int,
        blankToken: Int,
        durations: [Int],
        maxSymbols: Int,
        timeToSeconds: Float,
        decoder: PredictNetwork,
        joint: JointNetwork
    ) {
        self.maxLength = maxLength
        self.blankToken = blankToken
        self.durations = durations
        self.maxSymbols = maxSymbols
        self.timeToSeconds = timeToSeconds
        self.decoder = decoder
        self.joint = joint
        self.totalJointOutputs = blankToken + 1 + durations.count

        let projected = joint.projectEncoder(features)
        eval(projected)
        self.allEncProjected = projected
        self.targetDtype = projected.dtype
    }

    public func initialPredictorState() -> State {
        let (decOut, (h, c)) = decoder(nil, hc: nil)
        let decOutCast = decOut.dtype == targetDtype ? decOut : decOut.asType(targetDtype)
        let nextHC = (
            h.dtype == targetDtype ? h : h.asType(targetDtype),
            c.dtype == targetDtype ? c : c.asType(targetDtype)
        )
        let predProj = joint.projectPredictor(decOutCast)
        // Leave lazy: materialized in the same single `eval` as the next joint step.
        return State(
            stateID: allocateStateID(),
            lastToken: blankToken,
            decoderHidden: nil,
            predProjected: predProj,
            nextHidden: nextHC
        )
    }

    public func advancePredictor(from state: State, emittedToken: Int) -> State {
        let tokArray = MLXArray([Int32(emittedToken)]).reshaped([1, 1])
        let (decOut, (h, c)) = decoder(tokArray, hc: state.nextHidden)
        let decOutCast = decOut.dtype == targetDtype ? decOut : decOut.asType(targetDtype)
        let nextHC = (
            h.dtype == targetDtype ? h : h.asType(targetDtype),
            c.dtype == targetDtype ? c : c.asType(targetDtype)
        )
        let predProj = joint.projectPredictor(decOutCast)
        // Leave lazy: materialized with the next joint evaluation in ONE Metal submit.
        return State(
            stateID: allocateStateID(),
            lastToken: emittedToken,
            decoderHidden: state.nextHidden,
            predProjected: predProj,
            nextHidden: nextHC
        )
    }

    public func advancePredictors(requests: [(state: State, emittedToken: Int)]) -> [State] {
        guard !requests.isEmpty else { return [] }
        // Deduplicate identical `(parentStateID, emittedToken)` pairs (e.g. duration branches)
        // and leave lazy so predictor LSTM + projection fuse into the next joint `eval`
        // without an extra GPU->CPU synchronization barrier per emitted token.
        struct Key: Hashable {
            let parentID: Int
            let token: Int
        }
        var uniqueMap: [Key: Int] = [:]
        var uniqueStates: [State] = []
        uniqueStates.reserveCapacity(requests.count)
        var resultIndices: [Int] = []
        resultIndices.reserveCapacity(requests.count)

        for req in requests {
            let key = Key(parentID: req.state.stateID, token: req.emittedToken)
            if let existingIdx = uniqueMap[key] {
                resultIndices.append(existingIdx)
                continue
            }
            let tokArray = MLXArray([Int32(req.emittedToken)]).reshaped([1, 1])
            let (decOut, (h, c)) = decoder(tokArray, hc: req.state.nextHidden)
            let decOutCast = decOut.dtype == targetDtype ? decOut : decOut.asType(targetDtype)
            let nextH = h.dtype == targetDtype ? h : h.asType(targetDtype)
            let nextC = c.dtype == targetDtype ? c : c.asType(targetDtype)
            let predProj = joint.projectPredictor(decOutCast)
            let idx = uniqueStates.count
            uniqueMap[key] = idx
            resultIndices.append(idx)
            uniqueStates.append(
                State(
                    stateID: allocateStateID(),
                    lastToken: req.emittedToken,
                    decoderHidden: req.state.nextHidden,
                    predProjected: predProj,
                    nextHidden: (nextH, nextC)
                )
            )
        }
        return resultIndices.map { uniqueStates[$0] }
    }

    public func evaluateJoint(
        frame: Int,
        states: [State]
    ) -> [(tokenLogits: [Float], durationLogits: [Float])] {
        guard !states.isEmpty else { return [] }
        let encSlice = allEncProjected[0..., frame..<(frame + 1), 0...]
        let predBatch: MLXArray
        if states.count == 1 {
            predBatch = states[0].predProjected
        } else {
            predBatch = concatenated(states.map(\.predProjected), axis: 0)
        }

        let jointOut = joint.forwardWithProjected(encProjected: encSlice, predProjected: predBatch)
        let flat = jointOut.reshaped([states.count, totalJointOutputs]).asType(.float32)
        let pendingHidden = pendingHiddenTensors(for: states)
        if pendingHidden.isEmpty {
            eval(flat)
        } else {
            eval([flat] + pendingHidden)
        }
        let allValues = flat.asArray(Float.self)

        let tokCount = blankToken + 1
        var out: [(tokenLogits: [Float], durationLogits: [Float])] = []
        out.reserveCapacity(states.count)
        for b in 0..<states.count {
            let base = b * totalJointOutputs
            let tokSlice = Array(allValues[base..<(base + tokCount)])
            let durSlice = Array(allValues[(base + tokCount)..<(base + totalJointOutputs)])
            out.append((tokenLogits: tokSlice, durationLogits: durSlice))
        }
        return out
    }

    /// GPU-accelerated batched joint evaluation returning `logSoftmax` log-probabilities
    /// for tokens and durations in ONE Metal dispatch + ONE transfer.
    public func evaluateJointLogProbs(
        frame: Int,
        states: [State]
    ) -> [(tokenLogProbs: [Float], durationLogProbs: [Float])] {
        guard !states.isEmpty else { return [] }
        let encSlice = allEncProjected[0..., frame..<(frame + 1), 0...]
        let predBatch: MLXArray
        if states.count == 1 {
            predBatch = states[0].predProjected
        } else {
            predBatch = concatenated(states.map(\.predProjected), axis: 0)
        }

        let jointOut = joint.forwardWithProjected(encProjected: encSlice, predProjected: predBatch)
        let flat = jointOut.reshaped([states.count, totalJointOutputs]).asType(.float32)
        let tokCount = blankToken + 1
        let tokLP = MLXNN.logSoftmax(flat[0..., 0..<tokCount], axis: -1)
        let durLP = MLXNN.logSoftmax(flat[0..., tokCount...], axis: -1)
        let pendingHidden = pendingHiddenTensors(for: states)
        if pendingHidden.isEmpty {
            eval(tokLP, durLP)
        } else {
            eval([tokLP, durLP] + pendingHidden)
        }

        let tokValues = tokLP.asArray(Float.self)
        let durValues = durLP.asArray(Float.self)
        let durCount = durations.count

        var out: [(tokenLogProbs: [Float], durationLogProbs: [Float])] = []
        out.reserveCapacity(states.count)
        for b in 0..<states.count {
            let tBase = b * tokCount
            let dBase = b * durCount
            out.append((
                tokenLogProbs: Array(tokValues[tBase..<(tBase + tokCount)]),
                durationLogProbs: Array(durValues[dBase..<(dBase + durCount)])
            ))
        }
        return out
    }

    /// GPU-accelerated sparse joint evaluation transferring only `O(B * (8 + M))`
    /// scalars (blankLP, top-1 non-blank, top-K cutoff, 5 duration log-probs, and
    /// the `M` automaton token log-probs) instead of `B * 8193` floats per frame,
    /// fused with any pending predictor LSTM steps in ONE Metal dispatch + sync.
    /// Mathematically identical to `evaluateJointLogProbs` + CPU `topKIndices`.
    public func evaluateJointSparse(
        frame: Int,
        states: [State],
        queriedTokenIDs: [Int],
        topK: Int
    ) -> [TDTSparseJointOutput] {
        guard !states.isEmpty else { return [] }
        let encSlice = allEncProjected[0..., frame..<(frame + 1), 0...]
        let predBatch: MLXArray
        if states.count == 1 {
            predBatch = states[0].predProjected
        } else {
            predBatch = concatenated(states.map(\.predProjected), axis: 0)
        }

        let jointOut = joint.forwardWithProjected(encProjected: encSlice, predProjected: predBatch)
        let flat = jointOut.reshaped([states.count, totalJointOutputs]).asType(.float32)
        let tokCount = blankToken + 1
        let tokLogits = flat[0..., 0..<tokCount]
        let tokLogZ = tokLogits.logSumExp(axis: -1, keepDims: true)
        let blankLP = tokLogits[0..., blankToken..<(blankToken + 1)] - tokLogZ

        let nbLogits = tokLogits[0..., 0..<blankToken]
        let topNBIdx = argMax(nbLogits, axis: -1)
        let topNBVal = nbLogits.max(axis: -1, keepDims: true)
        let topNBLP = topNBVal - tokLogZ

        let effectiveK = min(max(1, topK), blankToken)
        let kthAscIdx = blankToken - effectiveK
        let kthVal = partitioned(nbLogits, kth: kthAscIdx, axis: -1)[0..., kthAscIdx..<(kthAscIdx + 1)]
        let topKLP = kthVal - tokLogZ

        let durLP = MLXNN.logSoftmax(flat[0..., tokCount...], axis: -1)
        let durCount = durations.count

        let autoCount = queriedTokenIDs.count
        let packedFloats: MLXArray
        if autoCount > 0 {
            let idxArray: MLXArray
            if cachedQueriedTokenIDs == queriedTokenIDs, let existing = cachedQueriedIndexArray {
                idxArray = existing
            } else {
                let clamped = queriedTokenIDs.map { id -> Int32 in
                    (id >= 0 && id < blankToken) ? Int32(id) : 0
                }
                let built = MLXArray(clamped)
                cachedQueriedTokenIDs = queriedTokenIDs
                cachedQueriedIndexArray = built
                idxArray = built
            }
            let autoLP = nbLogits.take(idxArray, axis: -1) - tokLogZ
            packedFloats = concatenated([blankLP, topNBLP, topKLP, durLP, autoLP], axis: -1)
        } else {
            packedFloats = concatenated([blankLP, topNBLP, topKLP, durLP], axis: -1)
        }

        let pendingHidden = pendingHiddenTensors(for: states)
        if pendingHidden.isEmpty {
            eval(topNBIdx, packedFloats)
        } else {
            eval([topNBIdx, packedFloats] + pendingHidden)
        }

        let topNBIdxVals = topNBIdx.asArray(Int32.self)
        let packedVals = packedFloats.asArray(Float.self)
        let rowStride = 3 + durCount + autoCount

        var out: [TDTSparseJointOutput] = []
        out.reserveCapacity(states.count)
        for b in 0..<states.count {
            let base = b * rowStride
            let durStart = base + 3
            let autoStart = durStart + durCount
            let durSlice = Array(packedVals[durStart..<autoStart])
            var queriedSlice = autoCount > 0
                ? Array(packedVals[autoStart..<(autoStart + autoCount)])
                : []
            for (qIdx, tokID) in queriedTokenIDs.enumerated() where tokID < 0 || tokID >= blankToken {
                queriedSlice[qIdx] = -.infinity
            }
            out.append(
                TDTSparseJointOutput(
                    blankLogProb: packedVals[base],
                    topNonBlankToken: Int(topNBIdxVals[b]),
                    topNonBlankLogProb: packedVals[base + 1],
                    topKThresholdLogProb: packedVals[base + 2],
                    durationLogProbs: durSlice,
                    queriedTokenLogProbs: queriedSlice
                )
            )
        }
        return out
    }
}

// MARK: - Track C2 Algorithms (C2.0 Instrumentation, C2.1 Greedy, C2.2 Beam)

public enum ParakeetTDTBiasingAlgorithms {

    // MARK: - Math Helpers

    @inline(__always)
    static func logSoftmax(_ logits: [Float]) -> [Float] {
        guard !logits.isEmpty else { return [] }
        var maxVal = -Float.infinity
        for x in logits where x > maxVal { maxVal = x }
        var sumExp: Double = 0
        for x in logits {
            sumExp += exp(Double(x - maxVal))
        }
        let logZ = maxVal + Float(log(sumExp))
        var out = [Float](repeating: 0, count: logits.count)
        for i in 0..<logits.count {
            out[i] = logits[i] - logZ
        }
        return out
    }

    @inline(__always)
    static func argMax(_ values: [Float]) -> (index: Int, value: Float) {
        var bestIdx = 0
        var bestVal = -Float.infinity
        for i in 0..<values.count where values[i] > bestVal {
            bestVal = values[i]
            bestIdx = i
        }
        return (bestIdx, bestVal)
    }

    /// Return top-K indices in `0..<limit` sorted descending by `values[idx]`.
    static func topKIndices(
        _ values: [Float],
        limit: Int,
        k: Int
    ) -> [(index: Int, value: Float)] {
        let cap = min(k, limit)
        guard cap > 0 else { return [] }
        var best: [(index: Int, value: Float)] = []
        best.reserveCapacity(cap + 1)
        var minInBest = -Float.infinity

        for i in 0..<limit {
            let v = values[i]
            if best.count < cap || v > minInBest {
                var insertAt = best.count
                while insertAt > 0 && v > best[insertAt - 1].value {
                    insertAt -= 1
                }
                best.insert((i, v), at: insertAt)
                if best.count > cap {
                    best.removeLast()
                }
                minInBest = best.last?.value ?? -Float.infinity
            }
        }
        return best
    }

    @inline(__always)
    static func advanceTime(
        frame: Int,
        duration: Int,
        zeroDurCount: Int,
        maxSymbols: Int
    ) -> (nextFrame: Int, nextZeroDurCount: Int) {
        if duration != 0 {
            return (frame + duration, 0)
        }
        let nextCount = zeroDurCount + 1
        if nextCount >= maxSymbols {
            return (frame + 1, 0)
        }
        return (frame, nextCount)
    }

    // MARK: - C2.0 Unbiased Decoder Instrumentation

    /// Run exact unbiased TDT greedy decoding while recording per-step blank margins,
    /// duration distributions, top-K non-blank tokens, and exact 1-based ranks of
    /// `queriedTokens`.
    public static func decodeWithInstrumentation<E: TDTStepEvaluator>(
        evaluator: E,
        tokenizer: Tokenizer,
        queriedTokens: Set<Int> = [],
        topK: Int = 32
    ) -> TDTInstrumentationResult {
        var state = evaluator.initialPredictorState()
        var hypothesis: [AlignedToken] = []
        hypothesis.reserveCapacity(evaluator.maxLength / 4)
        var steps: [TDTStepInstrumentation] = []
        steps.reserveCapacity(evaluator.maxLength)

        var time = 0
        var zeroDurCount = 0
        var stepIndex = 0
        let blankToken = evaluator.blankToken

        while time < evaluator.maxLength {
            let evalOut = evaluator.evaluateJoint(frame: time, states: [state])[0]
            let tokenLogits = evalOut.tokenLogits
            let durationLogits = evalOut.durationLogits

            let tokenLogProbs = logSoftmax(tokenLogits)
            let durLogProbs = logSoftmax(durationLogits)

            let blankLogit = tokenLogits[blankToken]
            let blankLogProb = tokenLogProbs[blankToken]

            // Top-K non-blank tokens
            let topKNonBlankPairs = topKIndices(tokenLogits, limit: blankToken, k: max(1, topK))
            let topNB = topKNonBlankPairs[0]
            let topNBLogProb = tokenLogProbs[topNB.index]

            // Exact greedy argmax over 0...blankToken (matches TDTDecoder.decode)
            let predToken = blankLogit > topNB.value ? blankToken : topNB.index
            let durArgmax = argMax(durationLogits).index
            let durFrames = evaluator.durations[durArgmax]

            // Compute exact 1-based ranks for all queried target tokens.
            var queriedObs: [Int: TDTTokenRankObservation] = [:]
            if !queriedTokens.isEmpty {
                queriedObs.reserveCapacity(queriedTokens.count)
                for q in queriedTokens where q >= 0 && q < blankToken {
                    let qLogit = tokenLogits[q]
                    let qLogProb = tokenLogProbs[q]
                    var higherNonBlank = 0
                    for v in 0..<blankToken where tokenLogits[v] > qLogit {
                        higherNonBlank += 1
                    }
                    let rankNB = higherNonBlank + 1
                    let rankAll = rankNB + (blankLogit > qLogit ? 1 : 0)
                    queriedObs[q] = TDTTokenRankObservation(
                        tokenID: q,
                        rankAmongNonBlank: rankNB,
                        rankAmongAll: rankAll,
                        logit: qLogit,
                        logProb: qLogProb,
                        marginToTopNonBlank: topNB.value - qLogit,
                        marginToBlank: blankLogit - qLogit
                    )
                }
            }

            let topKEntries = topKNonBlankPairs.map {
                TDTTopKToken(tokenID: $0.index, logit: $0.value, logProb: tokenLogProbs[$0.index])
            }

            steps.append(
                TDTStepInstrumentation(
                    stepIndex: stepIndex,
                    frameIndex: time,
                    emittedToken: predToken,
                    isBlank: predToken == blankToken,
                    durationIndex: durArgmax,
                    durationFrames: durFrames,
                    zeroDurCount: zeroDurCount,
                    blankLogit: blankLogit,
                    blankLogProb: blankLogProb,
                    topNonBlankToken: topNB.index,
                    topNonBlankLogit: topNB.value,
                    topNonBlankLogProb: topNBLogProb,
                    blankMarginLogit: blankLogit - topNB.value,
                    blankMarginLogProb: blankLogProb - topNBLogProb,
                    durationLogProbs: durLogProbs,
                    topKNonBlank: topKEntries,
                    queriedTokenRanks: queriedObs
                )
            )

            if predToken != blankToken {
                let startTime = Float(time) * evaluator.timeToSeconds
                let duration = Float(durFrames) * evaluator.timeToSeconds
                hypothesis.append(
                    AlignedToken(
                        id: predToken,
                        text: tokenizer.decode(token: predToken),
                        start: startTime,
                        duration: duration
                    )
                )
                state = evaluator.advancePredictor(from: state, emittedToken: predToken)
            }

            let (nextTime, nextZero) = advanceTime(
                frame: time,
                duration: durFrames,
                zeroDurCount: zeroDurCount,
                maxSymbols: evaluator.maxSymbols
            )
            time = nextTime
            zeroDurCount = nextZero
            stepIndex += 1
        }

        return TDTInstrumentationResult(
            tokens: hypothesis,
            totalFrames: evaluator.maxLength,
            steps: steps
        )
    }

    // MARK: - C2.1 Blank-Guarded Greedy Baseline

    /// Track C2.1: Blank-guarded greedy biasing.
    ///
    /// Hard invariants:
    /// - Never boosts `blankToken` (blank logit is strictly unmodified).
    /// - Bounds eligibility against both blank margin (`blankLogit - topNonBlankLogit <= greedyMaxBlankMargin`)
    ///   and top-token margin (`topNonBlankLogit - candidateLogit <= greedyMaxTopTokenMargin`)
    ///   plus candidate rank cap (`rank <= greedyMaxCandidateRank`).
    /// - Suppresses biasing entirely on digital silence (`audioRMS < silenceRMSThreshold`).
    public static func decodeBlankGuardedGreedy<E: TDTStepEvaluator>(
        evaluator: E,
        tokenizer: Tokenizer,
        automaton: ParakeetBiasingAutomaton,
        config: ParakeetBiasingConfig,
        audioRMS: Float? = nil
    ) -> TDTBiasedDecodeResult {
        let suppressed = (audioRMS != nil && audioRMS! < config.silenceRMSThreshold)
        let active = !suppressed && !automaton.isEmpty && config.greedyBoost > 0

        var state = evaluator.initialPredictorState()
        var hypothesis: [AlignedToken] = []
        hypothesis.reserveCapacity(evaluator.maxLength / 4)

        var time = 0
        var zeroDurCount = 0
        var automatonState = 0
        var boostedSteps = 0
        var totalSteps = 0
        let acousticLogProb: Float = 0

        let blankToken = evaluator.blankToken

        while time < evaluator.maxLength {
            let evalOut = evaluator.evaluateJoint(frame: time, states: [state])[0]
            let tokenLogits = evalOut.tokenLogits
            let durationLogits = evalOut.durationLogits

            let blankLogit = tokenLogits[blankToken]
            var topNBToken = 0
            var topNBLogit = -Float.infinity
            for v in 0..<blankToken where tokenLogits[v] > topNBLogit {
                topNBLogit = tokenLogits[v]
                topNBToken = v
            }

            let unbiasedToken = blankLogit > topNBLogit ? blankToken : topNBToken
            var chosenToken = unbiasedToken

            // Blank-guarded eligibility check:
            // 1. NEVER boost `blankToken`.
            // 2. Skip if blank exceeds top non-blank by more than `greedyMaxBlankMargin`.
            if active && (blankLogit - topNBLogit) <= config.greedyMaxBlankMargin {
                let candidates = automaton.activeContinuationTokens(from: automatonState)
                var bestScore = max(blankLogit, topNBLogit)
                var bestCandToken: Int?

                for cand in candidates where cand >= 0 && cand < blankToken {
                    let candLogit = tokenLogits[cand]
                    // Bound eligibility against top non-blank token margin.
                    guard (topNBLogit - candLogit) <= config.greedyMaxTopTokenMargin else {
                        continue
                    }
                    // Verify 1-based non-blank rank <= greedyMaxCandidateRank.
                    if config.greedyMaxCandidateRank < blankToken {
                        var higherCount = 0
                        for v in 0..<blankToken where tokenLogits[v] > candLogit {
                            higherCount += 1
                            if higherCount >= config.greedyMaxCandidateRank {
                                break
                            }
                        }
                        if higherCount >= config.greedyMaxCandidateRank {
                            continue
                        }
                    }

                    let boosted = candLogit + config.greedyBoost
                    if boosted > bestScore {
                        bestScore = boosted
                        bestCandToken = cand
                    }
                }

                if let selected = bestCandToken {
                    chosenToken = selected
                    if selected != unbiasedToken {
                        boostedSteps += 1
                    }
                }
            }

            let durArgmax = argMax(durationLogits).index
            let durFrames = evaluator.durations[durArgmax]

            if chosenToken != blankToken {
                let startTime = Float(time) * evaluator.timeToSeconds
                let duration = Float(durFrames) * evaluator.timeToSeconds
                hypothesis.append(
                    AlignedToken(
                        id: chosenToken,
                        text: tokenizer.decode(token: chosenToken),
                        start: startTime,
                        duration: duration
                    )
                )
                state = evaluator.advancePredictor(from: state, emittedToken: chosenToken)
                automatonState = automaton.step(from: automatonState, token: chosenToken).nextState
                // Preserve greedy root reset on completed leaves so overlapping phrases
                // (`New York` / `York City`) do not chain via failure links (engine#332).
                if automaton.isCompletedLeaf(state: automatonState) {
                    automatonState = 0
                }
            }

            let (nextTime, nextZero) = advanceTime(
                frame: time,
                duration: durFrames,
                zeroDurCount: zeroDurCount,
                maxSymbols: evaluator.maxSymbols
            )
            time = nextTime
            zeroDurCount = nextZero
            totalSteps += 1
        }

        return TDTBiasedDecodeResult(
            tokens: hypothesis,
            mode: .blankGuardedGreedy,
            suppressedForSilence: suppressed,
            biasingActive: active,
            usedUnbiasedFallback: boostedSteps == 0,
            winningLogProb: acousticLogProb,
            winningAcousticLogProb: acousticLogProb,
            winningBiasingScore: 0,
            unbiasedLogProb: acousticLogProb,
            eosRefundApplied: 0,
            completedBiasedTokens: 0,
            boostedStepCount: boostedSteps,
            totalSteps: totalSteps
        )
    }

    // MARK: - C2.2 Bounded Time-Synchronous Completion-Reward Beam

    private struct PendingNonBlankExpansion<PredictorState> {
        let parentState: PredictorState
        let emittedToken: Int
        let startTime: Float
        let tokenDuration: Float
        let nextFrame: Int
        let durationFrames: Int
        let nextZeroDurCount: Int
        let nextAutomatonState: Int
        let acousticLogProb: Float
        let biasingScore: Float
        let logProb: Float
        let completedBiasedTokens: Int
        let isUnbiased: Bool
        let parentTokens: [AlignedToken]
    }

    /// Track C2.2: Bounded time-synchronous completion-reward beam search with EOS refund.
    ///
    /// - Carries `(predictor_state, last_token, frame_idx, duration, zero_dur_count, automaton_state, log_prob)`
    ///   in every `TDTBeamHypothesisState`.
    /// - Always retains the exact unbiased greedy hypothesis (`isUnbiased == true`).
    /// - Never boosts blank (`Δ = 0` on blank transitions, preserving `automatonState`).
    /// - Applies `Δ_t = λ * R_complete(s, t) + Φ(s') - Φ(s)` on non-blank transitions.
    /// - Applies exact EOS refund `-Φ(s_T)` to every hypothesis at `frameIdx >= maxLength`.
    public static func decodeCompletionRewardBeam<E: TDTStepEvaluator>(
        evaluator: E,
        tokenizer: Tokenizer,
        automaton: ParakeetBiasingAutomaton,
        config: ParakeetBiasingConfig,
        audioRMS: Float? = nil
    ) -> TDTBiasedDecodeResult {
        let suppressed = (audioRMS != nil && audioRMS! < config.silenceRMSThreshold)
        let active = !suppressed && !automaton.isEmpty && config.completionLambda > 0

        // Fast exact unbiased fallback when biasing is suppressed or empty.
        if !active {
            let unbiased = decodeUnbiasedGreedyViaEvaluator(evaluator: evaluator, tokenizer: tokenizer)
            return TDTBiasedDecodeResult(
                tokens: unbiased.tokens,
                mode: .completionRewardBeam,
                suppressedForSilence: suppressed,
                biasingActive: false,
                usedUnbiasedFallback: true,
                winningLogProb: unbiased.logProb,
                winningAcousticLogProb: unbiased.logProb,
                winningBiasingScore: 0,
                unbiasedLogProb: unbiased.logProb,
                eosRefundApplied: 0,
                completedBiasedTokens: 0,
                boostedStepCount: 0,
                totalSteps: unbiased.steps
            )
        }

        typealias Hyp = TDTBeamHypothesisState<E.PredictorState>
        let maxLen = evaluator.maxLength
        let blankToken = evaluator.blankToken

        var buckets = [[Hyp]](repeating: [], count: maxLen + 1)
        let initPred = evaluator.initialPredictorState()
        buckets[0].append(
            Hyp(
                predictorState: initPred,
                lastToken: blankToken,
                frameIdx: 0,
                duration: 0,
                zeroDurCount: 0,
                automatonState: 0,
                logProb: 0,
                acousticLogProb: 0,
                biasingScore: 0,
                completedBiasedTokens: 0,
                isUnbiased: true,
                tokens: []
            )
        )

        var totalSteps = 0
        var boostedSteps = 0

        for t in 0..<maxLen {
            guard !buckets[t].isEmpty else { continue }

            // Inner loop handles d == 0 zero-duration emissions at frame `t`.
            // Guaranteed to terminate because `zeroDurCount` reaches `maxSymbols` -> `nextFrame = t + 1`.
            while !buckets[t].isEmpty {
                let activeHyps = pruneBucket(
                    buckets[t],
                    beamWidth: config.beamWidth,
                    scoreMargin: config.beamScorePruneMargin
                )
                buckets[t].removeAll(keepingCapacity: true)

                let jointOutputs = evaluator.evaluateJointSparse(
                    frame: t,
                    states: activeHyps.map(\.predictorState),
                    queriedTokenIDs: automaton.allTrieTokenIDs,
                    topK: config.topKNonBlank
                )
                totalSteps += 1

                var pendingNonBlank: [PendingNonBlankExpansion<E.PredictorState>] = []
                pendingNonBlank.reserveCapacity(activeHyps.count * 3)

                for (hIdx, hyp) in activeHyps.enumerated() {
                    let row = jointOutputs[hIdx]
                    let durLP = row.durationLogProbs

                    let blankLP = row.blankLogProb
                    let topNBToken = row.topNonBlankToken
                    let topNBLP = row.topNonBlankLogProb
                    let blankMarginLP = blankLP - topNBLP

                    let durRanked = topKIndices(durLP, limit: evaluator.durations.count, k: 2)
                    let bestDurIdx = durRanked[0].index
                    let bestDurFrames = evaluator.durations[bestDurIdx]

                    // Best strictly positive duration for beam blank transitions (avoids zero-dur blank loop).
                    var bestPosDurIdx = bestDurIdx
                    if evaluator.durations[bestPosDurIdx] <= 0 {
                        var bestPosLP = -Float.infinity
                        for (di, d) in evaluator.durations.enumerated() where d > 0 {
                            if durLP[di] > bestPosLP {
                                bestPosLP = durLP[di]
                                bestPosDurIdx = di
                            }
                        }
                    }

                    // 1. Retained unbiased greedy hypothesis (ALWAYS preserved, exact greedy rule).
                    if hyp.isUnbiased {
                        let greedyToken = blankLP > topNBLP ? blankToken : topNBToken
                        let (nextFrame, nextZero) = advanceTime(
                            frame: t,
                            duration: bestDurFrames,
                            zeroDurCount: hyp.zeroDurCount,
                            maxSymbols: evaluator.maxSymbols
                        )
                        let targetBucket = min(maxLen, nextFrame)

                        if greedyToken == blankToken {
                            let newAc = hyp.acousticLogProb + blankLP + durLP[bestDurIdx]
                            var nextUnbiased = hyp
                            nextUnbiased.frameIdx = targetBucket
                            nextUnbiased.duration = bestDurFrames
                            nextUnbiased.zeroDurCount = nextZero
                            nextUnbiased.automatonState = 0
                            nextUnbiased.acousticLogProb = newAc
                            nextUnbiased.biasingScore = 0
                            nextUnbiased.logProb = newAc
                            nextUnbiased.isUnbiased = true
                            buckets[targetBucket].append(nextUnbiased)
                        } else {
                            let newAc = hyp.acousticLogProb + topNBLP + durLP[bestDurIdx]
                            pendingNonBlank.append(
                                PendingNonBlankExpansion(
                                    parentState: hyp.predictorState,
                                    emittedToken: greedyToken,
                                    startTime: Float(t) * evaluator.timeToSeconds,
                                    tokenDuration: Float(bestDurFrames) * evaluator.timeToSeconds,
                                    nextFrame: targetBucket,
                                    durationFrames: bestDurFrames,
                                    nextZeroDurCount: nextZero,
                                    nextAutomatonState: 0,
                                    acousticLogProb: newAc,
                                    biasingScore: 0,
                                    logProb: newAc,
                                    completedBiasedTokens: 0,
                                    isUnbiased: true,
                                    parentTokens: hyp.tokens
                                )
                            )
                        }
                    }

                    // 2. Beam blank transition (NEVER boosted! Δ = 0, preserves automatonState).
                    //    Fast path: only spawn blank when blank is winning or competitive with topNB
                    //    (avoids spawning doomed blank hypotheses on high-confidence speech frames).
                    let unbiasedAlreadyEmittedBlank = hyp.isUnbiased && (blankLP > topNBLP)
                    let blankCompetitive = (blankLP >= topNBLP - config.beamMaxBlankMargin)
                    if !unbiasedAlreadyEmittedBlank && (blankLP > topNBLP || (blankCompetitive && !hyp.isUnbiased)) {
                        let posDurFrames = evaluator.durations[bestPosDurIdx]
                        let nextBlankFrame = min(maxLen, t + max(1, posDurFrames))
                        let newAc = hyp.acousticLogProb + blankLP + durLP[bestPosDurIdx]
                        var blankChild = hyp
                        blankChild.frameIdx = nextBlankFrame
                        blankChild.duration = posDurFrames
                        blankChild.zeroDurCount = 0
                        blankChild.acousticLogProb = newAc
                        blankChild.logProb = newAc + hyp.biasingScore
                        blankChild.isUnbiased = false
                        buckets[nextBlankFrame].append(blankChild)
                    }

                    // Fast path: on strongly blank-dominated frames (`blankMarginLP > beamMaxBlankMargin`),
                    // biasing is ineligible and blank dominates -> skip non-blank LSTM expansions entirely.
                    let allowAutomatonBoost = (blankMarginLP <= config.beamMaxBlankMargin)
                    if !allowAutomatonBoost && blankLP > topNBLP {
                        continue
                    }

                    // 3. Candidate non-blank transitions (lazy beam: only branch off greedy on
                    //    plausible automaton edges, keeping non-entity frames single-path fast).
                    let activeSlots = allowAutomatonBoost
                        ? automaton.activeContinuationTokenSlots[hyp.automatonState]
                        : []

                    var candTokens: [(tokenID: Int, logProb: Float)] = []
                    candTokens.reserveCapacity(6)

                    func appendCandidate(_ tokenID: Int, _ logProb: Float) {
                        for existing in candTokens where existing.tokenID == tokenID {
                            return
                        }
                        candTokens.append((tokenID, logProb))
                    }

                    // Expand top-1 non-blank for non-unbiased hypotheses on speech frames
                    // (or when abandoning a partial match on borderline frames).
                    if !hyp.isUnbiased && (blankLP <= topNBLP || hyp.automatonState != 0) {
                        appendCandidate(topNBToken, topNBLP)
                    } else if hyp.isUnbiased && blankLP <= topNBLP
                        && activeSlots.contains(where: { $0.tokenID == topNBToken }) {
                        // Allow unbiased hypothesis to enter the trie on its own top-1 token.
                        appendCandidate(topNBToken, topNBLP)
                    }

                    // Add top-K acoustic tokens that enter or continue the automaton.
                    if allowAutomatonBoost {
                        let kthLP = row.topKThresholdLogProb
                        let queriedLPs = row.queriedTokenLogProbs
                        for entry in activeSlots {
                            let lp = queriedLPs[entry.slot]
                            if lp >= kthLP && (topNBLP - lp) <= config.beamMaxTokenMargin {
                                appendCandidate(entry.tokenID, lp)
                            }
                        }
                        if hyp.automatonState != 0 {
                            for child in automaton.directChildTokenSlots[hyp.automatonState] {
                                guard child.tokenID >= 0 && child.tokenID < blankToken else { continue }
                                let lp = queriedLPs[child.slot]
                                if (topNBLP - lp) <= config.beamMaxTokenMargin {
                                    appendCandidate(child.tokenID, lp)
                                }
                            }
                        }
                    }

                    for cand in candTokens {
                        let candTok = cand.tokenID
                        let candLP = cand.logProb
                        let tr = automaton.step(from: hyp.automatonState, token: candTok)

                        // Do not spawn a duplicate non-trie child off the unbiased hyp when it's
                        // identical to the retained unbiased greedy non-blank move.
                        if hyp.isUnbiased && !tr.isTrieMatch && candTok == topNBToken && blankLP <= topNBLP {
                            continue
                        }

                        // Gate positive biasing deltas behind blank & acoustic token margins.
                        var effectiveDelta = tr.delta
                        var effectiveNextState = tr.nextState
                        var effectiveCompleted = tr.completedTokens
                        if tr.isTrieMatch {
                            let withinAcoustic = allowAutomatonBoost
                                && (topNBLP - candLP) <= config.beamMaxTokenMargin
                            if !withinAcoustic {
                                effectiveNextState = 0
                                // Preserve any word-boundary completion earned by leaving `hyp.automatonState`,
                                // while declining to enter a new out-of-margin trie state.
                                effectiveDelta = automaton.completionLambda * tr.completionReward
                                    - automaton.potential(of: hyp.automatonState)
                                effectiveCompleted = tr.completedTokens
                            } else if effectiveDelta > 0 {
                                boostedSteps += 1
                            }
                        } else if effectiveDelta > 0 {
                            boostedSteps += 1
                        }

                        // Expand second-best duration ONLY on active trie-matching transitions
                        // (avoids 2x duration branching on regular non-hotword words).
                        var durIndices: [Int] = [bestDurIdx]
                        if tr.isTrieMatch, config.topKDurations > 1, durRanked.count > 1 {
                            let second = durRanked[1]
                            if (durRanked[0].value - second.value) <= config.secondDurationMargin {
                                durIndices.append(second.index)
                            }
                        }

                        for durIdx in durIndices {
                            let dFrames = evaluator.durations[durIdx]
                            let (nextFrame, nextZero) = advanceTime(
                                frame: t,
                                duration: dFrames,
                                zeroDurCount: hyp.zeroDurCount,
                                maxSymbols: evaluator.maxSymbols
                            )
                            let targetBucket = min(maxLen, nextFrame)
                            let newAc = hyp.acousticLogProb + candLP + durLP[durIdx]
                            let newBias = hyp.biasingScore + effectiveDelta
                            let newTotal = newAc + newBias

                            pendingNonBlank.append(
                                PendingNonBlankExpansion(
                                    parentState: hyp.predictorState,
                                    emittedToken: candTok,
                                    startTime: Float(t) * evaluator.timeToSeconds,
                                    tokenDuration: Float(dFrames) * evaluator.timeToSeconds,
                                    nextFrame: targetBucket,
                                    durationFrames: dFrames,
                                    nextZeroDurCount: nextZero,
                                    nextAutomatonState: effectiveNextState,
                                    acousticLogProb: newAc,
                                    biasingScore: newBias,
                                    logProb: newTotal,
                                    completedBiasedTokens: hyp.completedBiasedTokens + effectiveCompleted,
                                    isUnbiased: false,
                                    parentTokens: hyp.tokens
                                )
                            )
                        }
                    }
                }

                // Pre-prune non-blank expansions before invoking batched PredictNetwork.
                // Terminal expansions (`nextFrame >= maxLen`) are separated and ranked by their
                // exact EOS-adjusted score (including `-Φ(s_T)` refund and EOS boundary completion)
                // BEFORE expansion-cap pruning so unfinished matches with temporary potential
                // cannot evict a completed phrase.
                if !pendingNonBlank.isEmpty {
                    var nonTerminal: [PendingNonBlankExpansion<E.PredictorState>] = []
                    var terminal: [PendingNonBlankExpansion<E.PredictorState>] = []
                    nonTerminal.reserveCapacity(pendingNonBlank.count)
                    for exp in pendingNonBlank {
                        if exp.nextFrame >= maxLen {
                            terminal.append(exp)
                        } else {
                            nonTerminal.append(exp)
                        }
                    }

                    if !nonTerminal.isEmpty {
                        let surviving = prePrunePendingExpansions(
                            nonTerminal,
                            beamWidth: config.beamWidth
                        )
                        let predStates = evaluator.advancePredictors(
                            requests: surviving.map { ($0.parentState, $0.emittedToken) }
                        )

                        for (idx, exp) in surviving.enumerated() {
                            var newTokens = exp.parentTokens
                            newTokens.append(
                                AlignedToken(
                                    id: exp.emittedToken,
                                    text: tokenizer.decode(token: exp.emittedToken),
                                    start: exp.startTime,
                                    duration: exp.tokenDuration
                                )
                            )
                            buckets[exp.nextFrame].append(
                                Hyp(
                                    predictorState: predStates[idx],
                                    lastToken: exp.emittedToken,
                                    frameIdx: exp.nextFrame,
                                    duration: exp.durationFrames,
                                    zeroDurCount: exp.nextZeroDurCount,
                                    automatonState: exp.nextAutomatonState,
                                    logProb: exp.logProb,
                                    acousticLogProb: exp.acousticLogProb,
                                    biasingScore: exp.biasingScore,
                                    completedBiasedTokens: exp.completedBiasedTokens,
                                    isUnbiased: exp.isUnbiased,
                                    tokens: newTokens
                                )
                            )
                        }
                    }

                    if !terminal.isEmpty {
                        let survivingTerminal = prePruneTerminalExpansions(
                            terminal,
                            beamWidth: config.beamWidth,
                            automaton: automaton
                        )
                        for exp in survivingTerminal {
                            var newTokens = exp.parentTokens
                            newTokens.append(
                                AlignedToken(
                                    id: exp.emittedToken,
                                    text: tokenizer.decode(token: exp.emittedToken),
                                    start: exp.startTime,
                                    duration: exp.tokenDuration
                                )
                            )
                            // Hypotheses in `buckets[maxLen]` never evaluate PredictNetwork again.
                            buckets[maxLen].append(
                                Hyp(
                                    predictorState: exp.parentState,
                                    lastToken: exp.emittedToken,
                                    frameIdx: maxLen,
                                    duration: exp.durationFrames,
                                    zeroDurCount: exp.nextZeroDurCount,
                                    automatonState: exp.nextAutomatonState,
                                    logProb: exp.logProb,
                                    acousticLogProb: exp.acousticLogProb,
                                    biasingScore: exp.biasingScore,
                                    completedBiasedTokens: exp.completedBiasedTokens,
                                    isUnbiased: exp.isUnbiased,
                                    tokens: newTokens
                                )
                            )
                        }
                    }
                }
            }
        }

        // End of utterance: apply exact EOS transition (`λ * R_complete_EOS(s_T) - Φ(s_T)`)
        // to every finished hypothesis (EOS acts as a trailing word boundary and refunds `-Φ(s_T)`).
        var finished = buckets[maxLen]
        var rawStates = [Int](repeating: 0, count: finished.count)
        var unbiasedHyp: Hyp?
        var bestHyp: Hyp?
        var bestRefund: Float = 0

        for i in 0..<finished.count {
            let rawState = finished[i].automatonState
            rawStates[i] = rawState
            let eosTr = automaton.eosTransition(for: rawState)
            finished[i].biasingScore += eosTr.delta
            finished[i].logProb = finished[i].acousticLogProb + finished[i].biasingScore
            finished[i].completedBiasedTokens += eosTr.completedTokens
            finished[i].automatonState = 0

            if finished[i].isUnbiased {
                if unbiasedHyp == nil || finished[i].logProb > unbiasedHyp!.logProb {
                    unbiasedHyp = finished[i]
                }
            }
        }

        let baselineUnbiased = unbiasedHyp ?? finished.first

        for (i, hyp) in finished.enumerated() {
            // Acoustic-drop safety guard against the retained unbiased hypothesis:
            // prevents a biased path from sacrificing large acoustic likelihood elsewhere.
            if !hyp.isUnbiased,
               let base = baselineUnbiased,
               config.maxAcousticDropPerBiasedToken.isFinite {
                let acousticDrop = base.acousticLogProb - hyp.acousticLogProb
                let allowedDrop = hyp.completedBiasedTokens > 0
                    ? config.maxAcousticDropPerBiasedToken * Float(hyp.completedBiasedTokens)
                    : 0.0
                if acousticDrop > allowedDrop {
                    continue
                }
            }

            if bestHyp == nil || hyp.logProb > bestHyp!.logProb {
                bestHyp = hyp
                bestRefund = automaton.eosRefund(for: rawStates[i])
            }
        }

        guard let winner = bestHyp ?? baselineUnbiased else {
            return TDTBiasedDecodeResult(
                tokens: [],
                mode: .completionRewardBeam,
                suppressedForSilence: suppressed,
                biasingActive: active,
                usedUnbiasedFallback: true,
                winningLogProb: 0,
                winningAcousticLogProb: 0,
                winningBiasingScore: 0,
                unbiasedLogProb: 0,
                eosRefundApplied: 0,
                completedBiasedTokens: 0,
                boostedStepCount: boostedSteps,
                totalSteps: totalSteps
            )
        }

        return TDTBiasedDecodeResult(
            tokens: winner.tokens,
            mode: .completionRewardBeam,
            suppressedForSilence: suppressed,
            biasingActive: active,
            usedUnbiasedFallback: winner.isUnbiased,
            winningLogProb: winner.logProb,
            winningAcousticLogProb: winner.acousticLogProb,
            winningBiasingScore: winner.biasingScore,
            unbiasedLogProb: baselineUnbiased?.logProb ?? winner.logProb,
            eosRefundApplied: bestRefund,
            completedBiasedTokens: winner.completedBiasedTokens,
            boostedStepCount: boostedSteps,
            totalSteps: totalSteps
        )
    }

    // MARK: - Beam Pruning & Recombination Helpers

    private struct UnbiasedGreedyResult {
        let tokens: [AlignedToken]
        let logProb: Float
        let steps: Int
    }

    private static func decodeUnbiasedGreedyViaEvaluator<E: TDTStepEvaluator>(
        evaluator: E,
        tokenizer: Tokenizer
    ) -> UnbiasedGreedyResult {
        var state = evaluator.initialPredictorState()
        var hypothesis: [AlignedToken] = []
        hypothesis.reserveCapacity(evaluator.maxLength / 4)
        var time = 0
        var zeroDurCount = 0
        var totalLP: Float = 0
        var steps = 0
        let blankToken = evaluator.blankToken

        while time < evaluator.maxLength {
            let evalOut = evaluator.evaluateJoint(frame: time, states: [state])[0]
            let tokLP = logSoftmax(evalOut.tokenLogits)
            let durLP = logSoftmax(evalOut.durationLogits)
            let predToken = argMax(evalOut.tokenLogits).index
            let durIdx = argMax(evalOut.durationLogits).index
            let durFrames = evaluator.durations[durIdx]

            totalLP += tokLP[predToken] + durLP[durIdx]

            if predToken != blankToken {
                hypothesis.append(
                    AlignedToken(
                        id: predToken,
                        text: tokenizer.decode(token: predToken),
                        start: Float(time) * evaluator.timeToSeconds,
                        duration: Float(durFrames) * evaluator.timeToSeconds
                    )
                )
                state = evaluator.advancePredictor(from: state, emittedToken: predToken)
            }

            let (nextTime, nextZero) = advanceTime(
                frame: time,
                duration: durFrames,
                zeroDurCount: zeroDurCount,
                maxSymbols: evaluator.maxSymbols
            )
            time = nextTime
            zeroDurCount = nextZero
            steps += 1
        }
        return UnbiasedGreedyResult(tokens: hypothesis, logProb: totalLP, steps: steps)
    }

    private struct RecombinationKey: Hashable {
        let tokenIDs: [Int]
        let automatonState: Int
        let zeroDurCount: Int
    }

    private static func pruneBucket<S>(
        _ bucket: [TDTBeamHypothesisState<S>],
        beamWidth: Int,
        scoreMargin: Float
    ) -> [TDTBeamHypothesisState<S>] {
        guard bucket.count > 1 else { return bucket }

        var unbiased: TDTBeamHypothesisState<S>?
        var dedup: [RecombinationKey: TDTBeamHypothesisState<S>] = [:]
        dedup.reserveCapacity(bucket.count)

        for hyp in bucket {
            if hyp.isUnbiased {
                if unbiased == nil || hyp.logProb > unbiased!.logProb {
                    unbiased = hyp
                }
                continue
            }
            let key = RecombinationKey(
                tokenIDs: hyp.tokens.map(\.id),
                automatonState: hyp.automatonState,
                zeroDurCount: hyp.zeroDurCount
            )
            if let existing = dedup[key] {
                if hyp.logProb > existing.logProb {
                    dedup[key] = hyp
                }
            } else {
                dedup[key] = hyp
            }
        }

        var biased = Array(dedup.values)
        biased.sort { $0.logProb > $1.logProb }

        let bestScore = max(biased.first?.logProb ?? -Float.infinity, unbiased?.logProb ?? -Float.infinity)
        let threshold = bestScore - scoreMargin

        var kept: [TDTBeamHypothesisState<S>] = []
        kept.reserveCapacity(beamWidth + 1)
        if let u = unbiased {
            kept.append(u)
        }
        let maxBiased = max(1, beamWidth - (unbiased != nil ? 1 : 0))
        for hyp in biased {
            guard kept.count < (maxBiased + (unbiased != nil ? 1 : 0)) else { break }
            if hyp.logProb >= threshold {
                kept.append(hyp)
            }
        }
        return kept
    }

    private static func prePrunePendingExpansions<S>(
        _ pending: [PendingNonBlankExpansion<S>],
        beamWidth: Int
    ) -> [PendingNonBlankExpansion<S>] {
        let cap = max(4, beamWidth * 2)
        guard pending.count > cap else { return pending }

        var unbiased: [PendingNonBlankExpansion<S>] = []
        var biased: [PendingNonBlankExpansion<S>] = []
        for item in pending {
            if item.isUnbiased {
                unbiased.append(item)
            } else {
                biased.append(item)
            }
        }
        biased.sort { $0.logProb > $1.logProb }
        let limit = max(0, cap - unbiased.count)
        return unbiased + biased.prefix(limit)
    }

    private static func prePruneTerminalExpansions<S>(
        _ terminal: [PendingNonBlankExpansion<S>],
        beamWidth: Int,
        automaton: ParakeetBiasingAutomaton
    ) -> [PendingNonBlankExpansion<S>] {
        let cap = max(4, beamWidth * 2)
        guard terminal.count > cap else { return terminal }

        var unbiased: [PendingNonBlankExpansion<S>] = []
        var biased: [(exp: PendingNonBlankExpansion<S>, eosScore: Float)] = []
        biased.reserveCapacity(terminal.count)
        for item in terminal {
            if item.isUnbiased {
                unbiased.append(item)
            } else {
                let eosDelta = automaton.eosTransition(for: item.nextAutomatonState).delta
                biased.append((item, item.logProb + eosDelta))
            }
        }
        biased.sort { $0.eosScore > $1.eosScore }
        let limit = max(0, cap - unbiased.count)
        return unbiased + biased.prefix(limit).map(\.exp)
    }
}
