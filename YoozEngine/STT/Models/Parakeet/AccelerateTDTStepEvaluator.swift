// AccelerateTDTStepEvaluator.swift
// STTModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Accelerate
import Foundation
import MLX
import MLXNN

// MARK: - Pure-CPU Accelerate TDT Decoder & C2.2 Step Evaluator (Zero MLX / Zero GPU)

/// Float32 CPU snapshot of `PredictNetwork` + `JointNetwork` weights extracted once
/// from `ParakeetModel` so warm ANE batch transcriptions execute `TDTDecoder` and
/// frozen C2.2 `ParakeetTDTBiasingAlgorithms` purely on CPU (`Accelerate` BLAS/vDSP)
/// with **0 MLX allocations** and **0 Metal GPU dispatches**.
public final class CPUTDTWeights: @unchecked Sendable {
    public struct LSTMLayer: Sendable {
        public let inputSize: Int
        public let hiddenSize: Int
        /// `[4 * hiddenSize, inputSize]` row-major.
        public let wx: [Float]
        /// `[4 * hiddenSize, hiddenSize]` row-major.
        public let wh: [Float]
        /// Optional `[4 * hiddenSize]`.
        public let bias: [Float]?
    }

    public let embedCount: Int
    public let predHidden: Int
    /// `[embedCount, predHidden]` row-major.
    public let embedWeight: [Float]
    public let lstmLayers: [LSTMLayer]

    public let encoderHidden: Int
    public let jointHidden: Int
    public let numClasses: Int
    public let activation: JointActivation

    /// `[jointHidden, encoderHidden]` row-major.
    public let encProjWeight: [Float]
    public let encProjBias: [Float]?
    /// `[jointHidden, predHidden]` row-major.
    public let predProjWeight: [Float]
    public let predProjBias: [Float]?
    /// `[numClasses, jointHidden]` row-major.
    public let outWeight: [Float]
    public let outBias: [Float]?

    private struct ExtractedWeights {
        let embedWeight: [Float]
        let embedCount: Int
        let predHidden: Int
        let lstmLayers: [LSTMLayer]
        let encProjWeight: [Float]
        let encProjBias: [Float]?
        let predProjWeight: [Float]
        let predProjBias: [Float]?
        let outWeight: [Float]
        let outBias: [Float]?
        let encoderHidden: Int
        let jointHidden: Int
        let numClasses: Int
    }

    /// Extract flat Float32 CPU copies of `decoder` and `joint` weights once.
    public init(decoder: PredictNetwork, joint: JointNetwork) {
        let extracted: ExtractedWeights = Device.withDefaultDevice(.cpu) {
            func toF32(_ arr: MLXArray) -> [Float] {
                let f32 = arr.dtype == .float32 ? arr : arr.asType(.float32)
                eval(f32)
                return f32.asArray(Float.self)
            }

            let embArr = decoder.embed.weight
            let embedW = toF32(embArr)
            let embedCount = embArr.dim(0)
            let predHidden = embArr.dim(1)

            var layers: [LSTMLayer] = []
            layers.reserveCapacity(decoder.decRnn.lstmLayers.count)
            for layer in decoder.decRnn.lstmLayers {
                let wxArr = layer.wx
                let whArr = layer.wh
                layers.append(
                    LSTMLayer(
                        inputSize: wxArr.dim(1),
                        hiddenSize: layer.hiddenSize,
                        wx: toF32(wxArr),
                        wh: toF32(whArr),
                        bias: layer.bias.map(toF32)
                    )
                )
            }

            let encWArr = joint.encProj.weight
            let predWArr = joint.predProj.weight
            let outWArr = joint.outLinear.weight

            return ExtractedWeights(
                embedWeight: embedW,
                embedCount: embedCount,
                predHidden: predHidden,
                lstmLayers: layers,
                encProjWeight: toF32(encWArr),
                encProjBias: joint.encProj.bias.map(toF32),
                predProjWeight: toF32(predWArr),
                predProjBias: joint.predProj.bias.map(toF32),
                outWeight: toF32(outWArr),
                outBias: joint.outLinear.bias.map(toF32),
                encoderHidden: encWArr.dim(1),
                jointHidden: encWArr.dim(0),
                numClasses: outWArr.dim(0)
            )
        }

        self.embedCount = extracted.embedCount
        self.predHidden = extracted.predHidden
        self.embedWeight = extracted.embedWeight
        self.lstmLayers = extracted.lstmLayers
        self.encoderHidden = extracted.encoderHidden
        self.jointHidden = extracted.jointHidden
        self.numClasses = extracted.numClasses
        self.activation = joint.activation
        self.encProjWeight = extracted.encProjWeight
        self.encProjBias = extracted.encProjBias
        self.predProjWeight = extracted.predProjWeight
        self.predProjBias = extracted.predProjBias
        self.outWeight = extracted.outWeight
        self.outBias = extracted.outBias
    }
}

/// Pure-CPU (`Accelerate` BLAS/vDSP, FP32) `TDTStepEvaluator` mirroring
/// `MLXTDTStepEvaluator` (which evaluates predictor/joint in BF16) for both
/// unbiased greedy decoding and frozen Track C2.2 completion-reward beam
/// decoding with **0 MLX allocations** and **0 Metal GPU dispatches**.
public final class AccelerateTDTStepEvaluator: TDTStepEvaluator {
    public struct State: Sendable {
        public let stateID: Int
        public let lastToken: Int
        /// Per-layer LSTM hidden states `[numLayers][hiddenSize]`.
        public let nextHidden: [[Float]]
        /// Per-layer LSTM cell states `[numLayers][hiddenSize]`.
        public let nextCell: [[Float]]
        /// Cached `joint.projectPredictor(decoderOutput)` of length `jointHidden`.
        public let predProjected: [Float]
    }

    public let maxLength: Int
    public let blankToken: Int
    public let durations: [Int]
    public let maxSymbols: Int
    public let timeToSeconds: Float

    private let weights: CPUTDTWeights
    /// Pre-projected encoder outputs `[maxLength, jointHidden]` row-major.
    private let allEncProjected: [Float]
    private var nextStateID: Int = 0
    /// Reusable mutable scratch buffers (single-threaded per decode call).
    private var hiddenScratch: [Float] = []
    private var logitsScratch: [Float] = []
    private var expScratch: [Float]
    private var topValsScratch: [Float] = []
    private var lstmGateScratch: [Float]
    private let initialZeroInput: [Float]

    private func allocateStateID() -> Int {
        let id = nextStateID
        nextStateID += 1
        return id
    }

    public func stateKey(_ state: State) -> Int? {
        state.stateID
    }

    public init(
        features: [Float],
        maxLength: Int,
        dModel: Int,
        weights: CPUTDTWeights,
        blankToken: Int,
        durations: [Int],
        maxSymbols: Int,
        timeToSeconds: Float
    ) throws {
        guard dModel == weights.encoderHidden else {
            throw CoreMLParakeetEncoderError.encoderDimensionMismatch(
                expected: weights.encoderHidden,
                got: dModel
            )
        }
        if maxLength > 0, features.count < maxLength * dModel {
            throw CoreMLParakeetEncoderError.unexpectedOutputShape(
                expected: "features count >= \(maxLength * dModel)",
                got: [features.count]
            )
        }
        self.maxLength = maxLength
        self.blankToken = blankToken
        self.durations = durations
        self.maxSymbols = maxSymbols
        self.timeToSeconds = timeToSeconds
        self.weights = weights

        let tokCount = blankToken + 1
        let durCount = max(0, weights.numClasses - tokCount)
        self.expScratch = [Float](repeating: 0, count: max(1, max(tokCount, durCount)))
        let maxGateCount = weights.lstmLayers.map { 4 * $0.hiddenSize }.max() ?? 0
        self.lstmGateScratch = [Float](repeating: 0, count: max(1, maxGateCount))
        self.initialZeroInput = [Float](repeating: 0, count: max(1, weights.predHidden))

        let jh = weights.jointHidden
        var projected = [Float](repeating: 0, count: maxLength * jh)
        if maxLength > 0 {
            features.withUnsafeBufferPointer { fPtr in
                weights.encProjWeight.withUnsafeBufferPointer { wPtr in
                    projected.withUnsafeMutableBufferPointer { oPtr in
                        cblas_sgemm(
                            CblasRowMajor,
                            CblasNoTrans,
                            CblasTrans,
                            Int32(maxLength),
                            Int32(jh),
                            Int32(dModel),
                            1.0,
                            fPtr.baseAddress!,
                            Int32(dModel),
                            wPtr.baseAddress!,
                            Int32(dModel),
                            0.0,
                            oPtr.baseAddress!,
                            Int32(jh)
                        )
                        if let bias = weights.encProjBias {
                            bias.withUnsafeBufferPointer { bPtr in
                                for t in 0..<maxLength {
                                    let row = oPtr.baseAddress! + t * jh
                                    vDSP_vadd(row, 1, bPtr.baseAddress!, 1, row, 1, vDSP_Length(jh))
                                }
                            }
                        }
                    }
                }
            }
        }
        self.allEncProjected = projected
    }

    // MARK: - Predictor LSTM + Projection

    private struct PredictorStepOutput {
        let predProjected: [Float]
        let nextH: [[Float]]
        let nextC: [[Float]]
    }

    @inline(__always)
    private static func applySigmoidInPlace(_ ptr: UnsafeMutablePointer<Float>, count: Int) {
        guard count > 0 else { return }
        let n = vDSP_Length(count)
        var count32 = Int32(count)
        var one: Float = 1.0
        vDSP_vneg(ptr, 1, ptr, 1, n)
        vvexpf(ptr, ptr, &count32)
        vDSP_vsadd(ptr, 1, &one, ptr, 1, n)
        vDSP_svdiv(&one, ptr, 1, ptr, 1, n)
    }

    public func initialPredictorState() -> State {
        let step = initialZeroInput.withUnsafeBufferPointer { ptr in
            runPredictorStep(inputPtr: ptr.baseAddress!, prevH: nil, prevC: nil)
        }
        return State(
            stateID: allocateStateID(),
            lastToken: blankToken,
            nextHidden: step.nextH,
            nextCell: step.nextC,
            predProjected: step.predProjected
        )
    }

    public func advancePredictor(from state: State, emittedToken: Int) -> State {
        let ph = weights.predHidden
        let base = emittedToken * ph
        let step = weights.embedWeight.withUnsafeBufferPointer { embPtr in
            runPredictorStep(
                inputPtr: embPtr.baseAddress! + base,
                prevH: state.nextHidden,
                prevC: state.nextCell
            )
        }
        return State(
            stateID: allocateStateID(),
            lastToken: emittedToken,
            nextHidden: step.nextH,
            nextCell: step.nextC,
            predProjected: step.predProjected
        )
    }

    public func advancePredictors(requests: [(state: State, emittedToken: Int)]) -> [State] {
        guard !requests.isEmpty else { return [] }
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
            if let existing = uniqueMap[key] {
                resultIndices.append(existing)
                continue
            }
            let nextState = advancePredictor(from: req.state, emittedToken: req.emittedToken)
            let idx = uniqueStates.count
            uniqueMap[key] = idx
            resultIndices.append(idx)
            uniqueStates.append(nextState)
        }
        return resultIndices.map { uniqueStates[$0] }
    }

    private func runPredictorStep(
        inputPtr: UnsafePointer<Float>,
        prevH: [[Float]]?,
        prevC: [[Float]]?
    ) -> PredictorStepOutput {
        var nextH: [[Float]] = []
        var nextC: [[Float]] = []
        nextH.reserveCapacity(weights.lstmLayers.count)
        nextC.reserveCapacity(weights.lstmLayers.count)

        for (idx, layer) in weights.lstmLayers.enumerated() {
            let hSize = layer.hiddenSize
            let gateCount = 4 * hSize
            let prevCLayer = prevC?[idx]

            lstmGateScratch.withUnsafeMutableBufferPointer { gBuf in
                let gPtr = gBuf.baseAddress!
                if let bias = layer.bias {
                    bias.withUnsafeBufferPointer { bPtr in
                        UnsafeMutableRawPointer(gPtr).copyMemory(
                            from: bPtr.baseAddress!,
                            byteCount: gateCount * MemoryLayout<Float>.stride
                        )
                    }
                } else {
                    vDSP_vclr(gPtr, 1, vDSP_Length(gateCount))
                }

                // ifgo += Wx @ x
                layer.wx.withUnsafeBufferPointer { wxPtr in
                    if idx == 0 {
                        cblas_sgemv(
                            CblasRowMajor,
                            CblasNoTrans,
                            Int32(gateCount),
                            Int32(layer.inputSize),
                            1.0,
                            wxPtr.baseAddress!,
                            Int32(layer.inputSize),
                            inputPtr,
                            1,
                            1.0,
                            gPtr,
                            1
                        )
                    } else {
                        nextH[idx - 1].withUnsafeBufferPointer { xPtr in
                            cblas_sgemv(
                                CblasRowMajor,
                                CblasNoTrans,
                                Int32(gateCount),
                                Int32(layer.inputSize),
                                1.0,
                                wxPtr.baseAddress!,
                                Int32(layer.inputSize),
                                xPtr.baseAddress!,
                                1,
                                1.0,
                                gPtr,
                                1
                            )
                        }
                    }
                }

                // ifgo += Wh @ prevH[idx]
                if let prevHLayer = prevH?[idx] {
                    layer.wh.withUnsafeBufferPointer { whPtr in
                        prevHLayer.withUnsafeBufferPointer { hPtr in
                            cblas_sgemv(
                                CblasRowMajor,
                                CblasNoTrans,
                                Int32(gateCount),
                                Int32(hSize),
                                1.0,
                                whPtr.baseAddress!,
                                Int32(hSize),
                                hPtr.baseAddress!,
                                1,
                                1.0,
                                gPtr,
                                1
                            )
                        }
                    }
                }

                // Gate order matches MLXNN.LSTM: [i, f, g, o]
                // Vectorized sigmoid on [i, f] (contiguous 2 * hSize), tanh on [g], sigmoid on [o].
                Self.applySigmoidInPlace(gPtr, count: 2 * hSize)
                var countH = Int32(hSize)
                vvtanhf(gPtr + 2 * hSize, gPtr + 2 * hSize, &countH)
                Self.applySigmoidInPlace(gPtr + 3 * hSize, count: hSize)

                let iPtr = gPtr
                let fPtr = gPtr + hSize
                let gGatePtr = gPtr + 2 * hSize
                let oPtr = gPtr + 3 * hSize
                let n = vDSP_Length(hSize)

                let newC = [Float](unsafeUninitializedCapacity: hSize) { cBuf, initializedCount in
                    let cPtr = cBuf.baseAddress!
                    vDSP_vmul(iPtr, 1, gGatePtr, 1, cPtr, 1, n)
                    if let prevCLayer {
                        prevCLayer.withUnsafeBufferPointer { prevCPtr in
                            vDSP_vma(fPtr, 1, prevCPtr.baseAddress!, 1, cPtr, 1, cPtr, 1, n)
                        }
                    }
                    initializedCount = hSize
                }

                let newH = [Float](unsafeUninitializedCapacity: hSize) { hBuf, initializedCount in
                    let hOutPtr = hBuf.baseAddress!
                    newC.withUnsafeBufferPointer { cPtr in
                        vvtanhf(hOutPtr, cPtr.baseAddress!, &countH)
                    }
                    vDSP_vmul(oPtr, 1, hOutPtr, 1, hOutPtr, 1, n)
                    initializedCount = hSize
                }

                nextH.append(newH)
                nextC.append(newC)
            }
        }

        // predProjected = predProjWeight @ x + predProjBias
        let jh = weights.jointHidden
        var predProj = weights.predProjBias ?? [Float](repeating: 0, count: jh)
        weights.predProjWeight.withUnsafeBufferPointer { wPtr in
            predProj.withUnsafeMutableBufferPointer { oPtr in
                if let lastH = nextH.last {
                    lastH.withUnsafeBufferPointer { xPtr in
                        cblas_sgemv(
                            CblasRowMajor,
                            CblasNoTrans,
                            Int32(jh),
                            Int32(weights.predHidden),
                            1.0,
                            wPtr.baseAddress!,
                            Int32(weights.predHidden),
                            xPtr.baseAddress!,
                            1,
                            1.0,
                            oPtr.baseAddress!,
                            1
                        )
                    }
                } else {
                    cblas_sgemv(
                        CblasRowMajor,
                        CblasNoTrans,
                        Int32(jh),
                        Int32(weights.predHidden),
                        1.0,
                        wPtr.baseAddress!,
                        Int32(weights.predHidden),
                        inputPtr,
                        1,
                        1.0,
                        oPtr.baseAddress!,
                        1
                    )
                }
            }
        }

        return PredictorStepOutput(predProjected: predProj, nextH: nextH, nextC: nextC)
    }

    // MARK: - Joint Evaluation (Batched BLAS, Reused Scratch Buffers)

    private func fillJointLogitsScratch(frame: Int, states: [State]) {
        let batch = states.count
        let jh = weights.jointHidden
        let outDim = weights.numClasses
        let encOffset = frame * jh

        let neededHidden = batch * jh
        if hiddenScratch.count < neededHidden {
            hiddenScratch = [Float](repeating: 0, count: neededHidden)
        }
        let neededLogits = batch * outDim
        if logitsScratch.count < neededLogits {
            logitsScratch = [Float](repeating: 0, count: neededLogits)
        }

        allEncProjected.withUnsafeBufferPointer { encPtr in
            hiddenScratch.withUnsafeMutableBufferPointer { hPtr in
                let encRow = encPtr.baseAddress! + encOffset
                for b in 0..<batch {
                    let row = hPtr.baseAddress! + b * jh
                    states[b].predProjected.withUnsafeBufferPointer { pPtr in
                        vDSP_vadd(encRow, 1, pPtr.baseAddress!, 1, row, 1, vDSP_Length(jh))
                    }
                    switch weights.activation {
                    case .relu:
                        var zero: Float = 0
                        vDSP_vthres(row, 1, &zero, row, 1, vDSP_Length(jh))
                    case .sigmoid:
                        Self.applySigmoidInPlace(row, count: jh)
                    case .tanh:
                        var count32 = Int32(jh)
                        vvtanhf(row, row, &count32)
                    }
                }
            }
        }

        hiddenScratch.withUnsafeBufferPointer { hPtr in
            weights.outWeight.withUnsafeBufferPointer { wPtr in
                logitsScratch.withUnsafeMutableBufferPointer { oPtr in
                    if batch == 1 {
                        cblas_sgemv(
                            CblasRowMajor,
                            CblasNoTrans,
                            Int32(outDim),
                            Int32(jh),
                            1.0,
                            wPtr.baseAddress!,
                            Int32(jh),
                            hPtr.baseAddress!,
                            1,
                            0.0,
                            oPtr.baseAddress!,
                            1
                        )
                    } else {
                        cblas_sgemm(
                            CblasRowMajor,
                            CblasNoTrans,
                            CblasTrans,
                            Int32(batch),
                            Int32(outDim),
                            Int32(jh),
                            1.0,
                            hPtr.baseAddress!,
                            Int32(jh),
                            wPtr.baseAddress!,
                            Int32(jh),
                            0.0,
                            oPtr.baseAddress!,
                            Int32(outDim)
                        )
                    }
                    if let bias = weights.outBias {
                        bias.withUnsafeBufferPointer { bPtr in
                            for b in 0..<batch {
                                let row = oPtr.baseAddress! + b * outDim
                                vDSP_vadd(row, 1, bPtr.baseAddress!, 1, row, 1, vDSP_Length(outDim))
                            }
                        }
                    }
                }
            }
        }
    }

    public func evaluateJoint(
        frame: Int,
        states: [State]
    ) -> [(tokenLogits: [Float], durationLogits: [Float])] {
        guard !states.isEmpty else { return [] }
        let outDim = weights.numClasses
        let tokCount = blankToken + 1
        fillJointLogitsScratch(frame: frame, states: states)

        var out: [(tokenLogits: [Float], durationLogits: [Float])] = []
        out.reserveCapacity(states.count)
        for b in 0..<states.count {
            let base = b * outDim
            let tok = Array(logitsScratch[base..<(base + tokCount)])
            let dur = Array(logitsScratch[(base + tokCount)..<(base + outDim)])
            out.append((tokenLogits: tok, durationLogits: dur))
        }
        return out
    }

    public func evaluateJointLogProbs(
        frame: Int,
        states: [State]
    ) -> [(tokenLogProbs: [Float], durationLogProbs: [Float])] {
        guard !states.isEmpty else { return [] }
        let outDim = weights.numClasses
        let tokCount = blankToken + 1
        let durCount = outDim - tokCount
        fillJointLogitsScratch(frame: frame, states: states)

        var out: [(tokenLogProbs: [Float], durationLogProbs: [Float])] = []
        out.reserveCapacity(states.count)
        logitsScratch.withUnsafeBufferPointer { ptr in
            expScratch.withUnsafeMutableBufferPointer { expBuf in
                let expPtr = expBuf.baseAddress!
                for b in 0..<states.count {
                    let row = ptr.baseAddress! + b * outDim
                    let tokLP = Self.logSoftmaxVector(row, count: tokCount, scratch: expPtr)
                    let durLP = Self.logSoftmaxVector(row + tokCount, count: durCount, scratch: expPtr)
                    out.append((tokenLogProbs: tokLP, durationLogProbs: durLP))
                }
            }
        }
        return out
    }

    public func evaluateJointSparse(
        frame: Int,
        states: [State],
        queriedTokenIDs: [Int],
        topK: Int
    ) -> [TDTSparseJointOutput] {
        guard !states.isEmpty else { return [] }
        let outDim = weights.numClasses
        let tokCount = blankToken + 1
        let durCount = outDim - tokCount
        let k = max(1, min(topK, blankToken))
        fillJointLogitsScratch(frame: frame, states: states)

        if topValsScratch.count < k {
            topValsScratch = [Float](repeating: -.infinity, count: k)
        }

        var out: [TDTSparseJointOutput] = []
        out.reserveCapacity(states.count)

        logitsScratch.withUnsafeBufferPointer { ptr in
            expScratch.withUnsafeMutableBufferPointer { expBuf in
                topValsScratch.withUnsafeMutableBufferPointer { topBuf in
                    let expPtr = expBuf.baseAddress!
                    let topVals = topBuf.baseAddress!
                    for b in 0..<states.count {
                        let row = ptr.baseAddress! + b * outDim
                        let tokLSE = Self.logSumExp(row, count: tokCount, scratch: expPtr)
                        let durLSE = Self.logSumExp(row + tokCount, count: durCount, scratch: expPtr)

                        let blankLP = row[blankToken] - tokLSE

                        // Single pass over non-blank logits for argmax + top-K cutoff
                        var bestIdx = 0
                        var bestVal: Float = -.infinity
                        for j in 0..<k {
                            topVals[j] = -.infinity
                        }
                        var minTopPos = 0
                        var minTopVal: Float = -.infinity

                        for t in 0..<blankToken {
                            let v = row[t]
                            if v > bestVal {
                                bestVal = v
                                bestIdx = t
                            }
                            if v > minTopVal {
                                topVals[minTopPos] = v
                                var newMinPos = 0
                                var newMinVal = topVals[0]
                                if k > 1 {
                                    for j in 1..<k where topVals[j] < newMinVal {
                                        newMinVal = topVals[j]
                                        newMinPos = j
                                    }
                                }
                                minTopPos = newMinPos
                                minTopVal = newMinVal
                            }
                        }

                        var durLPs = [Float](repeating: 0, count: durCount)
                        for d in 0..<durCount {
                            durLPs[d] = row[tokCount + d] - durLSE
                        }

                        var queriedLPs = [Float](repeating: -.infinity, count: queriedTokenIDs.count)
                        for (qIdx, tokID) in queriedTokenIDs.enumerated() where tokID >= 0 && tokID < blankToken {
                            queriedLPs[qIdx] = row[tokID] - tokLSE
                        }

                        out.append(
                            TDTSparseJointOutput(
                                blankLogProb: blankLP,
                                topNonBlankToken: bestIdx,
                                topNonBlankLogProb: bestVal - tokLSE,
                                topKThresholdLogProb: minTopVal - tokLSE,
                                durationLogProbs: durLPs,
                                queriedTokenLogProbs: queriedLPs
                            )
                        )
                    }
                }
            }
        }
        return out
    }

    // MARK: - Fast Unbiased Greedy Decode (Zero Per-Step Heap Churn)

    /// Execute unbiased TDT greedy search in FP32 on CPU (zero MLX, zero GPU;
    /// mirrors the MLX BF16 predictor/joint greedy algorithm without biasing).
    public func decodeGreedy(tokenizer: Tokenizer) -> [AlignedToken] {
        guard maxLength > 0 else { return [] }
        let jh = weights.jointHidden
        let outDim = weights.numClasses
        let tokCount = blankToken + 1
        let durCount = outDim - tokCount

        var currentState = initialPredictorState()
        var hypothesis: [AlignedToken] = []
        hypothesis.reserveCapacity(max(8, maxLength / 4))
        var time = 0
        var newSymbols = 0

        if hiddenScratch.count < jh {
            hiddenScratch = [Float](repeating: 0, count: jh)
        }
        if logitsScratch.count < outDim {
            logitsScratch = [Float](repeating: 0, count: outDim)
        }

        while time < maxLength {
            let encOffset = time * jh
            allEncProjected.withUnsafeBufferPointer { encPtr in
                currentState.predProjected.withUnsafeBufferPointer { predPtr in
                    hiddenScratch.withUnsafeMutableBufferPointer { hPtr in
                        vDSP_vadd(
                            encPtr.baseAddress! + encOffset, 1,
                            predPtr.baseAddress!, 1,
                            hPtr.baseAddress!, 1,
                            vDSP_Length(jh)
                        )
                        switch weights.activation {
                        case .relu:
                            var zero: Float = 0
                            vDSP_vthres(hPtr.baseAddress!, 1, &zero, hPtr.baseAddress!, 1, vDSP_Length(jh))
                        case .sigmoid:
                            Self.applySigmoidInPlace(hPtr.baseAddress!, count: jh)
                        case .tanh:
                            var count32 = Int32(jh)
                            vvtanhf(hPtr.baseAddress!, hPtr.baseAddress!, &count32)
                        }
                    }
                }
            }

            hiddenScratch.withUnsafeBufferPointer { hPtr in
                weights.outWeight.withUnsafeBufferPointer { wPtr in
                    logitsScratch.withUnsafeMutableBufferPointer { oPtr in
                        cblas_sgemv(
                            CblasRowMajor,
                            CblasNoTrans,
                            Int32(outDim),
                            Int32(jh),
                            1.0,
                            wPtr.baseAddress!,
                            Int32(jh),
                            hPtr.baseAddress!,
                            1,
                            0.0,
                            oPtr.baseAddress!,
                            1
                        )
                        if let bias = weights.outBias {
                            bias.withUnsafeBufferPointer { bPtr in
                                vDSP_vadd(oPtr.baseAddress!, 1, bPtr.baseAddress!, 1, oPtr.baseAddress!, 1, vDSP_Length(outDim))
                            }
                        }
                    }
                }
            }

            var tokMaxVal: Float = 0
            var tokMaxIdx: vDSP_Length = 0
            var durMaxVal: Float = 0
            var durMaxIdx: vDSP_Length = 0
            logitsScratch.withUnsafeBufferPointer { oPtr in
                vDSP_maxvi(oPtr.baseAddress!, 1, &tokMaxVal, &tokMaxIdx, vDSP_Length(tokCount))
                vDSP_maxvi(oPtr.baseAddress! + tokCount, 1, &durMaxVal, &durMaxIdx, vDSP_Length(durCount))
            }

            let predToken = Int(tokMaxIdx)
            let durationIdx = Int(durMaxIdx)

            if predToken != blankToken {
                let startTime = Float(time) * timeToSeconds
                let duration = Float(durations[durationIdx]) * timeToSeconds
                hypothesis.append(
                    AlignedToken(
                        id: predToken,
                        text: tokenizer.decode(token: predToken),
                        start: startTime,
                        duration: duration
                    )
                )
                currentState = advancePredictor(from: currentState, emittedToken: predToken)
            }

            let stepDur = durations[durationIdx]
            time += stepDur
            newSymbols += 1
            if stepDur != 0 {
                newSymbols = 0
            } else if newSymbols >= maxSymbols {
                time += 1
                newSymbols = 0
            }
        }

        return hypothesis
    }

    // MARK: - Vectorized Log-Softmax Helpers

    private static func logSumExp(
        _ ptr: UnsafePointer<Float>,
        count: Int,
        scratch: UnsafeMutablePointer<Float>
    ) -> Float {
        guard count > 0 else { return -.infinity }
        var maxVal: Float = -.infinity
        vDSP_maxv(ptr, 1, &maxVal, vDSP_Length(count))
        var negMax = -maxVal
        var count32 = Int32(count)
        var sumExp: Float = 0
        vDSP_vsadd(ptr, 1, &negMax, scratch, 1, vDSP_Length(count))
        vvexpf(scratch, scratch, &count32)
        vDSP_sve(scratch, 1, &sumExp, vDSP_Length(count))
        return maxVal + log(sumExp)
    }

    private static func logSoftmaxVector(
        _ ptr: UnsafePointer<Float>,
        count: Int,
        scratch: UnsafeMutablePointer<Float>
    ) -> [Float] {
        let lse = logSumExp(ptr, count: count, scratch: scratch)
        var out = [Float](repeating: 0, count: count)
        var negLSE = -lse
        out.withUnsafeMutableBufferPointer { oPtr in
            vDSP_vsadd(ptr, 1, &negLSE, oPtr.baseAddress!, 1, vDSP_Length(count))
        }
        return out
    }
}
