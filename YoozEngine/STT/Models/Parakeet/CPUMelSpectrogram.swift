// CPUMelSpectrogram.swift
// STTModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Accelerate
import Foundation
import MLX

// MARK: - Pure-CPU Accelerate Log-Mel Frontend (Zero MLX / Zero Metal Dispatches)

/// Pure-CPU (`Accelerate` `vDSP` + `cblas_sgemm`) log-mel spectrogram frontend
/// matching `AudioPreprocessor.logMelSpectrogram` numerically while issuing
/// **0 MLX allocations** and **0 Metal GPU dispatches**.
public final class CPUMelSpectrogram: @unchecked Sendable {
    public let config: PreprocessConfig
    private let nFft: Int
    private let nFreqs: Int
    private let nMels: Int
    private let hopLength: Int
    private let log2n: vDSP_Length
    private let fftSetup: FFTSetup?
    /// Padded window of length `nFft`.
    private let window: [Float]
    /// Row-major `[nMels, nFreqs]` mel filterbank.
    private let melFilters: [Float]

    public init(config: PreprocessConfig) {
        self.config = config
        self.nFft = config.nFft
        self.nFreqs = config.nFft / 2 + 1
        self.nMels = config.features
        self.hopLength = config.hopLength

        let isPowerOfTwo = config.nFft > 0 && (config.nFft & (config.nFft - 1)) == 0
        if isPowerOfTwo {
            let log2Val = vDSP_Length(round(log2(Double(config.nFft))))
            self.log2n = log2Val
            self.fftSetup = vDSP_create_fftsetup(log2Val, FFTRadix(kFFTRadix2))
        } else {
            self.log2n = 0
            self.fftSetup = nil
        }

        var win = Self.generateWindow(name: config.window, size: config.winLength)
        if win.count < config.nFft {
            win.append(contentsOf: repeatElement(Float(0), count: config.nFft - win.count))
        }
        self.window = win

        self.melFilters = Self.buildMelFilterbank(
            sampleRate: config.sampleRate,
            nFft: config.nFft,
            nMels: config.features,
            norm: config.normalize == "slaney" ? "slaney" : nil
        )
    }

    deinit {
        if let fftSetup {
            vDSP_destroy_fftsetup(fftSetup)
        }
    }

    /// Exact aligned mel-frame count that `compute(samples:subsamplingFactor:)` will
    /// produce for `sampleCount` samples, computed in O(1) without running FFT/mel.
    public static func expectedAlignedFrames(
        forSampleCount sampleCount: Int,
        config: PreprocessConfig,
        subsamplingFactor: Int = 1
    ) -> Int {
        guard sampleCount > 0, config.hopLength > 0 else { return 0 }
        let paddedLen = config.padTo > 0 ? max(sampleCount, config.padTo) : sampleCount
        let signalLen = paddedLen + 2 * (config.nFft / 2)
        guard signalLen >= config.nFft else { return 0 }
        let unalignedFrames = 1 + (signalLen - config.nFft) / config.hopLength
        guard unalignedFrames > 0 else { return 0 }
        return CoreMLParakeetEncoder.alignedMelFrames(
            for: unalignedFrames,
            subsamplingFactor: max(1, subsamplingFactor)
        )
    }

    /// Convenience wrapper over `Self.expectedAlignedFrames(forSampleCount:config:subsamplingFactor:)`.
    public func expectedAlignedFrames(
        forSampleCount sampleCount: Int,
        subsamplingFactor: Int = 1
    ) -> Int {
        Self.expectedAlignedFrames(
            forSampleCount: sampleCount,
            config: config,
            subsamplingFactor: subsamplingFactor
        )
    }

    /// Output buffer from `compute(samples:subsamplingFactor:)`.
    public struct Result: Sendable {
        /// Row-major `[alignedFrames, nMels]` float32 mel spectrogram.
        public let mel: [Float]
        /// Original unaligned mel frame count before subsampling padding.
        public let unalignedFrames: Int
        /// Frame count aligned up to a multiple of `subsamplingFactor`.
        public let alignedFrames: Int
        /// Feature dimension (`nMels`, 128 for Parakeet).
        public let featIn: Int
    }

    /// Compute log-mel spectrogram on CPU (zero MLX, zero Metal GPU) and pad tail
    /// frames to a multiple of `subsamplingFactor` (pass `1` for unaligned).
    public func compute(
        samples: [Float],
        subsamplingFactor: Int = 1
    ) -> Result {
        guard !samples.isEmpty else {
            return Result(mel: [], unalignedFrames: 0, alignedFrames: 0, featIn: nMels)
        }

        // Fall back to MLX CPU only for exotic non-power-of-two nFft configs.
        guard let fftSetup else {
            return computeViaMLXCPU(samples: samples, subsamplingFactor: subsamplingFactor)
        }

        // 1. Optional padding
        var x = samples
        if config.padTo > 0, x.count < config.padTo {
            x.append(contentsOf: repeatElement(config.padValue, count: config.padTo - x.count))
        }

        // 2. Preemphasis: y[0] = x[0], y[n] = x[n] - alpha * x[n-1]
        let alpha = config.activePreemph
        if alpha > 0, x.count > 1 {
            var pre = [Float](repeating: 0, count: x.count)
            pre[0] = x[0]
            x.withUnsafeBufferPointer { src in
                pre.withUnsafeMutableBufferPointer { dst in
                    var negAlpha = -alpha
                    vDSP_vsma(
                        src.baseAddress!, 1,
                        &negAlpha,
                        src.baseAddress! + 1, 1,
                        dst.baseAddress! + 1, 1,
                        vDSP_Length(x.count - 1)
                    )
                }
            }
            x = pre
        }

        // 3. Center zero-padding: padAmount = nFft / 2 on each side
        let padAmount = nFft / 2
        let signalLen = x.count + 2 * padAmount
        var signal = [Float](repeating: 0, count: signalLen)
        signal.replaceSubrange(padAmount..<(padAmount + x.count), with: x)

        let numFrames = 1 + (signalLen - nFft) / hopLength
        guard numFrames > 0 else {
            return Result(mel: [], unalignedFrames: 0, alignedFrames: 0, featIn: nMels)
        }

        // 4. Framed real FFT -> powerSpec [numFrames, nFreqs]
        let halfN = nFft / 2
        var powerSpec = [Float](repeating: 0, count: numFrames * nFreqs)
        var windowed = [Float](repeating: 0, count: nFft)
        var realBuf = [Float](repeating: 0, count: halfN)
        var imagBuf = [Float](repeating: 0, count: halfN)

        signal.withUnsafeBufferPointer { sigPtr in
            window.withUnsafeBufferPointer { winPtr in
                windowed.withUnsafeMutableBufferPointer { framePtr in
                    realBuf.withUnsafeMutableBufferPointer { realPtr in
                        imagBuf.withUnsafeMutableBufferPointer { imagPtr in
                            powerSpec.withUnsafeMutableBufferPointer { powPtr in
                                var split = DSPSplitComplex(
                                    realp: realPtr.baseAddress!,
                                    imagp: imagPtr.baseAddress!
                                )
                                var scale: Float = 0.25
                                for f in 0..<numFrames {
                                    let offset = f * hopLength
                                    vDSP_vmul(
                                        sigPtr.baseAddress! + offset, 1,
                                        winPtr.baseAddress!, 1,
                                        framePtr.baseAddress!, 1,
                                        vDSP_Length(nFft)
                                    )
                                    framePtr.baseAddress!.withMemoryRebound(
                                        to: DSPComplex.self,
                                        capacity: halfN
                                    ) { complexPtr in
                                        vDSP_ctoz(complexPtr, 2, &split, 1, vDSP_Length(halfN))
                                    }
                                    vDSP_fft_zrip(
                                        fftSetup,
                                        &split,
                                        1,
                                        log2n,
                                        FFTDirection(kFFTDirection_Forward)
                                    )
                                    let rowPtr = powPtr.baseAddress! + f * nFreqs
                                    // vDSP_fft_zrip scales output by 2.0; DC is realp[0], Nyquist is imagp[0].
                                    let dc = realPtr[0]
                                    let nyq = imagPtr[0]
                                    rowPtr[0] = dc * dc * 0.25
                                    rowPtr[halfN] = nyq * nyq * 0.25
                                    if halfN > 1 {
                                        var interior = DSPSplitComplex(
                                            realp: realPtr.baseAddress! + 1,
                                            imagp: imagPtr.baseAddress! + 1
                                        )
                                        vDSP_zvmags(&interior, 1, rowPtr + 1, 1, vDSP_Length(halfN - 1))
                                        vDSP_vsmul(rowPtr + 1, 1, &scale, rowPtr + 1, 1, vDSP_Length(halfN - 1))
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 5. Mel filterbank: melSpec [nMels, numFrames] = melFilters [nMels, nFreqs] @ powerSpec^T [nFreqs, numFrames]
        let totalMelCount = nMels * numFrames
        var melSpec = [Float](repeating: 0, count: totalMelCount)
        melFilters.withUnsafeBufferPointer { aPtr in
            powerSpec.withUnsafeBufferPointer { bPtr in
                melSpec.withUnsafeMutableBufferPointer { cPtr in
                    cblas_sgemm(
                        CblasRowMajor,
                        CblasNoTrans,
                        CblasTrans,
                        Int32(nMels),
                        Int32(numFrames),
                        Int32(nFreqs),
                        1.0,
                        aPtr.baseAddress!,
                        Int32(nFreqs),
                        bPtr.baseAddress!,
                        Int32(nFreqs),
                        0.0,
                        cPtr.baseAddress!,
                        Int32(numFrames)
                    )
                }
            }
        }

        // 6. Log compression: log(melSpec + 1e-5)
        var eps: Float = 1e-5
        var count32 = Int32(totalMelCount)
        melSpec.withUnsafeMutableBufferPointer { ptr in
            vDSP_vsadd(ptr.baseAddress!, 1, &eps, ptr.baseAddress!, 1, vDSP_Length(totalMelCount))
            vvlogf(ptr.baseAddress!, ptr.baseAddress!, &count32)
        }

        // 7. Optional spectral tilt compensation (whispered mode)
        let tilt = config.activeSpectralTilt
        if tilt > 0 {
            let invMels = tilt / Float(nMels)
            melSpec.withUnsafeMutableBufferPointer { ptr in
                for m in 0..<nMels {
                    var offsetVal = Float(m) * invMels
                    let row = ptr.baseAddress! + m * numFrames
                    vDSP_vsadd(row, 1, &offsetVal, row, 1, vDSP_Length(numFrames))
                }
            }
        }

        // 8. Normalization (per_feature or global), matching AudioPreprocessor.logMelSpectrogram
        melSpec.withUnsafeMutableBufferPointer { ptr in
            let base = ptr.baseAddress!
            if config.normalize == "per_feature" {
                let n = vDSP_Length(numFrames)
                let invN = Float(1.0) / Float(numFrames)
                for m in 0..<nMels {
                    let row = base + m * numFrames
                    var mean: Float = 0
                    vDSP_meanv(row, 1, &mean, n)
                    var negMean = -mean
                    vDSP_vsadd(row, 1, &negMean, row, 1, n)
                    var sumSq: Float = 0
                    vDSP_svesq(row, 1, &sumSq, n)
                    let std = sqrt(sumSq * invN)
                    var invStd = Float(1.0) / (std + 1e-5)
                    vDSP_vsmul(row, 1, &invStd, row, 1, n)
                }
            } else {
                let n = vDSP_Length(totalMelCount)
                let invN = Float(1.0) / Float(totalMelCount)
                var mean: Float = 0
                vDSP_meanv(base, 1, &mean, n)
                var negMean = -mean
                vDSP_vsadd(base, 1, &negMean, base, 1, n)
                var sumSq: Float = 0
                vDSP_svesq(base, 1, &sumSq, n)
                let std = sqrt(sumSq * invN)
                var invStd = Float(1.0) / (std + 1e-5)
                vDSP_vsmul(base, 1, &invStd, base, 1, n)
            }
        }

        // 9. Transpose [nMels, numFrames] -> [alignedFrames, nMels] (tail frames stay zero)
        let aligned = CoreMLParakeetEncoder.alignedMelFrames(
            for: numFrames,
            subsamplingFactor: max(1, subsamplingFactor)
        )
        var transposed = [Float](repeating: 0, count: aligned * nMels)
        melSpec.withUnsafeBufferPointer { src in
            transposed.withUnsafeMutableBufferPointer { dst in
                vDSP_mtrans(
                    src.baseAddress!, 1,
                    dst.baseAddress!, 1,
                    vDSP_Length(numFrames),
                    vDSP_Length(nMels)
                )
            }
        }

        return Result(
            mel: transposed,
            unalignedFrames: numFrames,
            alignedFrames: aligned,
            featIn: nMels
        )
    }

    private func computeViaMLXCPU(samples: [Float], subsamplingFactor: Int) -> Result {
        let (flat, frames): ([Float], Int) = Device.withDefaultDevice(.cpu) {
            let pre = AudioPreprocessor(config: config)
            let mel = pre.logMelSpectrogram(MLXArray(samples))
            let f32 = mel.asType(.float32)
            eval(f32)
            return (f32.asArray(Float.self), f32.dim(1))
        }
        let aligned = CoreMLParakeetEncoder.alignedMelFrames(
            for: frames,
            subsamplingFactor: max(1, subsamplingFactor)
        )
        var padded = flat
        if aligned > frames {
            padded.append(contentsOf: repeatElement(Float(0), count: (aligned - frames) * nMels))
        }
        return Result(mel: padded, unalignedFrames: frames, alignedFrames: aligned, featIn: nMels)
    }

    private static func generateWindow(name: String, size: Int) -> [Float] {
        guard size > 1 else { return [Float](repeating: 1, count: max(0, size)) }
        let fn = WindowFunction(rawValue: name) ?? .hann
        var values = [Float](repeating: 0, count: size)
        let denom = Float(size - 1)
        switch fn {
        case .hann, .hanning:
            for n in 0..<size {
                values[n] = 0.5 * (1 - cos(2 * .pi * Float(n) / denom))
            }
        case .hamming:
            for n in 0..<size {
                values[n] = 0.54 - 0.46 * cos(2 * .pi * Float(n) / denom)
            }
        case .blackman:
            for n in 0..<size {
                let t = Float(n) / denom
                values[n] = 0.42 - 0.5 * cos(2 * .pi * t) + 0.08 * cos(4 * .pi * t)
            }
        case .bartlett:
            for n in 0..<size {
                values[n] = 1 - 2 * abs(Float(n) - denom / 2) / denom
            }
        }
        return values
    }

    private static func buildMelFilterbank(
        sampleRate: Int,
        nFft: Int,
        nMels: Int,
        norm: String?
    ) -> [Float] {
        let fMin: Float = 0
        let fMax = Float(sampleRate) / 2
        let nFreqs = nFft / 2 + 1

        func hzToMel(_ freq: Float) -> Float {
            2595.0 * log10(1.0 + freq / 700.0)
        }
        func melToHz(_ mel: Float) -> Float {
            700.0 * (pow(10.0, mel / 2595.0) - 1.0)
        }

        var allFreqs = [Float](repeating: 0, count: nFreqs)
        for i in 0..<nFreqs {
            allFreqs[i] = Float(i) * Float(sampleRate) / Float(nFft)
        }

        let mMin = hzToMel(fMin)
        let mMax = hzToMel(fMax)
        var melPoints = [Float](repeating: 0, count: nMels + 2)
        for i in 0..<(nMels + 2) {
            let mel = mMin + Float(i) * (mMax - mMin) / Float(nMels + 1)
            melPoints[i] = melToHz(mel)
        }

        var flat = [Float](repeating: 0, count: nMels * nFreqs)
        for m in 0..<nMels {
            let fLeft = melPoints[m]
            let fCenter = melPoints[m + 1]
            let fRight = melPoints[m + 2]
            let rowBase = m * nFreqs

            for k in 0..<nFreqs {
                let freq = allFreqs[k]
                if freq >= fLeft, freq <= fCenter {
                    flat[rowBase + k] = (freq - fLeft) / (fCenter - fLeft)
                } else if freq > fCenter, freq <= fRight {
                    flat[rowBase + k] = (fRight - freq) / (fRight - fCenter)
                }
            }

            if norm == "slaney" {
                let enorm = 2.0 / (fRight - fLeft)
                for k in 0..<nFreqs {
                    flat[rowBase + k] *= enorm
                }
            }
        }
        return flat
    }
}
