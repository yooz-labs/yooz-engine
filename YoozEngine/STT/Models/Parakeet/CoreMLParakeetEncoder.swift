// Copyright 2026 Yooz Labs. All rights reserved.

import Accelerate
import CoreML
import EngineCore
import Foundation
import MLX
import MLXNN

// MARK: - Core ML Parakeet Encoder Output & Errors

/// Encoded output produced by `CoreMLParakeetEncoder` (or a test double) after
/// slicing padded bucket frames back to the exact valid subsampled encoder length.
public struct CoreMLEncoderOutput: Sendable {
    /// Contiguous row-major Float32 buffer of shape `[validFrames, dModel]`.
    public let features: [Float]
    /// Number of valid subsampled encoder frames (`<= bucketFrames / subsamplingFactor`).
    public let validFrames: Int
    /// Model hidden dimension (`1024` for Parakeet TDT 0.6B v3).
    public let dModel: Int
    /// Enumerated mel-frame bucket used for the prediction (`504`, `1008`, or `1512`).
    public let bucketFrames: Int

    public init(features: [Float], validFrames: Int, dModel: Int, bucketFrames: Int) {
        self.features = features
        self.validFrames = validFrames
        self.dModel = dModel
        self.bucketFrames = bucketFrames
    }
}

/// Errors surfaced by `CoreMLParakeetEncoder` during resolution, compilation,
/// loading, or prediction.
public enum CoreMLParakeetEncoderError: Error, LocalizedError, Equatable {
    case modelNotFound(searchedPaths: [String])
    case unsupportedMelLength(melFrames: Int, maxMelFrames: Int)
    case invalidFeatureDimension(expected: Int, got: Int)
    case missingOutputFeature(String)
    case unexpectedOutputShape(expected: String, got: [Int])
    case encoderLengthMismatch(expected: Int, got: Int)
    case encoderDimensionMismatch(expected: Int, got: Int)
    case mlMultiArrayAllocationFailed(String)

    public var errorDescription: String? {
        switch self {
        case .modelNotFound(let paths):
            return "Core ML Parakeet encoder not found (searched: \(paths.joined(separator: ", ")))"
        case .unsupportedMelLength(let frames, let maxFrames):
            return "Mel frame length \(frames) unsupported by Core ML encoder (valid: 1...\(maxFrames))"
        case .invalidFeatureDimension(let expected, let got):
            return "Invalid mel feature dimension: expected \(expected), got \(got)"
        case .missingOutputFeature(let name):
            return "Core ML Parakeet encoder output missing feature '\(name)'"
        case .unexpectedOutputShape(let expected, let got):
            return "Unexpected Core ML encoder output shape: expected \(expected), got \(got)"
        case .encoderLengthMismatch(let expected, let got):
            return "Core ML encoder_length \(got) did not match expected subsampled length \(expected)"
        case .encoderDimensionMismatch(let expected, let got):
            return "Core ML encoder hidden dimension \(got) did not match expected dModel \(expected)"
        case .mlMultiArrayAllocationFailed(let detail):
            return "Failed to allocate MLMultiArray: \(detail)"
        }
    }
}

/// Protocol seam allowing `YoozSTTEngine` and unit tests to exercise Core ML
/// bucket routing, slicing, and `> 1512` mel-frame MLX fallback without
/// requiring a 1.2 GB `.mlmodelc` bundle on disk.
public protocol ParakeetCoreMLEncoding: AnyObject, Sendable {
    var featureDimension: Int { get }
    func encode(mel: [Float], melFrames: Int, featIn: Int) throws -> CoreMLEncoderOutput
    @discardableResult
    func warmup() throws -> CoreMLEncoderOutput
}

// MARK: - Core ML Artifact Resolution (B10 Distribution Seam)

/// Outcome of probing for a Parakeet Core ML encoder artifact.
public enum CoreMLParakeetArtifactResolution: Equatable, Sendable {
    /// Policy explicitly selected `.mlx`; Core ML is bypassed.
    case useMLX(reason: String)
    /// Ready-to-load precompiled `.mlmodelc` directory.
    case compiled(URL)
    /// Uncompiled `.mlpackage` directory with its target persistent `.mlmodelc` destination.
    case package(source: URL, compiledDestination: URL)
    /// No Core ML artifact found at any probed path.
    case missing(searchedPaths: [String])
}

// MARK: - CoreMLParakeetEncoder

/// Core ML CPU + Apple Neural Engine (`.cpuAndNeuralEngine`) FastConformer encoder
/// for Parakeet TDT 0.6B v3 (ENG-601a / ENG-601b).
///
/// Contract (from `ENG-601a` `gb1a-export-parity.json`):
/// - Inputs:
///   - `mel`: Float32 `EnumeratedShapes([1, 504|1008|1512, 128])`, zero-padded to
///     the smallest fitting bucket.
///   - `mel_length`: Int32 `[1]`.
/// - Outputs:
///   - `encoder_output`: Float32 `[1, 63|126|189, 1024]`.
///   - `encoder_length`: Int32 `[1]`.
///
/// All operations run on CPU + ANE with **0 Metal GPU dispatches** and **0 MLX
/// allocator calls**.
public final class CoreMLParakeetEncoder: ParakeetCoreMLEncoding, @unchecked Sendable {
    /// Compiled Core ML bundle filename inside a Parakeet snapshot directory.
    public static let compiledModelFilename = "ParakeetEncoder.mlmodelc"
    /// Uncompiled Core ML package filename inside a Parakeet snapshot directory.
    public static let packageModelFilename = "ParakeetEncoder.mlpackage"
    /// Supported enumerated mel-frame buckets (~5s, ~10s, ~15s at 10ms hop).
    public static let buckets: [Int] = [504, 1008, 1512]
    /// Maximum mel frames handled by the Core ML ANE encoder (`~15s`).
    /// Utterances above this bound fall back cleanly to MLX `Conformer` without truncation.
    public static let maxMelFrames: Int = 1512
    /// FastConformer temporal subsampling factor (`DwStridingSubsampling`, 3 stride-2 convs).
    public static let subsamplingFactor: Int = 8
    /// Default mel feature dimension for Parakeet TDT 0.6B v3.
    public static let defaultFeatureDimension: Int = 128

    /// On-disk URL of the loaded `.mlmodelc` bundle.
    public let modelURL: URL
    /// Expected input mel feature dimension (`128`).
    public let featureDimension: Int

    private let mlModel: MLModel
    private let lock = NSLock()
    /// Reusable per-bucket Float32 `MLMultiArray` buffers (`[1, bucket, featIn]`)
    /// so warm inference performs zero `MLMultiArray` allocations.
    private var bucketBuffers: [Int: MLMultiArray] = [:]
    private let melLengthArray: MLMultiArray

    // MARK: - Bucket & Subsampling Math

    /// Select the smallest enumerated mel-frame bucket `>= melFrames`.
    /// Returns `nil` when `melFrames <= 0` or `melFrames > maxMelFrames`.
    public static func selectBucket(forMelFrames melFrames: Int) -> Int? {
        guard melFrames > 0 else { return nil }
        return buckets.first { $0 >= melFrames }
    }

    /// Round `melFrames` up to a multiple of `subsamplingFactor`, matching
    /// `YoozSTTEngine.decodeParakeetBatchTokens` and `StreamingTranscriber`.
    public static func alignedMelFrames(
        for melFrames: Int,
        subsamplingFactor: Int = CoreMLParakeetEncoder.subsamplingFactor
    ) -> Int {
        guard melFrames > 0, subsamplingFactor > 0 else { return 0 }
        let remainder = melFrames % subsamplingFactor
        return remainder == 0 ? melFrames : melFrames + (subsamplingFactor - remainder)
    }

    /// Exact output length of `DwStridingSubsampling` (`kernel=3, stride=2, pad=1`,
    /// repeated `log2(subsamplingFactor)` times).
    public static func expectedEncoderFrames(
        melFrames: Int,
        subsamplingFactor: Int = CoreMLParakeetEncoder.subsamplingFactor
    ) -> Int {
        guard melFrames > 0, subsamplingFactor > 0 else { return 0 }
        var length = melFrames
        var factor = subsamplingFactor
        while factor > 1 {
            length = (length - 1) / 2 + 1
            factor /= 2
        }
        return length
    }

    // MARK: - Artifact Resolution (B10)

    /// Pure artifact probe following the B10 distribution seam:
    /// 1. `YOOZ_PARAKEET_COREML_PATH` if set (accepts `.mlmodelc`, `.mlpackage`,
    ///    or a parent directory containing either).
    /// 2. `<modelDirectory>/ParakeetEncoder.mlmodelc` (or `.mlpackage` to compile once).
    public static func resolveArtifact(
        modelDirectory: URL?,
        backend: ParakeetEncoderBackend = EngineConfig.parakeetEncoderBackend,
        environment: [String: String] = ProcessInfo.processInfo.environment,
        fileManager: FileManager = .default
    ) -> CoreMLParakeetArtifactResolution {
        if backend == .mlx {
            return .useMLX(reason: "backend_mlx")
        }

        var searched: [String] = []

        if let overrideURL = EngineConfig.parakeetCoreMLPath(environment: environment) {
            if let hit = probePath(overrideURL, searched: &searched, fileManager: fileManager) {
                return hit
            }
        }

        if let modelDirectory {
            if let hit = probeDirectory(modelDirectory, searched: &searched, fileManager: fileManager) {
                return hit
            }
        }

        return .missing(searchedPaths: searched)
    }

    private static func probePath(
        _ url: URL,
        searched: inout [String],
        fileManager: FileManager
    ) -> CoreMLParakeetArtifactResolution? {
        let ext = url.pathExtension.lowercased()
        if ext == "mlmodelc" {
            searched.append(url.path)
            return directoryExists(at: url, fileManager: fileManager) ? .compiled(url) : nil
        }
        if ext == "mlpackage" {
            searched.append(url.path)
            guard directoryExists(at: url, fileManager: fileManager) else { return nil }
            let destination = url.deletingPathExtension().appendingPathExtension("mlmodelc")
            if directoryExists(at: destination, fileManager: fileManager) {
                return .compiled(destination)
            }
            return .package(source: url, compiledDestination: destination)
        }
        return probeDirectory(url, searched: &searched, fileManager: fileManager)
    }

    private static func probeDirectory(
        _ directory: URL,
        searched: inout [String],
        fileManager: FileManager
    ) -> CoreMLParakeetArtifactResolution? {
        let compiledURL = directory.appendingPathComponent(compiledModelFilename, isDirectory: true)
        searched.append(compiledURL.path)
        if directoryExists(at: compiledURL, fileManager: fileManager) {
            return .compiled(compiledURL)
        }

        let packageURL = directory.appendingPathComponent(packageModelFilename, isDirectory: true)
        searched.append(packageURL.path)
        if directoryExists(at: packageURL, fileManager: fileManager) {
            return .package(source: packageURL, compiledDestination: compiledURL)
        }
        return nil
    }

    private static func directoryExists(at url: URL, fileManager: FileManager) -> Bool {
        var isDir: ObjCBool = false
        return fileManager.fileExists(atPath: url.path, isDirectory: &isDir) && isDir.boolValue
    }

    // MARK: - Loading & One-Time Compilation

    /// Resolve (and compile `.mlpackage` once if needed) and load `CoreMLParakeetEncoder`.
    /// Returns `nil` under `.mlx` or under `.auto` when no Core ML artifact is present
    /// (info log, zero error). Throws under `.coreml` when absent or on load failure.
    public static func loadIfAvailable(
        modelDirectory: URL?,
        featureDimension: Int = defaultFeatureDimension,
        backend: ParakeetEncoderBackend = EngineConfig.parakeetEncoderBackend,
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> CoreMLParakeetEncoder? {
        let resolution = resolveArtifact(
            modelDirectory: modelDirectory,
            backend: backend,
            environment: environment
        )
        switch resolution {
        case .useMLX:
            NSLog("CoreMLParakeetEncoder: backend=mlx — using MLX Conformer (mlx_gpu)")
            return nil
        case .missing(let searched):
            if backend == .coreml {
                throw CoreMLParakeetEncoderError.modelNotFound(searchedPaths: searched)
            }
            NSLog(
                "CoreMLParakeetEncoder: ParakeetEncoder.mlmodelc not found (searched %@); "
                    + "falling back cleanly to MLX Conformer (mlx_gpu)",
                searched.joined(separator: ", ")
            )
            return nil
        case .compiled(let compiledURL):
            return try CoreMLParakeetEncoder(
                compiledModelURL: compiledURL,
                featureDimension: featureDimension
            )
        case .package(let sourceURL, let compiledDestination):
            let compiledURL = try compilePackageOnce(
                packageURL: sourceURL,
                destinationURL: compiledDestination
            )
            return try CoreMLParakeetEncoder(
                compiledModelURL: compiledURL,
                featureDimension: featureDimension
            )
        }
    }

    /// Compile an `.mlpackage` once into `destinationURL` (atomic move when writable;
    /// falls back to the temporary compiled URL if the destination directory is read-only).
    public static func compilePackageOnce(
        packageURL: URL,
        destinationURL: URL,
        fileManager: FileManager = .default
    ) throws -> URL {
        if directoryExists(at: destinationURL, fileManager: fileManager) {
            return destinationURL
        }
        NSLog("CoreMLParakeetEncoder: compiling %@ -> %@", packageURL.path, destinationURL.path)
        let tempCompiledURL = try MLModel.compileModel(at: packageURL)
        do {
            try fileManager.moveItem(at: tempCompiledURL, to: destinationURL)
            return destinationURL
        } catch {
            // Concurrent compile won the race — reuse the persisted bundle.
            if directoryExists(at: destinationURL, fileManager: fileManager) {
                try? fileManager.removeItem(at: tempCompiledURL)
                return destinationURL
            }
            // Read-only destination (e.g. bundled read-only snapshot) — use temp bundle.
            NSLog(
                "CoreMLParakeetEncoder: could not persist compiled bundle to %@ (%@); using temp compiled bundle",
                destinationURL.path,
                error.localizedDescription
            )
            return tempCompiledURL
        }
    }

    /// Load a precompiled `.mlmodelc` bundle configured strictly for `.cpuAndNeuralEngine`.
    public init(
        compiledModelURL: URL,
        featureDimension: Int = defaultFeatureDimension
    ) throws {
        let config = MLModelConfiguration()
        config.computeUnits = .cpuAndNeuralEngine
        self.mlModel = try MLModel(contentsOf: compiledModelURL, configuration: config)
        self.modelURL = compiledModelURL
        self.featureDimension = featureDimension
        self.melLengthArray = try MLMultiArray(shape: [1], dataType: .int32)
    }

    // MARK: - Warmup & Prediction

    /// Run one silent `504`-frame (`5s`) prediction to force ANE specialization off the
    /// hot path so subsequent live dictations hit steady-state ANE latency (~13.5 ms).
    /// Returns the encoded output so callers can validate `dModel` before attaching.
    @discardableResult
    public func warmup() throws -> CoreMLEncoderOutput {
        let warmupBucket = Self.buckets[0]
        let silentMel = [Float](repeating: 0, count: warmupBucket * featureDimension)
        return try encode(mel: silentMel, melFrames: warmupBucket, featIn: featureDimension)
    }

    /// Encode a row-major Float32 mel spectrogram `[melFrames, featIn]` on CPU + ANE,
    /// zero-padding to the smallest fitting bucket (`504`, `1008`, or `1512`) and
    /// slicing `encoder_output` back to `[validFrames, dModel]`.
    public func encode(
        mel: [Float],
        melFrames: Int,
        featIn: Int
    ) throws -> CoreMLEncoderOutput {
        guard featIn == featureDimension else {
            throw CoreMLParakeetEncoderError.invalidFeatureDimension(
                expected: featureDimension,
                got: featIn
            )
        }
        guard let bucketFrames = Self.selectBucket(forMelFrames: melFrames) else {
            throw CoreMLParakeetEncoderError.unsupportedMelLength(
                melFrames: melFrames,
                maxMelFrames: Self.maxMelFrames
            )
        }
        let expectedCount = melFrames * featIn
        guard mel.count >= expectedCount else {
            throw CoreMLParakeetEncoderError.unexpectedOutputShape(
                expected: "mel count >= \(expectedCount)",
                got: [mel.count]
            )
        }

        let expectedEncFrames = Self.expectedEncoderFrames(melFrames: melFrames)

        lock.lock()
        defer { lock.unlock() }

        let melArray = try reusableMelArray(forBucket: bucketFrames)
        try Self.fillBucketBuffer(
            melArray,
            source: mel,
            melFrames: melFrames,
            bucketFrames: bucketFrames,
            featIn: featIn
        )
        melLengthArray[0] = NSNumber(value: Int32(melFrames))

        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "mel": MLFeatureValue(multiArray: melArray),
            "mel_length": MLFeatureValue(multiArray: melLengthArray),
        ])
        let output = try mlModel.prediction(from: provider)

        guard let encArray = output.featureValue(for: "encoder_output")?.multiArrayValue else {
            throw CoreMLParakeetEncoderError.missingOutputFeature("encoder_output")
        }
        guard let lenArray = output.featureValue(for: "encoder_length")?.multiArrayValue else {
            throw CoreMLParakeetEncoderError.missingOutputFeature("encoder_length")
        }

        let gotEncFrames = lenArray[0].intValue
        guard gotEncFrames == expectedEncFrames else {
            throw CoreMLParakeetEncoderError.encoderLengthMismatch(
                expected: expectedEncFrames,
                got: gotEncFrames
            )
        }

        let sliced = try Self.sliceEncoderOutput(
            encArray,
            validFrames: expectedEncFrames,
            bucketFrames: bucketFrames
        )
        return sliced
    }

    // MARK: - Buffer Helpers (Static for Unit Testing)

    private func reusableMelArray(forBucket bucketFrames: Int) throws -> MLMultiArray {
        if let existing = bucketBuffers[bucketFrames] {
            return existing
        }
        let created = try MLMultiArray(
            shape: [1, NSNumber(value: bucketFrames), NSNumber(value: featureDimension)],
            dataType: .float32
        )
        bucketBuffers[bucketFrames] = created
        return created
    }

    /// Copy `[melFrames, featIn]` row-major floats into `array` (`[1, bucketFrames, featIn]`)
    /// and zero-fill the tail `[melFrames..<bucketFrames, :]`, respecting `MLMultiArray` strides.
    static func fillBucketBuffer(
        _ array: MLMultiArray,
        source: [Float],
        melFrames: Int,
        bucketFrames: Int,
        featIn: Int
    ) throws {
        guard array.dataType == .float32 else {
            throw CoreMLParakeetEncoderError.mlMultiArrayAllocationFailed(
                "Expected float32 input buffer, got \(array.dataType.rawValue)"
            )
        }
        let strides = array.strides.map(\.intValue)
        guard strides.count == 3 else {
            throw CoreMLParakeetEncoderError.mlMultiArrayAllocationFailed(
                "Expected 3D strides, got \(strides)"
            )
        }
        let timeStride = strides[1]
        let featStride = strides[2]
        let dstBase = array.dataPointer.assumingMemoryBound(to: Float.self)

        source.withUnsafeBufferPointer { srcBuf in
            guard let srcBase = srcBuf.baseAddress else { return }
            if featStride == 1 && timeStride == featIn {
                let copyCount = melFrames * featIn
                dstBase.update(from: srcBase, count: copyCount)
                let padCount = (bucketFrames - melFrames) * featIn
                if padCount > 0 {
                    (dstBase + copyCount).initialize(repeating: 0, count: padCount)
                }
            } else if featStride == 1 {
                for t in 0..<melFrames {
                    (dstBase + t * timeStride).update(from: srcBase + t * featIn, count: featIn)
                }
                for t in melFrames..<bucketFrames {
                    (dstBase + t * timeStride).initialize(repeating: 0, count: featIn)
                }
            } else {
                for t in 0..<melFrames {
                    let rowDst = dstBase + t * timeStride
                    let rowSrc = srcBase + t * featIn
                    for f in 0..<featIn {
                        rowDst[f * featStride] = rowSrc[f]
                    }
                }
                for t in melFrames..<bucketFrames {
                    let rowDst = dstBase + t * timeStride
                    for f in 0..<featIn {
                        rowDst[f * featStride] = 0
                    }
                }
            }
        }
    }

    /// Slice `encoder_output` (`[1, bucketEncFrames, dModel]`, Float32 or Float16)
    /// to contiguous row-major `[Float]` of length `validFrames * dModel`.
    static func sliceEncoderOutput(
        _ encArray: MLMultiArray,
        validFrames: Int,
        bucketFrames: Int
    ) throws -> CoreMLEncoderOutput {
        let shape = encArray.shape.map(\.intValue)
        guard shape.count == 3, shape[0] == 1 else {
            throw CoreMLParakeetEncoderError.unexpectedOutputShape(
                expected: "[1, bucketEncFrames, dModel]",
                got: shape
            )
        }
        let bucketEncFrames = shape[1]
        let dModel = shape[2]
        guard validFrames >= 0, validFrames <= bucketEncFrames else {
            throw CoreMLParakeetEncoderError.unexpectedOutputShape(
                expected: "validFrames <= \(bucketEncFrames)",
                got: [validFrames, bucketEncFrames]
            )
        }

        let strides = encArray.strides.map(\.intValue)
        let timeStride = strides[1]
        let featStride = strides[2]
        var result = [Float](repeating: 0, count: validFrames * dModel)

        switch encArray.dataType {
        case .float32:
            let srcBase = encArray.dataPointer.assumingMemoryBound(to: Float.self)
            result.withUnsafeMutableBufferPointer { dstBuf in
                guard let dstBase = dstBuf.baseAddress else { return }
                if featStride == 1 && timeStride == dModel {
                    dstBase.update(from: srcBase, count: validFrames * dModel)
                } else if featStride == 1 {
                    for t in 0..<validFrames {
                        (dstBase + t * dModel).update(from: srcBase + t * timeStride, count: dModel)
                    }
                } else {
                    for t in 0..<validFrames {
                        let rowSrc = srcBase + t * timeStride
                        let rowDst = dstBase + t * dModel
                        for d in 0..<dModel {
                            rowDst[d] = rowSrc[d * featStride]
                        }
                    }
                }
            }
        #if arch(arm64)
        case .float16:
            let srcBase = encArray.dataPointer.assumingMemoryBound(to: Float16.self)
            result.withUnsafeMutableBufferPointer { dstBuf in
                guard let dstBase = dstBuf.baseAddress else { return }
                for t in 0..<validFrames {
                    let rowSrc = srcBase + t * timeStride
                    let rowDst = dstBase + t * dModel
                    for d in 0..<dModel {
                        rowDst[d] = Float(rowSrc[d * featStride])
                    }
                }
            }
        #endif
        default:
            for t in 0..<validFrames {
                for d in 0..<dModel {
                    result[t * dModel + d] = encArray[[0, NSNumber(value: t), NSNumber(value: d)]].floatValue
                }
            }
        }

        return CoreMLEncoderOutput(
            features: result,
            validFrames: validFrames,
            dModel: dModel,
            bucketFrames: bucketFrames
        )
    }
}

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
