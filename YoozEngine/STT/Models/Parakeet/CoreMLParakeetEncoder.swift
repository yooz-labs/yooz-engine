// Copyright 2026 Yooz Labs. All rights reserved.

import CoreML
import EngineCore
import Foundation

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
