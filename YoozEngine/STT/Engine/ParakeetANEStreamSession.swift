// ParakeetANEStreamSession.swift
// STTModule
//
// Copyright 2026 Yooz Labs. All rights reserved.

import CoreML
import Foundation
import MLX

/// Identifies the hardware backend that encoded a transcription result.
public enum ParakeetEncoderHardware: String, Sendable, Equatable, Codable {
    case appleNeuralEngine = "cpuAndNeuralEngine"
}

/// Speech boundary event reported by a voice activity detector.
public enum ParakeetSpeechBoundaryEvent: Sendable, Equatable {
    case speechStarted(sample: Int)
    case speechEnded(sample: Int)
}

/// Closure-backed voice activity detector adapter so callers can wire
/// `VADStreamSession` without introducing a module dependency on `VADModule`.
public struct ParakeetSpeechPauseDetector: Sendable {
    public let process: @Sendable ([Float]) async throws -> [ParakeetSpeechBoundaryEvent]
    public let finish: @Sendable () async throws -> ParakeetSpeechBoundaryEvent?
    public let reset: @Sendable () async -> Void

    public init(
        process: @escaping @Sendable ([Float]) async throws -> [ParakeetSpeechBoundaryEvent],
        finish: @escaping @Sendable () async throws -> ParakeetSpeechBoundaryEvent?,
        reset: @escaping @Sendable () async -> Void
    ) {
        self.process = process
        self.finish = finish
        self.reset = reset
    }
}

/// Errors thrown by ``ParakeetANEStreamSession``.
public enum ParakeetANEStreamError: LocalizedError, Equatable {
    case invalidConfiguration(String)
    case modelDirectoryNotFound(path: String)
    case modelLoadFailed(path: String, reason: String)
    case encoderNotFound(path: String)
    case encoderLoadFailed(path: String, reason: String)
    case encoderFailed(reason: String)
    case nonFiniteEncoderOutput
    case finished
    case cancelled

    public var errorDescription: String? {
        switch self {
        case .invalidConfiguration(let reason):
            return "Invalid live Parakeet ANE stream configuration: \(reason)"
        case .modelDirectoryNotFound(let path):
            return "Local Parakeet model directory not found at \(path)"
        case .modelLoadFailed(let path, let reason):
            return "Failed to load Parakeet model from \(path): \(reason)"
        case .encoderNotFound(let path):
            return "Core ML Parakeet encoder not found in \(path)"
        case .encoderLoadFailed(let path, let reason):
            return "Failed to load Core ML Parakeet encoder from \(path): \(reason)"
        case .encoderFailed(let reason):
            return "Core ML Parakeet ANE encoder failed: \(reason)"
        case .nonFiniteEncoderOutput:
            return "Core ML Parakeet ANE encoder produced non-finite values"
        case .finished:
            return "The transcription stream has ended; call reset() to start a new stream"
        case .cancelled:
            return "The transcription stream was cancelled"
        }
    }
}

/// One incremental or terminal transcription update from ``ParakeetANEStreamSession``.
public struct ParakeetANEStreamResult: Sendable, Equatable {
    /// Monotonically growing finalized text (never changes or repeats).
    public let finalText: String
    /// Mutable draft tail after `finalText`.
    public let draftText: String
    /// Combined `finalText` and `draftText`.
    public let text: String
    /// Words promoted to final during this update.
    public let newlyFinalizedWords: [ParakeetTimedWord]
    /// Current draft words after this update.
    public let draftWords: [ParakeetTimedWord]
    /// Hardware that encoded this update (always `.appleNeuralEngine`).
    public let encoderHardware: ParakeetEncoderHardware
    /// Wall-clock duration of the ANE encode + CPU TDT decode pass for this update, in milliseconds.
    public let windowDurationMilliseconds: Double?
    /// Total stream audio processed so far, in seconds.
    public let audioProcessedSeconds: Double
    /// True when a pause ended the current segment.
    public let isSegmentFinal: Bool
    /// True when `finish()` ended the stream.
    public let isStreamFinal: Bool
}

/// Cumulative counters for a ``ParakeetANEStreamSession``.
public struct ParakeetANEStreamMetrics: Sendable, Equatable {
    public let windowsEncoded: Int
    public let wholeSegmentRedecodes: Int
    public let skippedWindows: Int
    public let overlapDisagreementCount: Int
    public let encoderHardware: ParakeetEncoderHardware
}

/// Live streaming Parakeet transcriber whose encoder runs strictly on the Apple
/// Neural Engine (`.cpuAndNeuralEngine`) with a fixed-size sliding window and
/// zero MLX calls during live audio processing.
///
/// Audio arrives in pieces of any length at 16 kHz mono (`Float` in `-1...1`).
/// The session:
/// - computes mel features on CPU via `CPUMelSpectrogram`,
/// - encodes a fixed 504-frame (~5.03 s) sliding window every 0.5 s via
///   `CoreMLParakeetEncoder` (`.cpuAndNeuralEngine`),
/// - decodes tokens on CPU via `tdtDecodeCPU`,
/// - joins overlapping windows by word timestamps so finalized text only grows,
/// - closes segments on pauses reported by a `VADStreamSession` adapter,
///   re-decoding segments `<= 15 s` once as a whole on the ANE for draft words,
/// - skips due windows rather than queueing when work is already in flight, and
/// - throws on any encoder error without ever switching to GPU/MLX.
public actor ParakeetANEStreamSession {

    public struct Configuration: Sendable, Equatable {
        /// Fixed mel-frame window size (default 504 frames, ~5.03 s).
        public var windowMelFrames: Int
        /// Sliding-window advance step in seconds (default 0.5 s).
        public var hopSeconds: Double
        /// Minimum trailing margin before a word can become final (default 1.0 s).
        public var commitMarginSeconds: Double
        /// Maximum segment duration eligible for whole-segment ANE re-decode on pause (default 15.0 s).
        public var maxWholeSegmentSeconds: Double
        /// Overlap disagreement span that counts as a disagreement event (default 3.0 s).
        public var overlapDisagreementSeconds: Double
        /// Whether to warm up the 504-frame ANE bucket during initialization.
        public var warmupOnInit: Bool

        public init(
            windowMelFrames: Int = 504,
            hopSeconds: Double = 0.5,
            commitMarginSeconds: Double = 1.0,
            maxWholeSegmentSeconds: Double = 15.0,
            overlapDisagreementSeconds: Double = 3.0,
            warmupOnInit: Bool = true
        ) {
            self.windowMelFrames = windowMelFrames
            self.hopSeconds = hopSeconds
            self.commitMarginSeconds = commitMarginSeconds
            self.maxWholeSegmentSeconds = maxWholeSegmentSeconds
            self.overlapDisagreementSeconds = overlapDisagreementSeconds
            self.warmupOnInit = warmupOnInit
        }
    }

    private enum Phase {
        case running
        case finished
        case cancelled
        case failed(ParakeetANEStreamError)
    }

    private struct DecodePipeline: @unchecked Sendable {
        let model: ParakeetModel
        let cpuMel: CPUMelSpectrogram
        let encoder: CoreMLParakeetEncoder
        let subsamplingFactor: Int
        let sampleRate: Int
        let hopLength: Int
        let queue: DispatchQueue

        func decode(
            samples: [Float],
            windowStartTime: Double
        ) async throws -> (words: [ParakeetTimedWord], durationMs: Double) {
            try await withCheckedThrowingContinuation { continuation in
                queue.async {
                    do {
                        let result = try autoreleasepool { () -> ([ParakeetTimedWord], Double) in
                            let start = ContinuousClock.now
                            let melResult = cpuMel.compute(
                                samples: samples,
                                subsamplingFactor: subsamplingFactor
                            )
                            guard melResult.alignedFrames > 0 else {
                                let elapsed = ContinuousClock.now - start
                                return ([], elapsed / .milliseconds(1))
                            }
                            let encoded = try encoder.encode(
                                mel: melResult.mel,
                                melFrames: melResult.alignedFrames,
                                featIn: melResult.featIn
                            )
                            guard encoded.features.allSatisfy(\.isFinite) else {
                                throw ParakeetANEStreamError.nonFiniteEncoderOutput
                            }
                            let tokens = try model.tdtDecodeCPU(
                                features: encoded.features,
                                frames: encoded.validFrames,
                                dModel: encoded.dModel
                            )
                            let words = ParakeetANEStreamJoiner.groupTokens(
                                tokens,
                                windowStartTime: windowStartTime
                            )
                            let elapsed = ContinuousClock.now - start
                            return (words, elapsed / .milliseconds(1))
                        }
                        continuation.resume(returning: result)
                    } catch let error as ParakeetANEStreamError {
                        continuation.resume(throwing: error)
                    } catch {
                        continuation.resume(
                            throwing: ParakeetANEStreamError.encoderFailed(
                                reason: error.localizedDescription
                            )
                        )
                    }
                }
            }
        }
    }

    public let configuration: Configuration
    public nonisolated let sampleRate: Int
    public nonisolated let encoderModelURL: URL

    private let pipeline: DecodePipeline
    private let pauseDetector: ParakeetSpeechPauseDetector?
    private let maxWindowSamples: Int
    private let hopSamples: Int
    private let maxWholeSegmentSamples: Int

    private var phase: Phase = .running
    /// Incremented on every `cancel()` and `reset()` so stale in-flight decodes
    /// never mutate state belonging to a cancelled or subsequent generation.
    private var generation: UInt64 = 0
    private var joiner: ParakeetANEStreamJoiner

    /// Total samples appended to the stream since init/reset.
    private var totalSamples: Int = 0
    /// Stream sample offset where the current segment began.
    private var segmentStartSample: Int = 0
    /// Samples belonging to the current segment, retained only while `<= maxWholeSegmentSamples`.
    private var segmentBuffer: [Float] = []
    /// Set once the current segment exceeds `maxWholeSegmentSamples` so memory stays O(1).
    private var segmentExceededWholeLimit: Bool = false
    /// Bounded sliding buffer holding at most the last `maxWindowSamples` samples of the segment.
    private var slidingBuffer: [Float] = []
    /// Stream sample offset of `slidingBuffer[0]`.
    private var slidingBufferStartSample: Int = 0
    /// Next stream sample count at which a sliding-window decode is due.
    private var nextHopSample: Int
    /// Last stream sample count that was decoded in a sliding window.
    private var lastDecodedSample: Int = 0

    /// Number of active in-flight decodes in the current generation (0 or 1).
    private var activeDecodeCount: Int = 0
    /// Continuations awaiting completion of the active decode (used by `finish()`).
    private var decodeDrainWaiters: [CheckedContinuation<Void, Never>] = []
    /// FIFO gate serializing `pauseDetector.process` and sample ingestion across concurrent callers.
    private var isIngesting: Bool = false
    private var ingestWaiters: [CheckedContinuation<Void, Never>] = []
    /// VAD `.speechEnded(sample:)` cut points received while a decode was already in flight.
    private var pendingSpeechEnds: [Int] = []

    private var windowsEncoded: Int = 0
    private var wholeSegmentRedecodes: Int = 0
    private var skippedWindows: Int = 0

    /// Load Parakeet and its Core ML ANE encoder from a local directory.
    /// Downloads nothing and never falls back to MLX/GPU for encoding.
    public init(
        modelDirectory: URL,
        configuration: Configuration = Configuration(),
        pauseDetector: ParakeetSpeechPauseDetector? = nil
    ) async throws {
        guard configuration.windowMelFrames >= 8,
              configuration.windowMelFrames <= CoreMLParakeetEncoder.maxMelFrames else {
            throw ParakeetANEStreamError.invalidConfiguration(
                "windowMelFrames must be in 8...\(CoreMLParakeetEncoder.maxMelFrames)"
            )
        }
        guard configuration.hopSeconds.isFinite, configuration.hopSeconds > 0 else {
            throw ParakeetANEStreamError.invalidConfiguration("hopSeconds must be finite and positive")
        }
        guard configuration.commitMarginSeconds.isFinite, configuration.commitMarginSeconds >= 0 else {
            throw ParakeetANEStreamError.invalidConfiguration("commitMarginSeconds must be finite and non-negative")
        }
        guard configuration.maxWholeSegmentSeconds.isFinite, configuration.maxWholeSegmentSeconds > 0 else {
            throw ParakeetANEStreamError.invalidConfiguration("maxWholeSegmentSeconds must be finite and positive")
        }
        guard configuration.overlapDisagreementSeconds.isFinite, configuration.overlapDisagreementSeconds > 0 else {
            throw ParakeetANEStreamError.invalidConfiguration("overlapDisagreementSeconds must be finite and positive")
        }

        var isDir: ObjCBool = false
        guard FileManager.default.fileExists(atPath: modelDirectory.path, isDirectory: &isDir),
              isDir.boolValue else {
            throw ParakeetANEStreamError.modelDirectoryNotFound(path: modelDirectory.path)
        }

        let loadedModel: ParakeetModel
        do {
            loadedModel = try Device.withDefaultDevice(.cpu) {
                let model = try ParakeetModel.fromDirectory(modelDirectory, dtype: .bfloat16)
                model.prepareCPUDecoder()
                return model
            }
        } catch {
            throw ParakeetANEStreamError.modelLoadFailed(
                path: modelDirectory.path,
                reason: error.localizedDescription
            )
        }

        let encoderURL = try Self.resolveLocalEncoderURL(in: modelDirectory)
        let encoder: CoreMLParakeetEncoder
        do {
            encoder = try CoreMLParakeetEncoder(
                compiledModelURL: encoderURL,
                featureDimension: loadedModel.config.preprocessor.features
            )
            if configuration.warmupOnInit {
                _ = try encoder.warmup()
            }
        } catch {
            throw ParakeetANEStreamError.encoderLoadFailed(
                path: encoderURL.path,
                reason: error.localizedDescription
            )
        }

        let sr = loadedModel.config.preprocessor.sampleRate
        let hopLen = loadedModel.config.preprocessor.hopLength
        let subsampling = loadedModel.config.encoder.subsamplingFactor
        let cpuMel = loadedModel.cpuMelSpectrogram(mode: .normal)

        self.configuration = configuration
        self.sampleRate = sr
        self.encoderModelURL = encoderURL
        self.pauseDetector = pauseDetector
        self.pipeline = DecodePipeline(
            model: loadedModel,
            cpuMel: cpuMel,
            encoder: encoder,
            subsamplingFactor: subsampling,
            sampleRate: sr,
            hopLength: hopLen,
            queue: DispatchQueue(label: "live.yooz.engine.parakeet-ane-stream", qos: .userInitiated)
        )

        // CPUMelSpectrogram produces `1 + sampleCount / hopLength` unaligned frames,
        // so `(windowMelFrames - 1) * hopLength` samples yields exactly `windowMelFrames`
        // frames and never spills into a larger Core ML bucket.
        self.maxWindowSamples = max(hopLen, (configuration.windowMelFrames - 1) * hopLen)
        self.hopSamples = max(1, Int((configuration.hopSeconds * Double(sr)).rounded()))
        let ceilingSamples = (CoreMLParakeetEncoder.maxMelFrames - 1) * hopLen
        self.maxWholeSegmentSamples = min(
            ceilingSamples,
            Int((configuration.maxWholeSegmentSeconds * Double(sr)).rounded())
        )
        self.nextHopSample = self.hopSamples
        self.joiner = ParakeetANEStreamJoiner(
            commitMarginSeconds: configuration.commitMarginSeconds,
            overlapDisagreementSeconds: configuration.overlapDisagreementSeconds
        )
        self.slidingBuffer.reserveCapacity(self.maxWindowSamples)
    }

    /// Current session metrics.
    public var metrics: ParakeetANEStreamMetrics {
        ParakeetANEStreamMetrics(
            windowsEncoded: windowsEncoded,
            wholeSegmentRedecodes: wholeSegmentRedecodes,
            skippedWindows: skippedWindows,
            overlapDisagreementCount: joiner.overlapDisagreementCount,
            encoderHardware: .appleNeuralEngine
        )
    }

    /// Feed the next audio samples (16 kHz mono Float in `-1...1`) of any length.
    ///
    /// Sample ingestion and pause detection are strictly serialized in arrival order.
    /// If a window decode is already in flight, samples are buffered, any VAD pause
    /// boundaries are queued for processing once the active decode finishes, and any
    /// due hops that arrive while busy are skipped and counted so work never piles up.
    public func process(_ samples: [Float]) async throws -> [ParakeetANEStreamResult] {
        try checkRunning()
        guard !samples.isEmpty else { return [] }

        let runGeneration = generation
        await acquireIngestLock()
        var holdsIngestLock = true
        defer {
            if holdsIngestLock {
                releaseIngestLock()
            }
        }

        guard generation == runGeneration else { return [] }
        try checkRunning()
        let pieceStartSample = totalSamples
        let speechEnds: [Int]
        if let pauseDetector {
            let events = try await pauseDetector.process(samples)
            guard generation == runGeneration else { return [] }
            try checkRunning()
            speechEnds = events.compactMap { event -> Int? in
                if case .speechEnded(let sample) = event { return sample }
                return nil
            }
        } else {
            speechEnds = []
        }

        if activeDecodeCount > 0 {
            appendToSegmentBuffers(samples)
            enqueuePendingSpeechEnds(speechEnds)
            skipDueHopsWhileBusy()
            return []
        }

        // Fast path: no decode is active; release the ingest lock before decoding so
        // concurrent callers can still buffer audio and skip due hops while we encode.
        if speechEnds.isEmpty && pendingSpeechEnds.isEmpty && samples.count <= hopSamples {
            appendToSegmentBuffers(samples)
            holdsIngestLock = false
            releaseIngestLock()
            return try await drainPendingAndDueHops(runGeneration: runGeneration)
        }

        // Multi-hop or pause-bearing piece: process slices in strict order while holding
        // the ingest lock only around buffer mutations, releasing around ANE decodes.
        var results: [ParakeetANEStreamResult] = []
        var consumedInPiece = 0

        for endSample in speechEnds {
            let cutInPiece = max(consumedInPiece, min(samples.count, endSample - pieceStartSample))
            if cutInPiece > consumedInPiece {
                let slice = Array(samples[consumedInPiece..<cutInPiece])
                consumedInPiece = cutInPiece
                results.append(
                    contentsOf: try await ingestSliceAndDecode(
                        slice,
                        runGeneration: runGeneration,
                        holdsIngestLock: &holdsIngestLock
                    )
                )
                guard generation == runGeneration else { return [] }
            }
            try checkRunning()
            if activeDecodeCount > 0 {
                enqueuePendingSpeechEnds([endSample])
            } else {
                holdsIngestLock = false
                releaseIngestLock()
                if let closed = try await closeCurrentSegment(
                    cutAtSample: endSample,
                    isStreamFinal: false,
                    runGeneration: runGeneration
                ) {
                    results.append(closed)
                }
                await acquireIngestLock()
                holdsIngestLock = true
                guard generation == runGeneration else { return [] }
            }
        }

        if consumedInPiece < samples.count {
            let tail = Array(samples[consumedInPiece..<samples.count])
            results.append(
                contentsOf: try await ingestSliceAndDecode(
                    tail,
                    runGeneration: runGeneration,
                    holdsIngestLock: &holdsIngestLock
                )
            )
        }

        holdsIngestLock = false
        releaseIngestLock()
        if generation == runGeneration && activeDecodeCount == 0 {
            results.append(contentsOf: try await drainPendingSpeechEnds(runGeneration: runGeneration))
        }
        return results
    }

    /// End the stream, finalizing any open segment and returning the terminal result.
    public func finish() async throws -> ParakeetANEStreamResult {
        try checkRunning()
        let runGeneration = generation

        // Wait for any in-flight ingest and active decode to settle cleanly before closing.
        await acquireIngestLock()
        var holdsIngestLock = true
        defer {
            if holdsIngestLock {
                releaseIngestLock()
            }
        }
        guard generation == runGeneration else {
            throw ParakeetANEStreamError.cancelled
        }
        try checkRunning()
        if let pauseDetector {
            let lastEvent = try await pauseDetector.finish()
            guard generation == runGeneration else {
                throw ParakeetANEStreamError.cancelled
            }
            try checkRunning()
            if case .speechEnded(let sample) = lastEvent {
                enqueuePendingSpeechEnds([sample])
            }
        }
        holdsIngestLock = false
        releaseIngestLock()

        await waitForActiveDecodeToDrain()
        guard generation == runGeneration else {
            throw ParakeetANEStreamError.cancelled
        }
        try checkRunning()

        // Drain any queued VAD pauses before closing the final segment.
        _ = try await drainPendingSpeechEnds(runGeneration: runGeneration)
        guard generation == runGeneration else {
            throw ParakeetANEStreamError.cancelled
        }
        try checkRunning()

        if let closed = try await closeCurrentSegment(
            cutAtSample: totalSamples,
            isStreamFinal: true,
            runGeneration: runGeneration
        ) {
            guard generation == runGeneration else {
                throw ParakeetANEStreamError.cancelled
            }
            phase = .finished
            return closed
        }

        guard generation == runGeneration else {
            throw ParakeetANEStreamError.cancelled
        }
        phase = .finished
        return makeResult(
            newlyFinalized: [],
            windowDurationMs: nil,
            isSegmentFinal: true,
            isStreamFinal: true
        )
    }

    /// Cancel the session immediately. If a window is currently in flight, it ends
    /// within that window and produces no more text.
    public func cancel() {
        generation &+= 1
        phase = .cancelled
        activeDecodeCount = 0
        pendingSpeechEnds.removeAll(keepingCapacity: true)
        joiner.reset()
        clearSegmentBuffers()
        resumeAllDecodeWaiters()
    }

    /// Reset all state to start a fresh stream on the same loaded model.
    public func reset() async {
        generation &+= 1
        phase = .running
        activeDecodeCount = 0
        pendingSpeechEnds.removeAll(keepingCapacity: true)
        joiner.reset()
        totalSamples = 0
        segmentStartSample = 0
        clearSegmentBuffers()
        nextHopSample = hopSamples
        lastDecodedSample = 0
        windowsEncoded = 0
        wholeSegmentRedecodes = 0
        skippedWindows = 0
        resumeAllDecodeWaiters()
        if let pauseDetector {
            await pauseDetector.reset()
        }
    }

    // MARK: - Private Synchronization

    private func acquireIngestLock() async {
        if !isIngesting {
            isIngesting = true
            return
        }
        await withCheckedContinuation { continuation in
            ingestWaiters.append(continuation)
        }
    }

    private func releaseIngestLock() {
        if !ingestWaiters.isEmpty {
            let next = ingestWaiters.removeFirst()
            next.resume()
        } else {
            isIngesting = false
        }
    }

    private func waitForActiveDecodeToDrain() async {
        guard activeDecodeCount > 0 else { return }
        await withCheckedContinuation { continuation in
            decodeDrainWaiters.append(continuation)
        }
    }

    private func resumeAllDecodeWaiters() {
        guard !decodeDrainWaiters.isEmpty else { return }
        let waiters = decodeDrainWaiters
        decodeDrainWaiters.removeAll(keepingCapacity: true)
        for waiter in waiters {
            waiter.resume()
        }
    }

    private func checkRunning() throws {
        switch phase {
        case .running: return
        case .finished: throw ParakeetANEStreamError.finished
        case .cancelled: throw ParakeetANEStreamError.cancelled
        case .failed(let error): throw error
        }
    }

    private func enqueuePendingSpeechEnds(_ ends: [Int]) {
        for sample in ends where sample > segmentStartSample {
            if !pendingSpeechEnds.contains(sample) {
                pendingSpeechEnds.append(sample)
            }
        }
        pendingSpeechEnds.sort()
    }

    // MARK: - Private Buffering & Decoding

    private func appendToSegmentBuffers(_ samples: [Float]) {
        guard !samples.isEmpty else { return }
        if slidingBuffer.isEmpty {
            slidingBufferStartSample = totalSamples
        }
        totalSamples += samples.count

        // Update bounded sliding buffer (always <= maxWindowSamples).
        if samples.count >= maxWindowSamples {
            let tailStart = samples.count - maxWindowSamples
            slidingBuffer = Array(samples[tailStart...])
            slidingBufferStartSample = totalSamples - maxWindowSamples
        } else {
            slidingBuffer.append(contentsOf: samples)
            if slidingBuffer.count > maxWindowSamples {
                let overflow = slidingBuffer.count - maxWindowSamples
                slidingBuffer.removeFirst(overflow)
                slidingBufferStartSample += overflow
            }
        }

        // Update whole-segment buffer only while within the 15 s ceiling.
        if !segmentExceededWholeLimit {
            if segmentBuffer.count + samples.count <= maxWholeSegmentSamples {
                segmentBuffer.append(contentsOf: samples)
            } else {
                segmentExceededWholeLimit = true
                segmentBuffer.removeAll(keepingCapacity: false)
            }
        }
    }

    private func clearSegmentBuffers() {
        segmentBuffer.removeAll(keepingCapacity: true)
        segmentExceededWholeLimit = false
        slidingBuffer.removeAll(keepingCapacity: true)
        slidingBufferStartSample = totalSamples
    }

    private func skipDueHopsWhileBusy() {
        while totalSamples >= nextHopSample {
            skippedWindows += 1
            nextHopSample += hopSamples
        }
    }

    /// Called while holding the ingest lock; releases around each decode pass and re-acquires.
    private func ingestSliceAndDecode(
        _ slice: [Float],
        runGeneration: UInt64,
        holdsIngestLock: inout Bool
    ) async throws -> [ParakeetANEStreamResult] {
        guard !slice.isEmpty else { return [] }
        var results: [ParakeetANEStreamResult] = []
        var offset = 0
        while offset < slice.count {
            guard generation == runGeneration else { return [] }
            try checkRunning()
            let step = min(hopSamples, slice.count - offset)
            appendToSegmentBuffers(Array(slice[offset..<(offset + step)]))
            offset += step
            if activeDecodeCount > 0 {
                skipDueHopsWhileBusy()
                break
            }
            holdsIngestLock = false
            releaseIngestLock()
            let hopUpdates = try await runDueHops(runGeneration: runGeneration)
            results.append(contentsOf: hopUpdates)
            await acquireIngestLock()
            holdsIngestLock = true
        }
        return results
    }

    private func drainPendingAndDueHops(runGeneration: UInt64) async throws -> [ParakeetANEStreamResult] {
        var results = try await runDueHops(runGeneration: runGeneration)
        if generation == runGeneration && activeDecodeCount == 0 {
            results.append(contentsOf: try await drainPendingSpeechEnds(runGeneration: runGeneration))
        }
        return results
    }

    private func drainPendingSpeechEnds(runGeneration: UInt64) async throws -> [ParakeetANEStreamResult] {
        var results: [ParakeetANEStreamResult] = []
        while !pendingSpeechEnds.isEmpty {
            guard generation == runGeneration else { return [] }
            try checkRunning()
            let cutSample = pendingSpeechEnds.removeFirst()
            guard cutSample > segmentStartSample else { continue }
            if let closed = try await closeCurrentSegment(
                cutAtSample: min(cutSample, totalSamples),
                isStreamFinal: false,
                runGeneration: runGeneration
            ) {
                results.append(closed)
            }
        }
        return results
    }

    private func runDueHops(runGeneration: UInt64) async throws -> [ParakeetANEStreamResult] {
        var results: [ParakeetANEStreamResult] = []
        while totalSamples >= nextHopSample {
            guard generation == runGeneration else { return [] }
            try checkRunning()
            guard activeDecodeCount == 0 else {
                skipDueHopsWhileBusy()
                break
            }
            guard !slidingBuffer.isEmpty else {
                nextHopSample += hopSamples
                continue
            }

            let targetHopEnd = min(totalSamples, nextHopSample)
            let windowSamples: [Float]
            let windowStartSample: Int
            let windowEndSample: Int

            let availableEnd = slidingBufferStartSample + slidingBuffer.count
            if targetHopEnd < availableEnd && targetHopEnd > slidingBufferStartSample {
                let count = targetHopEnd - slidingBufferStartSample
                windowSamples = Array(slidingBuffer[0..<count])
                windowStartSample = slidingBufferStartSample
                windowEndSample = targetHopEnd
            } else {
                windowSamples = slidingBuffer
                windowStartSample = slidingBufferStartSample
                windowEndSample = availableEnd
            }

            nextHopSample += hopSamples

            guard let update = try await encodeSlidingWindow(
                samples: windowSamples,
                windowStartSample: windowStartSample,
                windowEndSample: windowEndSample,
                runGeneration: runGeneration
            ) else {
                break
            }
            results.append(update)
        }
        return results
    }

    private func encodeSlidingWindow(
        samples: [Float],
        windowStartSample: Int,
        windowEndSample: Int,
        runGeneration: UInt64
    ) async throws -> ParakeetANEStreamResult? {
        guard generation == runGeneration else { return nil }
        try checkRunning()
        guard !samples.isEmpty else { return nil }

        let windowStartTime = Double(windowStartSample) / Double(sampleRate)
        let windowEndTime = Double(windowEndSample) / Double(sampleRate)
        let isLeftEdgeTruncated = windowStartSample > segmentStartSample

        activeDecodeCount += 1
        defer {
            if generation == runGeneration {
                activeDecodeCount = max(0, activeDecodeCount - 1)
                if activeDecodeCount == 0 {
                    resumeAllDecodeWaiters()
                }
            }
        }

        let decoded: (words: [ParakeetTimedWord], durationMs: Double)
        do {
            decoded = try await pipeline.decode(
                samples: samples,
                windowStartTime: windowStartTime
            )
        } catch let error as ParakeetANEStreamError {
            guard generation == runGeneration else { return nil }
            phase = .failed(error)
            throw error
        } catch {
            guard generation == runGeneration else { return nil }
            let wrapped = ParakeetANEStreamError.encoderFailed(reason: error.localizedDescription)
            phase = .failed(wrapped)
            throw wrapped
        }

        guard generation == runGeneration else { return nil }

        windowsEncoded += 1
        lastDecodedSample = windowEndSample

        let joinUpdate = joiner.applyWindow(
            decoded.words,
            windowStartTime: windowStartTime,
            windowEndTime: windowEndTime,
            isLeftEdgeTruncated: isLeftEdgeTruncated
        )

        return makeResult(
            newlyFinalized: joinUpdate.newlyFinalized,
            windowDurationMs: decoded.durationMs,
            isSegmentFinal: false,
            isStreamFinal: false
        )
    }

    private func closeCurrentSegment(
        cutAtSample: Int,
        isStreamFinal: Bool,
        runGeneration: UInt64
    ) async throws -> ParakeetANEStreamResult? {
        guard generation == runGeneration else { return nil }
        try checkRunning()

        let effectiveCut = max(segmentStartSample, min(cutAtSample, totalSamples))
        let segmentLength = effectiveCut - segmentStartSample
        guard segmentLength > 0 || !joiner.draftWords.isEmpty else {
            return nil
        }

        let segmentEndTime = Double(effectiveCut) / Double(sampleRate)
        var durationMs: Double?
        let newlyFinalized: [ParakeetTimedWord]

        // Preserve any post-pause samples that arrived while a decode was active so they
        // belong to the next segment rather than being folded into the closing segment.
        let postPauseCount = max(0, totalSamples - effectiveCut)

        if !segmentExceededWholeLimit && !segmentBuffer.isEmpty {
            let takeCount = min(segmentBuffer.count, segmentLength)
            let samplesToDecode = takeCount == segmentBuffer.count
                ? segmentBuffer
                : Array(segmentBuffer[0..<takeCount])
            let segStartTime = Double(segmentStartSample) / Double(sampleRate)

            activeDecodeCount += 1
            defer {
                if generation == runGeneration {
                    activeDecodeCount = max(0, activeDecodeCount - 1)
                    if activeDecodeCount == 0 {
                        resumeAllDecodeWaiters()
                    }
                }
            }

            let decoded: (words: [ParakeetTimedWord], durationMs: Double)
            do {
                decoded = try await pipeline.decode(
                    samples: samplesToDecode,
                    windowStartTime: segStartTime
                )
            } catch let error as ParakeetANEStreamError {
                guard generation == runGeneration else { return nil }
                phase = .failed(error)
                throw error
            } catch {
                guard generation == runGeneration else { return nil }
                let wrapped = ParakeetANEStreamError.encoderFailed(reason: error.localizedDescription)
                phase = .failed(wrapped)
                throw wrapped
            }

            guard generation == runGeneration else { return nil }

            wholeSegmentRedecodes += 1
            durationMs = decoded.durationMs
            newlyFinalized = joiner.closeSegmentWithWholeDecode(
                decoded.words,
                segmentEndTime: segmentEndTime
            )
        } else {
            var tailFinalized: [ParakeetTimedWord] = []
            if effectiveCut > lastDecodedSample && !slidingBuffer.isEmpty {
                let tailEndInSliding = min(slidingBuffer.count, max(0, effectiveCut - slidingBufferStartSample))
                if tailEndInSliding > 0 {
                    let tailSlice = tailEndInSliding == slidingBuffer.count
                        ? slidingBuffer
                        : Array(slidingBuffer[0..<tailEndInSliding])
                    if let tailUpdate = try await encodeSlidingWindow(
                        samples: tailSlice,
                        windowStartSample: slidingBufferStartSample,
                        windowEndSample: slidingBufferStartSample + tailEndInSliding,
                        runGeneration: runGeneration
                    ) {
                        tailFinalized = tailUpdate.newlyFinalizedWords
                        durationMs = tailUpdate.windowDurationMilliseconds
                    }
                    guard generation == runGeneration else { return nil }
                }
            }
            newlyFinalized = tailFinalized + joiner.closeSegmentKeepingJoined(segmentEndTime: segmentEndTime)
        }

        // Carry over any post-pause samples into the new segment cleanly.
        let carryoverSamples: [Float]
        if postPauseCount > 0 {
            let startInSliding = max(0, slidingBuffer.count - postPauseCount)
            carryoverSamples = Array(slidingBuffer[startInSliding...])
        } else {
            carryoverSamples = []
        }

        segmentStartSample = effectiveCut
        clearSegmentBuffers()
        if !carryoverSamples.isEmpty {
            slidingBuffer = carryoverSamples
            slidingBufferStartSample = totalSamples - carryoverSamples.count
            if carryoverSamples.count <= maxWholeSegmentSamples {
                segmentBuffer = carryoverSamples
            } else {
                segmentExceededWholeLimit = true
            }
        }
        nextHopSample = max(totalSamples, effectiveCut) + hopSamples
        lastDecodedSample = effectiveCut

        return makeResult(
            newlyFinalized: newlyFinalized,
            windowDurationMs: durationMs,
            isSegmentFinal: true,
            isStreamFinal: isStreamFinal
        )
    }

    private func makeResult(
        newlyFinalized: [ParakeetTimedWord],
        windowDurationMs: Double?,
        isSegmentFinal: Bool,
        isStreamFinal: Bool
    ) -> ParakeetANEStreamResult {
        ParakeetANEStreamResult(
            finalText: joiner.finalText,
            draftText: joiner.draftText,
            text: joiner.fullText,
            newlyFinalizedWords: newlyFinalized,
            draftWords: joiner.draftWords,
            encoderHardware: .appleNeuralEngine,
            windowDurationMilliseconds: windowDurationMs,
            audioProcessedSeconds: Double(totalSamples) / Double(sampleRate),
            isSegmentFinal: isSegmentFinal,
            isStreamFinal: isStreamFinal
        )
    }

    private static func resolveLocalEncoderURL(in modelDirectory: URL) throws -> URL {
        let resolution = CoreMLParakeetEncoder.resolveArtifact(
            modelDirectory: modelDirectory,
            backend: .coreml,
            environment: [:]
        )
        switch resolution {
        case .compiled(let url):
            return url
        case .package(let source, let destination):
            do {
                return try CoreMLParakeetEncoder.compilePackageOnce(
                    packageURL: source,
                    destinationURL: destination
                )
            } catch {
                throw ParakeetANEStreamError.encoderLoadFailed(
                    path: source.path,
                    reason: error.localizedDescription
                )
            }
        case .missing, .useMLX:
            throw ParakeetANEStreamError.encoderNotFound(path: modelDirectory.path)
        }
    }
}
