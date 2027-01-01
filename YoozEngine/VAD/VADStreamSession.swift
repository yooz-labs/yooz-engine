// VADStreamSession.swift
// YoozEngine
//
// Copyright 2026 Yooz Labs. All rights reserved.

import CoreML
import Foundation

/// Voice activity detection for a live stream, using the Silero VAD v6.0.0
/// Core ML model.
///
/// Audio arrives in pieces of any length. The session cuts it into frames of
/// 512 samples (32 ms at 16 kHz), asks the model about each frame, and returns
/// an event when speech starts or ends. The model state, the smoothing
/// counters, and the samples of an incomplete frame last from call to call, so
/// the events do not depend on how the stream was cut.
///
/// ```swift
/// let session = try await VADStreamSession(modelURL: url)
/// for await piece in microphone {
///     for event in try await session.process(piece) { ... }
/// }
/// let last = try await session.finish()
/// ```
///
/// Every session loads its own model and shares nothing with other sessions.
///
/// There is no second detection method behind the model. When the model cannot
/// be loaded, or a frame cannot be judged, the session throws. After a frame
/// has failed, the session throws the same error until ``reset()``, because the
/// position in the stream and the model state are no longer reliable.
public actor VADStreamSession {

    /// The smoothing that turns one probability per frame into speech events.
    public struct Configuration: Sendable, Equatable {
        /// A frame counts as speech when its probability is above this value.
        public var threshold: Float
        /// Number of speech frames in a row that start speech.
        public var startFrames: Int
        /// Number of silent frames in a row that end speech.
        public var endFrames: Int

        public init(threshold: Float = 0.5, startFrames: Int = 2, endFrames: Int = 8) {
            self.threshold = threshold
            self.startFrames = startFrames
            self.endFrames = endFrames
        }
    }

    /// Samples per second that the model expects.
    public static let sampleRate = 16_000
    /// Samples in one frame.
    public static let frameLength = 512

    private enum Phase {
        case running
        case finished
        case failed(VADStreamError)
    }

    private let configuration: Configuration
    private let model: SileroModel
    private var smoother: SpeechSmoother
    private var phase = Phase.running
    /// Samples of the frame that is not complete yet; always fewer than one frame
    /// between two calls.
    private var pending: [Float] = []
    /// Complete frames since the start of the session.
    private var frameCount = 0

    /// Load the model and start a session.
    ///
    /// - Parameters:
    ///   - modelURL: The Silero VAD v6.0.0 model, as an `.mlpackage` or as a
    ///     compiled `.mlmodelc`. A package is compiled first, into a temporary
    ///     copy that lives as long as the session.
    ///   - configuration: Threshold and smoothing.
    /// - Throws: ``VADStreamError`` if the configuration is not usable or the
    ///   model is missing, damaged, or a different model.
    public init(modelURL: URL, configuration: Configuration = Configuration()) async throws {
        guard configuration.threshold >= 0, configuration.threshold < 1 else {
            throw VADStreamError.invalidConfiguration("the threshold must be at least 0 and below 1")
        }
        guard configuration.startFrames >= 1, configuration.endFrames >= 1 else {
            throw VADStreamError.invalidConfiguration("speech needs at least one frame to start and one to end")
        }
        self.configuration = configuration
        self.smoother = SpeechSmoother(configuration: configuration)
        self.model = try await SileroModel(url: modelURL)
        pending.reserveCapacity(Self.frameLength)
    }

    /// Take the next samples of the stream.
    ///
    /// - Parameter samples: Mono audio at 16 kHz in the range -1...1, of any
    ///   length. Samples that do not fill a frame are kept for the next call.
    /// - Returns: The events of all frames that these samples completed, in order.
    /// - Throws: ``VADStreamError/frameFailed(sample:reason:)`` if a frame cannot
    ///   be judged, and ``VADStreamError/finished`` after ``finish()``.
    public func process(_ samples: [Float]) throws -> [VADStreamEvent] {
        try checkRunning()
        var events: [VADStreamEvent] = []
        var position = 0
        while position < samples.count {
            let count = min(Self.frameLength - pending.count, samples.count - position)
            pending.append(contentsOf: samples[position..<position + count])
            position += count
            guard pending.count == Self.frameLength else { break }
            if let event = try processPendingFrame() {
                events.append(event)
            }
        }
        return events
    }

    /// End the stream and close speech that is still open.
    ///
    /// Open speech ends after the last complete frame. Samples that do not fill
    /// a frame are not judged. Afterwards the session accepts audio again only
    /// after ``reset()``.
    ///
    /// - Returns: The end of the open speech, or `nil` if there was none.
    /// - Throws: The error of a failed frame, or ``VADStreamError/finished`` if
    ///   the stream has already ended.
    public func finish() throws -> VADStreamEvent? {
        try checkRunning()
        phase = .finished
        guard smoother.isSpeech else { return nil }
        return .speechEnded(sample: frameCount * Self.frameLength)
    }

    /// Start a new stream: clears the model state, the counters, the kept
    /// samples, and an earlier failure. Sample positions count from 0 again.
    public func reset() {
        model.reset()
        smoother = SpeechSmoother(configuration: configuration)
        pending.removeAll(keepingCapacity: true)
        frameCount = 0
        phase = .running
    }

    // MARK: - Internal

    /// Samples that the session holds between two calls.
    var keptSampleCount: Int { pending.count + model.context.count }

    /// The compiled copy that this session made of a model package.
    var temporaryModelURL: URL? { model.temporaryCopy?.url }

    private func checkRunning() throws {
        switch phase {
        case .running: return
        case .finished: throw VADStreamError.finished
        case .failed(let error): throw error
        }
    }

    private func processPendingFrame() throws -> VADStreamEvent? {
        let probability: Float
        do {
            // Core ML returns autoreleased objects; a long stream must not collect them.
            probability = try autoreleasepool { try model.probability(of: pending) }
        } catch {
            let failure = VADStreamError.frameFailed(
                sample: frameCount * Self.frameLength,
                reason: error.localizedDescription
            )
            phase = .failed(failure)
            throw failure
        }
        pending.removeAll(keepingCapacity: true)
        let change = smoother.update(isSpeechFrame: probability > configuration.threshold, frame: frameCount)
        frameCount += 1
        switch change {
        case .started(let frame): return .speechStarted(sample: frame * Self.frameLength)
        case .ended(let frame): return .speechEnded(sample: frame * Self.frameLength)
        case nil: return nil
        }
    }
}

// MARK: - Events and errors

/// A change between silence and speech. Positions count samples from the start
/// of the session.
public enum VADStreamEvent: Sendable, Equatable {
    /// Speech started; `sample` is the first sample of the first speech frame.
    case speechStarted(sample: Int)
    /// Speech ended; `sample` is the first sample after the last speech frame,
    /// or after the last complete frame if the stream ended during speech.
    case speechEnded(sample: Int)
}

public enum VADStreamError: LocalizedError, Equatable {
    case invalidConfiguration(String)
    case modelNotFound(path: String)
    case modelNotLoadable(path: String, reason: String)
    /// The file is a Core ML model, but not with the inputs and outputs of
    /// Silero VAD v6.0.0.
    case unexpectedModel(path: String, reason: String)
    /// `sample` is the first sample of the frame that could not be judged.
    case frameFailed(sample: Int, reason: String)
    /// The stream has ended; only `reset()` starts a new one.
    case finished

    public var errorDescription: String? {
        switch self {
        case .invalidConfiguration(let reason):
            return "Voice detection settings are not usable: \(reason)"
        case .modelNotFound(let path):
            return "No voice detection model at \(path)"
        case .modelNotLoadable(let path, let reason):
            return "The voice detection model at \(path) cannot be loaded: \(reason)"
        case .unexpectedModel(let path, let reason):
            return "The model at \(path) is not Silero VAD v6.0.0: \(reason)"
        case .frameFailed(let sample, let reason):
            return "Voice detection failed at sample \(sample): \(reason)"
        case .finished:
            return "The voice detection stream has ended; reset the session to start a new one"
        }
    }
}

// MARK: - Smoothing

/// Turns speech and silence frames into starts and ends of speech.
struct SpeechSmoother {
    enum Change: Equatable {
        /// `frame` is the first frame of speech.
        case started(frame: Int)
        /// `frame` is the first frame of silence.
        case ended(frame: Int)
    }

    private let startFrames: Int
    private let endFrames: Int
    private var speechRun = 0
    private var silenceRun = 0
    private(set) var isSpeech = false

    init(configuration: VADStreamSession.Configuration) {
        startFrames = configuration.startFrames
        endFrames = configuration.endFrames
    }

    mutating func update(isSpeechFrame: Bool, frame: Int) -> Change? {
        if isSpeechFrame {
            speechRun += 1
            silenceRun = 0
            guard !isSpeech, speechRun >= startFrames else { return nil }
            isSpeech = true
            return .started(frame: frame - startFrames + 1)
        }
        silenceRun += 1
        speechRun = 0
        guard isSpeech, silenceRun >= endFrames else { return nil }
        isSpeech = false
        return .ended(frame: frame - endFrames + 1)
    }
}

// MARK: - Model

/// The Core ML model with the state that it carries from frame to frame.
///
/// The model has no memory of its own: every call takes the hidden and cell
/// state of the call before, and the last 64 samples of the frame before.
final class SileroModel {
    static let contextLength = 64
    static let stateLength = 128
    static let inputLength = contextLength + VADStreamSession.frameLength

    private struct UnusableOutput: LocalizedError {
        let errorDescription: String?
    }

    fileprivate let temporaryCopy: TemporaryModel?
    private let model: MLModel
    private let input: MLMultiArray
    private let zeroState: MLMultiArray
    private var hiddenState: MLMultiArray
    private var cellState: MLMultiArray
    private(set) var context = [Float](repeating: 0, count: contextLength)

    init(url: URL) async throws {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw VADStreamError.modelNotFound(path: url.path)
        }
        do {
            let compiledURL: URL
            if url.pathExtension == "mlmodelc" {
                temporaryCopy = nil
                compiledURL = url
            } else {
                compiledURL = try await MLModel.compileModel(at: url)
                temporaryCopy = TemporaryModel(url: compiledURL)
            }
            let settings = MLModelConfiguration()
            settings.computeUnits = .cpuAndNeuralEngine
            model = try await MLModel.load(contentsOf: compiledURL, configuration: settings)
            input = try MLMultiArray(shape: [1, NSNumber(value: Self.inputLength)], dataType: .float32)
            zeroState = try MLMultiArray(shape: [1, NSNumber(value: Self.stateLength)], dataType: .float32)
        } catch {
            throw VADStreamError.modelNotLoadable(path: url.path, reason: error.localizedDescription)
        }
        for index in 0..<Self.stateLength {
            zeroState[index] = 0
        }
        hiddenState = zeroState
        cellState = zeroState
        try checkInterface(path: url.path)
    }

    func reset() {
        hiddenState = zeroState
        cellState = zeroState
        context = [Float](repeating: 0, count: Self.contextLength)
    }

    /// The probability that a frame contains speech. The state moves on only if
    /// the whole answer is usable.
    func probability(of frame: [Float]) throws -> Float {
        input.withUnsafeMutableBufferPointer(ofType: Float.self) { buffer, _ in
            _ = buffer.update(fromContentsOf: context)
            _ = buffer[Self.contextLength...].update(fromContentsOf: frame)
        }
        let output = try model.prediction(from: MLDictionaryFeatureProvider(dictionary: [
            "audio_input": input,
            "hidden_state": hiddenState,
            "cell_state": cellState,
        ]))
        guard let probability = output.featureValue(for: "vad_output")?.multiArrayValue?[0].floatValue,
              let newHiddenState = output.featureValue(for: "new_hidden_state")?.multiArrayValue,
              let newCellState = output.featureValue(for: "new_cell_state")?.multiArrayValue else {
            throw UnusableOutput(errorDescription: "the model gave no complete answer")
        }
        // Samples far outside -1...1 or not a number overflow the model. Its state
        // is then lost for good, while the probability stays at a believable 0.51.
        guard probability.isFinite, Self.isFinite(newHiddenState), Self.isFinite(newCellState) else {
            throw UnusableOutput(errorDescription: "the samples overflow the model; it takes audio in the range -1...1")
        }
        hiddenState = newHiddenState
        cellState = newCellState
        context = Array(frame.suffix(Self.contextLength))
        return probability
    }

    private static func isFinite(_ state: MLMultiArray) -> Bool {
        state.withUnsafeBufferPointer(ofType: Float.self) { $0.allSatisfy(\.isFinite) }
    }

    private static func dataTypeName(_ dataType: MLMultiArrayDataType) -> String {
        switch dataType {
        case .float32: return "float32"
        case .float16: return "float16"
        case .double: return "double"
        case .int32: return "int32"
        default: return "rawValue \(dataType.rawValue)"
        }
    }

    private func checkInterface(path: String) throws {
        let inputs = ["audio_input": Self.inputLength, "hidden_state": Self.stateLength, "cell_state": Self.stateLength]
        let outputs = ["vad_output": 1, "new_hidden_state": Self.stateLength, "new_cell_state": Self.stateLength]
        let described = model.modelDescription
        for (expected, found) in [(inputs, described.inputDescriptionsByName), (outputs, described.outputDescriptionsByName)] {
            for (name, length) in expected.sorted(by: { $0.key < $1.key }) {
                guard let feature = found[name] else {
                    throw VADStreamError.unexpectedModel(path: path, reason: "it is missing \"\(name)\"")
                }
                guard let array = feature.multiArrayConstraint else {
                    throw VADStreamError.unexpectedModel(path: path, reason: "\"\(name)\" is not a multi-array")
                }
                guard array.dataType == .float32 else {
                    throw VADStreamError.unexpectedModel(
                        path: path,
                        reason: "\"\(name)\" has dataType \(Self.dataTypeName(array.dataType)) instead of float32"
                    )
                }
                let shape = array.shape.map(\.intValue)
                let elementCount = shape.reduce(1) { product, dimension in
                    let result = product.multipliedReportingOverflow(by: dimension)
                    return result.overflow ? 0 : result.partialValue
                }
                guard shape.allSatisfy({ $0 > 0 }), elementCount == length else {
                    throw VADStreamError.unexpectedModel(
                        path: path,
                        reason: "\"\(name)\" has shape \(shape) instead of \(length) float32 values"
                    )
                }
            }
        }
        for (name, feature) in described.inputDescriptionsByName.sorted(by: { $0.key < $1.key }) {
            if inputs[name] == nil, !feature.isOptional {
                throw VADStreamError.unexpectedModel(path: path, reason: "it requires an unexpected input \"\(name)\"")
            }
        }
    }
}

/// A compiled copy of a model package, removed when its last user goes away.
private final class TemporaryModel {
    let url: URL

    init(url: URL) {
        self.url = url
    }

    deinit {
        try? FileManager.default.removeItem(at: url)
    }
}
