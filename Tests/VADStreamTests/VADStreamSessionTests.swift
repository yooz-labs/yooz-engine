// VADStreamSessionTests.swift
// VADStreamTests
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// These tests run the real Silero VAD model on real recordings; nothing is
// mocked. Git does not track the model, so the tests that need it are skipped
// on a checkout without it. No test checks a time.

import CoreML
@testable import VADModule
import XCTest

final class VADStreamSessionTests: XCTestCase {

    private static let modelURL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("YoozEngine/Resources/Models/silero-vad-unified-v6.0.0.mlpackage")

    private func modelURL() throws -> URL {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: Self.modelURL.path),
            "no model at \(Self.modelURL.path)"
        )
        return Self.modelURL
    }

    private func makeSession(
        _ configuration: VADStreamSession.Configuration = .init()
    ) async throws -> VADStreamSession {
        try await VADStreamSession(modelURL: modelURL(), configuration: configuration)
    }

    private func events(of pieces: [[Float]], in session: VADStreamSession) async throws -> [VADStreamEvent] {
        var events: [VADStreamEvent] = []
        for piece in pieces {
            events += try await session.process(piece)
        }
        if let last = try await session.finish() {
            events.append(last)
        }
        return events
    }

    // MARK: - Pieces

    func testEventsMarkTheSentences() async throws {
        let scene = try Recordings.twoSentences()
        let found = try await events(of: [scene.samples], in: makeSession())

        XCTAssertEqual(found.count, 4, "\(found)")
        let quarterSecond = 4_000
        for (index, sentence) in scene.speech.enumerated() where found.count == 4 {
            guard case .speechStarted(let start) = found[2 * index],
                  case .speechEnded(let end) = found[2 * index + 1] else {
                return XCTFail("starts and ends do not alternate: \(found)")
            }
            XCTAssertLessThan(abs(start - sentence.lowerBound), quarterSecond, "sentence \(index)")
            XCTAssertLessThan(abs(end - sentence.upperBound), quarterSecond, "sentence \(index)")
            XCTAssertEqual(start % VADStreamSession.frameLength, 0)
            XCTAssertEqual(end % VADStreamSession.frameLength, 0)
        }
    }

    func testEveryPieceLengthGivesTheSameEvents() async throws {
        let samples = try Recordings.twoSentences().samples
        let session = try await makeSession()
        let expected = try await events(of: [samples], in: session)
        XCTAssertEqual(expected.count, 4, "\(expected)")

        for length in [1, 160, 512, 1_000, 16_000] {
            await session.reset()
            let found = try await events(of: samples.pieces(of: length), in: session)
            XCTAssertEqual(found, expected, "pieces of \(length)")
        }
        for seed in UInt64(1)...5 {
            await session.reset()
            let found = try await events(of: samples.randomPieces(seed: seed), in: session)
            XCTAssertEqual(found, expected, "random pieces with seed \(seed)")
        }
    }

    func testSpeechAcrossPiecesStartsAndEndsOnce() async throws {
        let scene = try Recordings.oneSentence()
        let sentence = scene.speech[0]
        let session = try await makeSession()
        // Every cut lies inside the sentence, and most of them inside a frame.
        for tenth in 3...8 {
            let cut = sentence.lowerBound + sentence.count * tenth / 10
            await session.reset()
            let first = try await session.process(Array(scene.samples[..<cut]))
            let second = try await session.process(Array(scene.samples[cut...]))
            let last = try await session.finish()

            guard first.count == 1, case .speechStarted = first[0] else {
                return XCTFail("cut at \(cut): first piece gave \(first)")
            }
            guard second.count == 1, case .speechEnded = second[0] else {
                return XCTFail("cut at \(cut): second piece gave \(second)")
            }
            XCTAssertNil(last)
        }
    }

    func testFiveMinutesKeepLessThanOneFrame() async throws {
        let samples = try Recordings.twoSentences().samples
        let session = try await makeSession()
        let fiveMinutes = 5 * 60 * VADStreamSession.sampleRate
        let limit = VADStreamSession.frameLength + SileroModel.contextLength
        var generator = SeededGenerator(seed: 7)
        var given = 0
        var starts = 0
        while given < fiveMinutes {
            for piece in samples.randomPieces(seed: generator.next()) {
                let events = try await session.process(piece)
                starts += events.filter { if case .speechStarted = $0 { true } else { false } }.count
                given += piece.count
                let kept = await session.keptSampleCount
                XCTAssertLessThan(kept, limit)
                XCTAssertEqual(kept - SileroModel.contextLength, given % VADStreamSession.frameLength)
            }
        }
        XCTAssertGreaterThan(starts, 2 * (fiveMinutes / samples.count) - 2)
    }

    // MARK: - Two sessions

    func testInterleavedSessionsDoNotTouchEachOther() async throws {
        let first = try Recordings.twoSentences().samples.pieces(of: 700)
        let second = try Recordings.oneSentence().samples.pieces(of: 700)
        let expectedFirst = try await events(of: first, in: makeSession())
        let expectedSecond = try await events(of: second, in: makeSession())
        XCTAssertNotEqual(expectedFirst, expectedSecond)

        let sessions = try await [makeSession(), makeSession()]
        var found: [[VADStreamEvent]] = [[], []]
        for index in 0..<max(first.count, second.count) {
            for (number, pieces) in [first, second].enumerated() where index < pieces.count {
                found[number] += try await sessions[number].process(pieces[index])
            }
        }
        for number in 0..<2 {
            if let last = try await sessions[number].finish() { found[number].append(last) }
        }
        XCTAssertEqual(found, [expectedFirst, expectedSecond])

        // The same again, both at the same time.
        for session in sessions { await session.reset() }
        async let one = events(of: first, in: sessions[0])
        async let two = events(of: second, in: sessions[1])
        let together = try await [one, two]
        XCTAssertEqual(together, [expectedFirst, expectedSecond])
    }

    func testInterleavedModelsDoNotTouchEachOther() async throws {
        // Events can survive a small disturbance of the state; probabilities cannot.
        let models = try await [SileroModel(url: modelURL()), SileroModel(url: modelURL())]
        let frames = try [Recordings.lighthouse.get(), Recordings.bakery.get()].map { recording in
            recording.pieces(of: VADStreamSession.frameLength).filter { $0.count == VADStreamSession.frameLength }
        }
        var expected: [[Float]] = []
        for (model, frames) in zip(models, frames) {
            try expected.append(frames.map { try model.probability(of: $0) })
            model.reset()
        }
        var found: [[Float]] = [[], []]
        for index in 0..<max(frames[0].count, frames[1].count) {
            for number in 0..<2 where index < frames[number].count {
                try found[number].append(models[number].probability(of: frames[number][index]))
            }
        }
        XCTAssertEqual(found, expected)
    }

    // MARK: - Reset and finish

    func testModelStartsAgainAfterReset() async throws {
        let model = try await SileroModel(url: modelURL())
        let speech = try Recordings.lighthouse.get().pieces(of: VADStreamSession.frameLength).dropLast()
        let fresh = try speech.map { try model.probability(of: $0) }
        let goingOn = try speech.map { try model.probability(of: $0) }
        XCTAssertNotEqual(goingOn, fresh, "the state must matter, or this test shows nothing")
        // Leave loud speech in the context and the state.
        for frame in speech.prefix(speech.count / 2) { _ = try model.probability(of: frame) }
        model.reset()
        let again = try speech.map { try model.probability(of: $0) }
        XCTAssertEqual(again, fresh)
    }

    func testProbabilitiesMatchAPlainRunOfTheModel() async throws {
        let recording = try Recordings.lighthouse.get()
        let model = try await SileroModel(url: modelURL())
        let found = try recording.pieces(of: 512).filter { $0.count == 512 }.map { try model.probability(of: $0) }

        // The same model without any code of the session: every call takes the
        // state of the call before, and the frame with the 64 samples before it.
        let compiled = try temporaryFolder().appendingPathComponent("vad.mlmodelc")
        try await FileManager.default.moveItem(at: MLModel.compileModel(at: modelURL()), to: compiled)
        let settings = MLModelConfiguration()
        settings.computeUnits = .cpuAndNeuralEngine
        let plain = try await MLModel.load(contentsOf: compiled, configuration: settings)
        let padded = [Float](repeating: 0, count: 64) + recording
        var hidden = MLShapedArray<Float>(repeating: 0, shape: [1, 128])
        var cell = hidden
        var expected: [Float] = []
        for start in stride(from: 0, through: padded.count - 576, by: 512) {
            let window = MLShapedArray<Float>(scalars: padded[start..<start + 576], shape: [1, 576])
            let output = try await plain.prediction(from: MLDictionaryFeatureProvider(dictionary: [
                "audio_input": MLMultiArray(window),
                "hidden_state": MLMultiArray(hidden),
                "cell_state": MLMultiArray(cell),
            ]))
            hidden = try MLShapedArray(XCTUnwrap(output.featureValue(for: "new_hidden_state")?.multiArrayValue))
            cell = try MLShapedArray(XCTUnwrap(output.featureValue(for: "new_cell_state")?.multiArrayValue))
            try expected.append(XCTUnwrap(output.featureValue(for: "vad_output")?.multiArrayValue)[0].floatValue)
        }
        XCTAssertEqual(found, expected)
        XCTAssertGreaterThan(expected.max() ?? 0, 0.9, "the recording must contain clear speech")
    }

    func testResetStartsANewStream() async throws {
        let scene = try Recordings.twoSentences()
        let session = try await makeSession()
        let expected = try await events(of: [scene.samples], in: session)

        // Stop in the middle of speech and in the middle of a frame.
        await session.reset()
        let middle = (scene.speech[0].lowerBound + scene.speech[0].count / 2) / 512 * 512 + 100
        let opened = try await session.process(Array(scene.samples[..<middle]))
        XCTAssertEqual(opened.count, 1)
        await session.reset()
        let kept = await session.keptSampleCount
        XCTAssertEqual(kept, SileroModel.contextLength)

        let found = try await events(of: [scene.samples], in: session)
        XCTAssertEqual(found, expected)
    }

    func testResetForgetsTheSpeechBefore() async throws {
        let speech = try Recordings.lighthouse.get()
        let frames = speech.pieces(of: 512).filter { $0.count == 512 }

        // Find the frame that a used model judges most differently from a fresh
        // one. A threshold between the two answers gives other events if the
        // session keeps the model state.
        let model = try await SileroModel(url: modelURL())
        let fresh = try frames.map { try model.probability(of: $0) }
        let used = try frames.map { try model.probability(of: $0) }
        let (low, high) = try XCTUnwrap(zip(fresh, used).map { (min($0, $1), max($0, $1)) }
            .max { $0.1 - $0.0 < $1.1 - $1.0 })
        XCTAssertGreaterThan(high - low, 0.01, "the difference is too small for this test")

        let session = try await makeSession(.init(threshold: (low + high) / 2, startFrames: 1, endFrames: 1))
        let expected = try await events(of: [speech], in: session)
        await session.reset()
        let found = try await events(of: [speech], in: session)
        XCTAssertEqual(found, expected)
    }

    func testFinishClosesOpenSpeech() async throws {
        let scene = try Recordings.oneSentence()
        let middle = scene.speech[0].lowerBound + scene.speech[0].count / 2
        let session = try await makeSession()
        let opened = try await session.process(Array(scene.samples[..<middle]))
        XCTAssertEqual(opened.count, 1)
        let last = try await session.finish()
        XCTAssertEqual(last, .speechEnded(sample: middle / 512 * 512))
    }

    func testFinishEndsTheStream() async throws {
        let session = try await makeSession()
        let silence = [Float](repeating: 0, count: 5_000)
        _ = try await session.process(silence)
        let last = try await session.finish()
        XCTAssertNil(last)

        await assertThrows(VADStreamError.finished) { _ = try await session.process(silence) }
        await assertThrows(VADStreamError.finished) { _ = try await session.finish() }
        await session.reset()
        let found = try await session.process(silence)
        XCTAssertEqual(found, [])
    }

    // MARK: - No other method

    func testLoudNoiseIsNotSpeech() async throws {
        // A measurement of the energy would call this speech.
        var generator = SeededGenerator(seed: 3)
        let noise = (0..<48_000).map { _ in Float.random(in: -0.2...0.2, using: &generator) }
        let found = try await events(of: [noise], in: makeSession())
        XCTAssertEqual(found, [])
    }

    func testSamplesThatOverflowTheModelThrow() async throws {
        let scene = try Recordings.twoSentences()
        let session = try await makeSession()
        let expected = try await events(of: [scene.samples], in: session)
        let silence = [Float](repeating: 0, count: 1_024)

        // Not a number, infinity, and samples that were never scaled to -1...1.
        for bad: Float in [.nan, .infinity, 32_767] {
            await session.reset()
            _ = try await session.process(silence)
            var failure: VADStreamError?
            do {
                let found = try await session.process([Float](repeating: bad, count: 700))
                XCTFail("\(bad) gave \(found)")
            } catch let error as VADStreamError {
                failure = error
            }
            guard case .frameFailed(sample: 1_024, _)? = failure, let failure else {
                return XCTFail("\(bad) gave \(String(describing: failure))")
            }
            // Good samples do not bring the session back; only reset does.
            await assertThrows(failure) { _ = try await session.process(scene.samples) }
            await assertThrows(failure) { _ = try await session.finish() }
        }
        await session.reset()
        let found = try await events(of: [scene.samples], in: session)
        XCTAssertEqual(found, expected)
    }

    // MARK: - Loading

    func testCompiledModelGivesTheSameEvents() async throws {
        let samples = try Recordings.oneSentence().samples
        let expected = try await events(of: [samples], in: makeSession())

        let folder = try temporaryFolder()
        let compiled = folder.appendingPathComponent("vad.mlmodelc")
        try await FileManager.default.moveItem(at: MLModel.compileModel(at: modelURL()), to: compiled)
        var session: VADStreamSession? = try await VADStreamSession(modelURL: compiled)
        let copy = await session?.temporaryModelURL
        XCTAssertNil(copy)
        let found = try await events(of: [samples], in: XCTUnwrap(session))
        XCTAssertEqual(found, expected)
        session = nil
        XCTAssertTrue(FileManager.default.fileExists(atPath: compiled.path), "the file of the caller must stay")
    }

    func testTemporaryCopyGoesAwayWithTheSession() async throws {
        var session: VADStreamSession? = try await makeSession()
        let copy = await session?.temporaryModelURL
        let path = try XCTUnwrap(copy).path
        XCTAssertTrue(FileManager.default.fileExists(atPath: path))
        session = nil
        XCTAssertFalse(FileManager.default.fileExists(atPath: path))
    }

    func testMissingModelThrows() async throws {
        let url = try temporaryFolder().appendingPathComponent("missing.mlpackage")
        await assertThrows(VADStreamError.modelNotFound(path: url.path)) {
            _ = try await VADStreamSession(modelURL: url)
        }
    }

    func testDamagedModelThrows() async throws {
        let files = ["Data/com.apple.CoreML/model.mlmodel", "Data/com.apple.CoreML/weights/weight.bin", "Manifest.json"]
        for (file, share) in files.flatMap({ [($0, 0.5), ($0, 0)] }) {
            let name = "\(share) of \(file)"
            let copy = try copyOfModel()
            let target = copy.appendingPathComponent(file)
            let data = try Data(contentsOf: target)
            try data.prefix(Int(Double(data.count) * share)).write(to: target)
            do {
                _ = try await VADStreamSession(modelURL: copy)
                XCTFail("\(name): the model loaded")
            } catch VADStreamError.modelNotLoadable(let path, let reason) {
                XCTAssertEqual(path, copy.path, name)
                XCTAssertFalse(reason.isEmpty, name)
            }
        }
    }

    func testAnotherModelThrows() async throws {
        // The real model with one input renamed is a sound Core ML model that
        // the session cannot use.
        let copy = try copyOfModel()
        let file = copy.appendingPathComponent("Data/com.apple.CoreML/model.mlmodel")
        var data = try Data(contentsOf: file)
        let old = Data("audio_input".utf8)
        while let range = data.range(of: old) {
            data.replaceSubrange(range, with: Data("other_input".utf8))
        }
        try data.write(to: file)
        do {
            _ = try await VADStreamSession(modelURL: copy)
            XCTFail("the model was accepted")
        } catch VADStreamError.unexpectedModel(_, let reason) {
            XCTAssertTrue(reason.contains("audio_input"), reason)
        }
    }

    // MARK: - Smoothing

    func testSmoothingCountsFramesInARow() {
        // Defaults: 2 speech frames start, 8 silent frames end.
        let short = "0100101000"
        XCTAssertEqual(changes(short), [:], "single frames are not speech")
        XCTAssertEqual(changes("0011"), [3: .started(frame: 2)])
        XCTAssertEqual(changes("11"), [1: .started(frame: 0)])
        XCTAssertEqual(changes("011" + "0000000" + "1"), [2: .started(frame: 1)], "seven silent frames are a pause")
        XCTAssertEqual(
            changes("011" + "0000000" + "1" + "00000000" + "0011"),
            [2: .started(frame: 1), 18: .ended(frame: 11), 22: .started(frame: 21)]
        )
        XCTAssertEqual(
            changes("0111" + "000", .init(startFrames: 3, endFrames: 2)),
            [3: .started(frame: 1), 5: .ended(frame: 4)]
        )
    }

    func testSessionUsesItsConfiguration() async throws {
        let samples = try Recordings.twoSentences().samples
        // The pause of a second is shorter than 60 frames, so it does not end speech.
        let patient = try await events(of: [samples], in: makeSession(.init(endFrames: 60)))
        XCTAssertEqual(patient.count, 2, "\(patient)")
        // No sentence has this many speech frames in a row.
        let deaf = try await events(of: [samples], in: makeSession(.init(startFrames: 1_000)))
        XCTAssertEqual(deaf, [])
        // Silence has a probability above 0, so with this threshold it is speech.
        let silence = [Float](repeating: 0, count: 5_120)
        let eager = try await events(of: [silence], in: makeSession(.init(threshold: 0)))
        XCTAssertEqual(eager, [.speechStarted(sample: 0), .speechEnded(sample: 5_120)])
    }

    func testUnusableConfigurationThrows() async throws {
        let url = try temporaryFolder().appendingPathComponent("unused.mlpackage")
        for configuration: VADStreamSession.Configuration in [
            .init(threshold: -0.1), .init(threshold: 1), .init(threshold: .nan),
            .init(startFrames: 0), .init(endFrames: 0),
        ] {
            do {
                _ = try await VADStreamSession(modelURL: url, configuration: configuration)
                XCTFail("\(configuration) was accepted")
            } catch VADStreamError.invalidConfiguration(let reason) {
                XCTAssertFalse(reason.isEmpty)
            }
        }
    }

    // MARK: - Helpers

    /// Runs the smoother over frames written as 0 and 1; keys are the frames
    /// at which a change was reported.
    private func changes(
        _ frames: String,
        _ configuration: VADStreamSession.Configuration = .init()
    ) -> [Int: SpeechSmoother.Change] {
        var smoother = SpeechSmoother(configuration: configuration)
        var changes: [Int: SpeechSmoother.Change] = [:]
        for (index, frame) in frames.enumerated() {
            changes[index] = smoother.update(isSpeechFrame: frame == "1", frame: index)
        }
        return changes
    }

    private func assertThrows(
        _ expected: VADStreamError,
        line: UInt = #line,
        _ body: () async throws -> Void
    ) async {
        do {
            try await body()
            XCTFail("nothing was thrown", line: line)
        } catch {
            XCTAssertEqual(error as? VADStreamError, expected, line: line)
        }
    }

    private func temporaryFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("vad-stream-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: folder) }
        return folder
    }

    private func copyOfModel() throws -> URL {
        let copy = try temporaryFolder().appendingPathComponent("vad.mlpackage")
        try FileManager.default.copyItem(at: modelURL(), to: copy)
        return copy
    }
}
