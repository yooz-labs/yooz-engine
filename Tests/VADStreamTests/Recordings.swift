// Recordings.swift
// VADStreamTests
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// Speech for the tests, written by macOS `say` to a temporary file and never
// played. The recordings are made on the machine that runs the tests, so the
// repository carries no audio.

import AVFoundation
import XCTest

/// Audio with known places of speech.
struct Scene {
    private(set) var samples: [Float] = []
    /// From the first to the last audible sample of every sentence.
    private(set) var speech: [Range<Int>] = []

    func adding(silence count: Int) -> Scene {
        var scene = self
        scene.samples += [Float](repeating: 0, count: count)
        return scene
    }

    func adding(_ recording: [Float]) throws -> Scene {
        let first = try XCTUnwrap(recording.firstIndex { abs($0) > 0.01 })
        let last = try XCTUnwrap(recording.lastIndex { abs($0) > 0.01 })
        var scene = self
        scene.speech.append(samples.count + first..<samples.count + last + 1)
        scene.samples += recording
        return scene
    }
}

enum Recordings {
    static let lighthouse = Result { try say("The lighthouse keeper walked along the harbor wall") }
    static let bakery = Result { try say("Seven bakers carried warm bread across the market") }

    /// Two sentences with a second of silence between them.
    static func twoSentences() throws -> Scene {
        try Scene()
            .adding(silence: 8_000)
            .adding(lighthouse.get())
            .adding(silence: 16_000)
            .adding(bakery.get())
            .adding(silence: 11_111)
    }

    /// One sentence, at another place in the stream.
    static func oneSentence() throws -> Scene {
        try Scene()
            .adding(silence: 20_000)
            .adding(bakery.get())
            .adding(silence: 14_000)
    }

    private struct SayFailed: Error {
        let status: Int32
    }

    private static func say(_ text: String) throws -> [Float] {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("vad-stream-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: file) }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/say")
        process.arguments = ["-v", "Samantha", "-o", file.path, "--data-format=LEF32@16000", text]
        try process.run()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { throw SayFailed(status: process.terminationStatus) }

        let audio = try AVAudioFile(forReading: file, commonFormat: .pcmFormatFloat32, interleaved: false)
        XCTAssertEqual(audio.fileFormat.sampleRate, 16_000)
        XCTAssertEqual(audio.fileFormat.channelCount, 1)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(
            pcmFormat: audio.processingFormat,
            frameCapacity: AVAudioFrameCount(audio.length)
        ))
        try audio.read(into: buffer)
        let channel = try XCTUnwrap(buffer.floatChannelData)[0]
        return Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
    }
}

/// SplitMix64, so that a failing run can be repeated.
struct SeededGenerator: RandomNumberGenerator {
    private var state: UInt64

    init(seed: UInt64) {
        state = seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var value = state
        value = (value ^ (value >> 30)) &* 0xBF58_476D_1CE4_E5B9
        value = (value ^ (value >> 27)) &* 0x94D0_49BB_1331_11EB
        return value ^ (value >> 31)
    }
}

extension Array where Element == Float {
    /// The samples cut into pieces of one length; the last one may be shorter.
    func pieces(of length: Int) -> [[Float]] {
        stride(from: 0, to: count, by: length).map { Array(self[$0..<Swift.min($0 + length, count)]) }
    }

    /// The samples cut into pieces of random length, empty ones included.
    func randomPieces(seed: UInt64) -> [[Float]] {
        var generator = SeededGenerator(seed: seed)
        var pieces: [[Float]] = []
        var position = 0
        while position < count {
            let end = Swift.min(position + Int.random(in: 0...3_000, using: &generator), count)
            pieces.append(Array(self[position..<end]))
            position = end
        }
        return pieces
    }
}
