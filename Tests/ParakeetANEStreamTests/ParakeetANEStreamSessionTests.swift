// ParakeetANEStreamSessionTests.swift
// ParakeetANEStreamTests
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// Real-model integration tests for `ParakeetANEStreamSession`. Nothing is
// mocked: tests run the real Parakeet Core ML ANE encoder and real Silero VAD
// v6.0.0 on speech synthesized at test time via `say`. Tests that require the
// gitignored local models skip cleanly when those models are absent.

import AVFoundation
import CoreML
import Foundation
import Metal
import MLX
import ObjectiveC.runtime
@testable import STTModule
import VADModule
import XCTest

final class ParakeetANEStreamSessionTests: XCTestCase {

    // MARK: - Model Discovery

    private static let vadModelURL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        .appendingPathComponent("YoozEngine/Resources/Models/silero-vad-unified-v6.0.0.mlpackage")

    private static func resolveParakeetModelDirectory() -> URL? {
        let env = ProcessInfo.processInfo.environment
        if let explicit = env["PARAKEET_MODEL_DIR"], !explicit.isEmpty {
            let url = URL(fileURLWithPath: explicit)
            if hasFullLocalModel(url) { return url }
        }
        let home = NSHomeDirectory()
        let hubRoots = [
            env["HF_HUB_CACHE"],
            "\(home)/.cache/huggingface/hub",
        ].compactMap { $0 }
        let repos = [
            "models--YoozLabs--parakeet-tdt-0.6b-v3",
            "models--mlx-community--parakeet-tdt-0.6b-v3",
        ]
        for root in hubRoots {
            for repo in repos {
                let snapshots = URL(fileURLWithPath: root)
                    .appendingPathComponent(repo)
                    .appendingPathComponent("snapshots")
                guard let revs = try? FileManager.default.contentsOfDirectory(atPath: snapshots.path) else {
                    continue
                }
                for rev in revs.sorted() {
                    let candidate = snapshots.appendingPathComponent(rev)
                    if hasFullLocalModel(candidate) { return candidate }
                }
            }
        }
        return nil
    }

    private static func hasFullLocalModel(_ dir: URL) -> Bool {
        let fm = FileManager.default
        let hasConfig = fm.fileExists(atPath: dir.appendingPathComponent("config.json").path)
        let hasWeights = fm.fileExists(atPath: dir.appendingPathComponent("model.safetensors").path)
        let hasEncoder = fm.fileExists(atPath: dir.appendingPathComponent(CoreMLParakeetEncoder.compiledModelFilename).path)
            || fm.fileExists(atPath: dir.appendingPathComponent(CoreMLParakeetEncoder.packageModelFilename).path)
        return hasConfig && hasWeights && hasEncoder
    }

    private func requireParakeetDir() throws -> URL {
        guard let dir = Self.resolveParakeetModelDirectory() else {
            throw XCTSkip("No local Parakeet + Core ML encoder directory found (set PARAKEET_MODEL_DIR or HF_HUB_CACHE)")
        }
        return dir
    }

    private func requireVADModelURL() throws -> URL {
        try XCTSkipUnless(
            FileManager.default.fileExists(atPath: Self.vadModelURL.path),
            "No Silero VAD model at \(Self.vadModelURL.path)"
        )
        return Self.vadModelURL
    }

    // MARK: - Audio Helpers

    private static func synthesize(_ text: String, voice: String = "Samantha") throws -> [Float] {
        let tempURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("parakeet-ane-test-\(UUID().uuidString).wav")
        defer { try? FileManager.default.removeItem(at: tempURL) }

        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/say")
        proc.arguments = [
            "-v", voice,
            "--file-format=WAVE",
            "--data-format=LEI16@16000",
            "-o", tempURL.path,
            text,
        ]
        try proc.run()
        proc.waitUntilExit()
        XCTAssertEqual(proc.terminationStatus, 0, "say failed")

        let file = try AVAudioFile(forReading: tempURL, commonFormat: .pcmFormatFloat32, interleaved: false)
        guard let buffer = AVAudioPCMBuffer(
            pcmFormat: file.processingFormat,
            frameCapacity: AVAudioFrameCount(file.length)
        ) else {
            XCTFail("could not allocate audio buffer")
            return []
        }
        try file.read(into: buffer)
        guard let channel = buffer.floatChannelData?[0] else { return [] }
        return Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
    }

    private static func randomPieces(of samples: [Float], seed: UInt64) -> [[Float]] {
        var state = seed == 0 ? 0x9E37_79B9_7F4A_7C15 : seed
        func nextInt(_ upper: Int) -> Int {
            state ^= state << 13
            state ^= state >> 7
            state ^= state << 17
            return Int(state % UInt64(upper))
        }
        var pieces: [[Float]] = []
        var offset = 0
        while offset < samples.count {
            let size = 160 + nextInt(12_000)
            let end = min(samples.count, offset + size)
            pieces.append(Array(samples[offset..<end]))
            offset = end
        }
        return pieces
    }

    private static func makeVADPauseDetector(modelURL: URL) async throws -> ParakeetSpeechPauseDetector {
        let vad = try await VADStreamSession(modelURL: modelURL)
        return ParakeetSpeechPauseDetector(
            process: { samples in
                try await vad.process(samples).map { event in
                    switch event {
                    case .speechStarted(let s): return .speechStarted(sample: s)
                    case .speechEnded(let s): return .speechEnded(sample: s)
                    }
                }
            },
            finish: {
                guard let event = try await vad.finish() else { return nil }
                switch event {
                case .speechStarted(let s): return .speechStarted(sample: s)
                case .speechEnded(let s): return .speechEnded(sample: s)
                }
            },
            reset: {
                await vad.reset()
            }
        )
    }

    // MARK: - In-Process Metal Probe

    private final class TestMetalProbe {
        static let shared = TestMetalProbe()
        private static let lock = NSLock()
        private static var installed = false
        private static var count = 0
        private static var orig1: IMP?
        private static var orig2: IMP?
        private static var orig3: IMP?
        private typealias Fn = @convention(c) (AnyObject, Selector) -> AnyObject?
        private typealias DescFn = @convention(c) (AnyObject, Selector, AnyObject) -> AnyObject?

        func selfTestAndReset() -> Bool {
            Self.lock.lock()
            if !Self.installed {
                guard let device = MTLCreateSystemDefaultDevice(),
                      let queue = device.makeCommandQueue() else {
                    Self.lock.unlock()
                    return false
                }
                let cls: AnyClass = type(of: queue)
                let sel1 = NSSelectorFromString("commandBuffer")
                let sel2 = NSSelectorFromString("commandBufferWithUnretainedReferences")
                let sel3 = NSSelectorFromString("commandBufferWithDescriptor:")
                guard let m1 = class_getInstanceMethod(cls, sel1),
                      let m2 = class_getInstanceMethod(cls, sel2),
                      let m3 = class_getInstanceMethod(cls, sel3) else {
                    Self.lock.unlock()
                    return false
                }
                Self.orig1 = method_getImplementation(m1)
                Self.orig2 = method_getImplementation(m2)
                Self.orig3 = method_getImplementation(m3)

                let blk1: @convention(block) (AnyObject) -> AnyObject? = { obj in
                    Self.lock.lock()
                    Self.count += 1
                    Self.lock.unlock()
                    let fn = unsafeBitCast(Self.orig1!, to: Fn.self)
                    return fn(obj, sel1)
                }
                let blk2: @convention(block) (AnyObject) -> AnyObject? = { obj in
                    Self.lock.lock()
                    Self.count += 1
                    Self.lock.unlock()
                    let fn = unsafeBitCast(Self.orig2!, to: Fn.self)
                    return fn(obj, sel2)
                }
                let blk3: @convention(block) (AnyObject, AnyObject) -> AnyObject? = { obj, desc in
                    Self.lock.lock()
                    Self.count += 1
                    Self.lock.unlock()
                    let fn = unsafeBitCast(Self.orig3!, to: DescFn.self)
                    return fn(obj, sel3, desc)
                }
                method_setImplementation(m1, imp_implementationWithBlock(blk1))
                method_setImplementation(m2, imp_implementationWithBlock(blk2))
                method_setImplementation(m3, imp_implementationWithBlock(blk3))
                Self.installed = true
            }
            Self.count = 0
            Self.lock.unlock()

            guard let device = MTLCreateSystemDefaultDevice(),
                  let queue = device.makeCommandQueue() else { return false }

            reset()
            _ = queue.makeCommandBuffer()
            let c1 = currentCount()

            reset()
            _ = queue.makeCommandBufferWithUnretainedReferences()
            let c2 = currentCount()

            reset()
            _ = queue.makeCommandBuffer(descriptor: MTLCommandBufferDescriptor())
            let c3 = currentCount()

            reset()
            return c1 >= 1 && c2 >= 1 && c3 >= 1
        }

        func reset() {
            Self.lock.lock()
            Self.count = 0
            Self.lock.unlock()
        }

        func currentCount() -> Int {
            Self.lock.lock()
            defer { Self.lock.unlock() }
            return Self.count
        }
    }

    // MARK: - Tests

    func testInvalidConfigurationValuesThrow() async {
        let dummyDir = FileManager.default.temporaryDirectory
        let badConfigs: [ParakeetANEStreamSession.Configuration] = [
            .init(hopSeconds: .nan),
            .init(hopSeconds: .infinity),
            .init(commitMarginSeconds: .nan),
            .init(maxWholeSegmentSeconds: .infinity),
            .init(overlapDisagreementSeconds: 0),
            .init(overlapDisagreementSeconds: .nan),
        ]
        for cfg in badConfigs {
            do {
                _ = try await ParakeetANEStreamSession(modelDirectory: dummyDir, configuration: cfg)
                XCTFail("Expected invalidConfiguration for \(cfg)")
            } catch let error as ParakeetANEStreamError {
                if case .invalidConfiguration = error {
                    // Expected
                } else {
                    XCTFail("Expected invalidConfiguration, got \(error)")
                }
            } catch {
                XCTFail("Unexpected error type: \(error)")
            }
        }
    }

    func testMissingModelDirectoryThrowsWithoutDownloading() async {
        let missing = FileManager.default.temporaryDirectory
            .appendingPathComponent("nonexistent-parakeet-\(UUID().uuidString)")
        do {
            _ = try await ParakeetANEStreamSession(modelDirectory: missing)
            XCTFail("Expected modelDirectoryNotFound")
        } catch let error as ParakeetANEStreamError {
            XCTAssertEqual(error, .modelDirectoryNotFound(path: missing.path))
        } catch {
            XCTFail("Unexpected error type: \(error)")
        }
    }

    func testMonotonicFinalTextAndZeroGPUZeroMLXDuringLiveWork() async throws {
        let modelDir = try requireParakeetDir()
        let session = try await ParakeetANEStreamSession(modelDirectory: modelDir)

        let text = "The morning train arrived on time despite the heavy rain along the coast. "
            + "Every module in the pipeline runs locally without touching the graphics processor."
        let samples = try Self.synthesize(text)

        XCTAssertTrue(TestMetalProbe.shared.selfTestAndReset(), "Metal probe self-test must pass")
        MLX.Memory.peakMemory = 0
        let mlxActiveBefore = MLX.Memory.activeMemory
        let mlxPeakBefore = MLX.Memory.peakMemory

        for seed in [UInt64(1), UInt64(42)] {
            await session.reset()
            var previousFinal = ""
            for piece in Self.randomPieces(of: samples, seed: seed) {
                let updates = try await session.process(piece)
                for update in updates {
                    XCTAssertEqual(update.encoderHardware, .appleNeuralEngine)
                    XCTAssertTrue(
                        update.finalText.hasPrefix(previousFinal),
                        "seed \(seed): finalText regressed from '\(previousFinal)' to '\(update.finalText)'"
                    )
                    previousFinal = update.finalText
                }
            }
            let terminal = try await session.finish()
            XCTAssertEqual(terminal.encoderHardware, .appleNeuralEngine)
            XCTAssertTrue(terminal.isStreamFinal)
            XCTAssertTrue(terminal.finalText.hasPrefix(previousFinal))
            XCTAssertTrue(terminal.draftText.isEmpty)
            XCTAssertFalse(terminal.finalText.isEmpty)
        }

        XCTAssertEqual(TestMetalProbe.shared.currentCount(), 0, "Live ANE session must create 0 Metal command buffers")
        XCTAssertEqual(MLX.Memory.activeMemory - mlxActiveBefore, 0, "Live ANE session must allocate 0 MLX active bytes")
        XCTAssertEqual(MLX.Memory.peakMemory - mlxPeakBefore, 0, "Live ANE session must allocate 0 MLX peak bytes")
    }

    func testVADPauseEndsSegmentAndRedecodesShortSegmentAsWhole() async throws {
        let modelDir = try requireParakeetDir()
        let vadURL = try requireVADModelURL()
        let pauseDetector = try await Self.makeVADPauseDetector(modelURL: vadURL)
        let session = try await ParakeetANEStreamSession(
            modelDirectory: modelDir,
            pauseDetector: pauseDetector
        )

        let s1 = try Self.synthesize("The library added three new reading rooms this spring.")
        let pause = [Float](repeating: 0, count: 16_000) // 1.0 s silence
        let s2 = try Self.synthesize("The lighthouse beam swept steadily over the dark water.")
        let combined = s1 + pause + s2 + [Float](repeating: 0, count: 8_000)

        var previousFinal = ""
        var segmentFinals = 0
        var offset = 0
        while offset < combined.count {
            let end = min(combined.count, offset + 4_000)
            let updates = try await session.process(Array(combined[offset..<end]))
            for update in updates {
                XCTAssertEqual(update.encoderHardware, .appleNeuralEngine)
                XCTAssertTrue(update.finalText.hasPrefix(previousFinal))
                previousFinal = update.finalText
                if update.isSegmentFinal { segmentFinals += 1 }
            }
            offset = end
        }
        let terminal = try await session.finish()
        XCTAssertTrue(terminal.finalText.hasPrefix(previousFinal))

        let metrics = await session.metrics
        XCTAssertGreaterThanOrEqual(segmentFinals, 1, "VAD pause should have closed at least one segment")
        XCTAssertGreaterThanOrEqual(metrics.wholeSegmentRedecodes, 1, "Short segment <= 15s should re-decode as whole on ANE")
        XCTAssertTrue(terminal.finalText.lowercased().contains("library"))
        XCTAssertTrue(terminal.finalText.lowercased().contains("lighthouse"))
    }

    func testCancelStopsWithinCurrentWindowAndGivesNoMoreText() async throws {
        let modelDir = try requireParakeetDir()
        let session = try await ParakeetANEStreamSession(modelDirectory: modelDir)
        let samples = try Self.synthesize("Careful calibration keeps the sensor readings accurate throughout the experiment.")

        _ = try await session.process(Array(samples.prefix(16_000)))
        await session.cancel()

        do {
            _ = try await session.process(Array(samples.suffix(16_000)))
            XCTFail("Expected cancelled error after cancel()")
        } catch let error as ParakeetANEStreamError {
            XCTAssertEqual(error, .cancelled)
        }

        do {
            _ = try await session.finish()
            XCTFail("Expected cancelled error on finish() after cancel()")
        } catch let error as ParakeetANEStreamError {
            XCTAssertEqual(error, .cancelled)
        }
    }

    func testConcurrentFeedingSkipsDueWindowsWithoutPilingUp() async throws {
        let modelDir = try requireParakeetDir()
        let session = try await ParakeetANEStreamSession(modelDirectory: modelDir)
        let samples = try Self.synthesize(
            "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen."
        )

        // Fire overlapping process calls concurrently faster than ANE window encode latency.
        try await withThrowingTaskGroup(of: Void.self) { group in
            for i in 0..<8 {
                let start = (i * 8_000) % max(1, samples.count - 8_000)
                let slice = Array(samples[start..<min(samples.count, start + 8_000)])
                group.addTask {
                    _ = try await session.process(slice)
                }
            }
            try await group.waitForAll()
        }
        let metrics = await session.metrics
        XCTAssertGreaterThan(metrics.skippedWindows, 0, "Expected busy concurrent feeding to skip due windows")
    }

    func testDamagedCopyOfRealModelThrowsAndNeverFallsBackToOtherHardware() async throws {
        let modelDir = try requireParakeetDir()
        let vadURL = try requireVADModelURL()

        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("parakeet-damaged-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let fm = FileManager.default
        try fm.createSymbolicLink(
            at: tempDir.appendingPathComponent("config.json"),
            withDestinationURL: modelDir.appendingPathComponent("config.json")
        )
        try fm.createSymbolicLink(
            at: tempDir.appendingPathComponent("model.safetensors"),
            withDestinationURL: modelDir.appendingPathComponent("model.safetensors")
        )

        // 1. Damaged copy of the real ParakeetEncoder.mlmodelc (or compiled .mlpackage):
        // must throw on load, never silently switch to MLX.
        let realCompiledURL = modelDir.appendingPathComponent(CoreMLParakeetEncoder.compiledModelFilename)
        let realPackageURL = modelDir.appendingPathComponent(CoreMLParakeetEncoder.packageModelFilename)
        let damagedEncoder = tempDir.appendingPathComponent(CoreMLParakeetEncoder.compiledModelFilename)
        if fm.fileExists(atPath: realCompiledURL.path) {
            try fm.copyItem(at: realCompiledURL, to: damagedEncoder)
        } else if fm.fileExists(atPath: realPackageURL.path) {
            let compiledCopy = try await MLModel.compileModel(at: realPackageURL)
            try fm.moveItem(at: compiledCopy, to: damagedEncoder)
        } else {
            XCTFail("Expected ParakeetEncoder.mlmodelc or ParakeetEncoder.mlpackage in \(modelDir.path)")
            return
        }
        // Remove any relative symlink carried over from a snapshot copy before writing corrupted payload.
        let coremlData = damagedEncoder.appendingPathComponent("coremldata.bin")
        let modelMil = damagedEncoder.appendingPathComponent("model.mil")
        try? fm.removeItem(at: coremlData)
        try? fm.removeItem(at: modelMil)
        try Data("corrupted-encoder-payload".utf8).write(to: coremlData)
        try Data("corrupted-mil-payload".utf8).write(to: modelMil)
        do {
            _ = try await ParakeetANEStreamSession(modelDirectory: tempDir)
            XCTFail("Damaged copy of real encoder must throw")
        } catch let error as ParakeetANEStreamError {
            if case .encoderLoadFailed = error {
                // Expected
            } else {
                XCTFail("Expected encoderLoadFailed, got \(error)")
            }
        }
        try fm.removeItem(at: damagedEncoder)

        // 2. Encoder error *during* an already-loaded session (real compiled Silero Core ML
        // model placed at ParakeetEncoder.mlmodelc with warmupOnInit: false): loads as a real
        // MLModel, then fails on first prediction during live audio with zero fallback text.
        let compiledSilero = try await MLModel.compileModel(at: vadURL)
        defer { try? fm.removeItem(at: compiledSilero) }
        let wrongEncoderURL = tempDir.appendingPathComponent(CoreMLParakeetEncoder.compiledModelFilename)
        try fm.copyItem(at: compiledSilero, to: wrongEncoderURL)

        let session = try await ParakeetANEStreamSession(
            modelDirectory: tempDir,
            configuration: .init(warmupOnInit: false)
        )
        let samples = try Self.synthesize("Testing encoder failure during a live session.")

        XCTAssertTrue(TestMetalProbe.shared.selfTestAndReset(), "Metal probe self-test must pass")
        MLX.Memory.peakMemory = 0
        let mlxPeakBefore = MLX.Memory.peakMemory
        do {
            _ = try await session.process(samples)
            XCTFail("Expected encoderFailed during live session")
        } catch let error as ParakeetANEStreamError {
            if case .encoderFailed = error {
                // Expected
            } else {
                XCTFail("Expected encoderFailed, got \(error)")
            }
        }
        XCTAssertEqual(TestMetalProbe.shared.currentCount(), 0, "Failed ANE session must create 0 Metal command buffers")
        XCTAssertEqual(MLX.Memory.peakMemory - mlxPeakBefore, 0, "Failed ANE session must not fall back to MLX")
    }

    func testLongUnbrokenSegmentOver15SecondsReconstructsFinalTextWithoutWholeRedecode() async throws {
        let modelDir = try requireParakeetDir()
        let session = try await ParakeetANEStreamSession(
            modelDirectory: modelDir,
            configuration: .init(),
            pauseDetector: nil
        )

        let text = [
            "The morning train arrived on time despite the heavy rain along the coast.",
            "Scientists measured a steady drop in temperature across the northern valley.",
            "She opened the window and listened to the distant sound of the harbor bells.",
            "Every module in the pipeline runs locally on the laptop without network access.",
            "A gentle breeze moved through the pine trees behind the small wooden cabin.",
        ].joined(separator: " ")
        let samples = try Self.synthesize(text)
        XCTAssertGreaterThan(Double(samples.count) / 16_000.0, 15.5, "Recording must exceed 15 s")

        var previousFinal = ""
        var allFinalizedWords: [ParakeetTimedWord] = []
        var offset = 0
        while offset < samples.count {
            let end = min(samples.count, offset + 8_000)
            let updates = try await session.process(Array(samples[offset..<end]))
            for update in updates {
                XCTAssertTrue(update.finalText.hasPrefix(previousFinal))
                previousFinal = update.finalText
                allFinalizedWords.append(contentsOf: update.newlyFinalizedWords)
            }
            offset = end
        }
        let terminal = try await session.finish()
        XCTAssertTrue(terminal.finalText.hasPrefix(previousFinal))
        allFinalizedWords.append(contentsOf: terminal.newlyFinalizedWords)

        let reconstructed = allFinalizedWords.map(\.text).joined(separator: " ")
        XCTAssertEqual(reconstructed, terminal.finalText, "newlyFinalizedWords must reconstruct finalText verbatim")
        let metrics = await session.metrics
        XCTAssertEqual(metrics.wholeSegmentRedecodes, 0, "Unbroken > 15 s segment must not whole-redecode")
        XCTAssertGreaterThan(metrics.windowsEncoded, 20)
    }

    func testInFlightCancelAndResetRaceDoesNotLeakStaleText() async throws {
        let modelDir = try requireParakeetDir()
        let session = try await ParakeetANEStreamSession(modelDirectory: modelDir)
        let longSamples = try Self.synthesize(
            "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen."
        )

        // Race 1: cancel() while process() is in flight.
        let cancelTask = Task {
            try? await session.process(longSamples)
        }
        try await Task.sleep(for: .milliseconds(15))
        await session.cancel()
        _ = await cancelTask.value

        do {
            _ = try await session.finish()
            XCTFail("Expected cancelled error after in-flight cancel()")
        } catch let error as ParakeetANEStreamError {
            XCTAssertEqual(error, .cancelled)
        }

        // Race 2: reset() while process() is in flight must not leak stale words into the fresh stream.
        await session.reset()
        let staleTask = Task {
            try? await session.process(longSamples)
        }
        try await Task.sleep(for: .milliseconds(15))
        await session.reset()
        _ = await staleTask.value

        let freshSamples = try Self.synthesize("Clear morning sky.")
        _ = try await session.process(freshSamples)
        let freshTerminal = try await session.finish()
        XCTAssertTrue(freshTerminal.finalText.lowercased().contains("morning"))
        XCTAssertFalse(freshTerminal.finalText.lowercased().contains("fifteen"))
    }

    func testFinishRacingMultiHopProcessThenResetDoesNotDeadlock() async throws {
        let modelDir = try requireParakeetDir()
        let session = try await ParakeetANEStreamSession(modelDirectory: modelDir)
        let multiHopSamples = try Self.synthesize(
            "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen."
        )

        // Race finish() against a multi-hop process() so process() throws .finished while holding
        // the ingest lock; verify the lock is released and reset() + fresh process()/finish() complete.
        let processTask = Task {
            try? await session.process(multiHopSamples)
        }
        try await Task.sleep(for: .milliseconds(5))
        _ = try? await session.finish()
        _ = await processTask.value

        await session.reset()
        let freshSamples = try Self.synthesize("Fresh stream after race.")
        _ = try await session.process(freshSamples)
        let terminal = try await session.finish()
        XCTAssertTrue(terminal.isStreamFinal)
        XCTAssertTrue(terminal.finalText.lowercased().contains("fresh"))
    }
}
