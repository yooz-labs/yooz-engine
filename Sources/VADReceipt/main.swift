// main.swift
// vad-receipt
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// Measures `VADStreamSession` on a recording and writes the result as JSON:
// time per frame, where Core ML plans to run each operation, and how busy the
// machine was. Nothing is played and no microphone is used.
//
//   vad-receipt --model <model.mlpackage> --audio <16 kHz mono file> --out <file.json> [--frames 1000]

import AVFoundation
import CoreML
import Foundation
import VADModule

struct Receipt: Encodable {
    struct Machine: Encodable {
        let model: String
        let chip: String
        let cores: Int
        let memoryBytes: UInt64
        let system: String
    }

    struct Milliseconds: Encodable {
        let p50: Double
        let p99: Double
        let max: Double
    }

    struct Plan: Encodable {
        struct Operation: Encodable {
            let name: String
            let device: String
            let supportedDevices: [String]
            let costShare: Double?
        }

        let computeUnits: String
        let operationsPerDevice: [String: Int]
        let costSharePerDevice: [String: Double]
        let operations: [Operation]
    }

    let date: String
    let engineBuild: String
    let machine: Machine
    /// Load averages over 1, 5, and 15 minutes.
    let loadAtStart: [Double]
    let loadAtEnd: [Double]
    /// Whether the 1-minute load was below the core count at the start and at the end.
    let quietMachine: Bool
    let thermalStateAtEnd: Int
    let voiceModel: String
    let modelLoadMilliseconds: Double
    let audioSeconds: Double
    let frames: Int
    /// Wall time of one call of `process` with one frame.
    let frameMilliseconds: Milliseconds
    /// Processor time of the whole process over the frames, divided by their
    /// number. A busy machine changes this much less than the wall time.
    let processorMillisecondsPerFrame: Double
    let events: Int
    let computePlan: Plan
}

struct UsageError: LocalizedError {
    let errorDescription: String?
}

func argument(_ name: String) throws -> String? {
    guard let index = CommandLine.arguments.firstIndex(of: name) else { return nil }
    guard index + 1 < CommandLine.arguments.count else {
        throw UsageError(errorDescription: "\(name) requires a value")
    }
    return CommandLine.arguments[index + 1]
}

func requiredURL(_ name: String) throws -> URL {
    guard let path = try argument(name) else { throw UsageError(errorDescription: "\(name) is missing") }
    return URL(fileURLWithPath: path)
}

func systemString(_ name: String) -> String {
    var size = 0
    guard sysctlbyname(name, nil, &size, nil, 0) == 0, size > 0 else { return "unknown" }
    var bytes = [CChar](repeating: 0, count: size)
    guard sysctlbyname(name, &bytes, &size, nil, 0) == 0 else { return "unknown" }
    return String(cString: bytes)
}

func loadAverages() -> [Double] {
    var values = [Double](repeating: 0, count: 3)
    getloadavg(&values, 3)
    return values
}

func readAudio(_ url: URL) throws -> [Float] {
    let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
    guard file.fileFormat.sampleRate == Double(VADStreamSession.sampleRate),
          file.fileFormat.channelCount == 1 else {
        throw UsageError(errorDescription: "the audio must be mono at 16 kHz")
    }
    guard file.length >= Int64(VADStreamSession.frameLength) else {
        throw UsageError(errorDescription: "the audio is shorter than one frame")
    }
    guard file.length <= Int64(AVAudioFrameCount.max) else {
        throw UsageError(errorDescription: "the audio is too long to read into memory")
    }
    guard let buffer = AVAudioPCMBuffer(
        pcmFormat: file.processingFormat,
        frameCapacity: AVAudioFrameCount(file.length)
    ) else {
        throw UsageError(errorDescription: "could not allocate audio buffer")
    }
    try file.read(into: buffer)
    guard let channel = buffer.floatChannelData?[0], buffer.frameLength >= VADStreamSession.frameLength else {
        throw UsageError(errorDescription: "the audio is shorter than one frame")
    }
    return Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
}

/// Nearest-rank percentile of sorted values.
func percentile(_ share: Double, of sorted: [Double]) -> Double {
    sorted[max(0, Int((share * Double(sorted.count)).rounded(.up)) - 1)]
}

@available(macOS 14.4, *)
func computePlan(of modelURL: URL) async throws -> Receipt.Plan {
    let compiled: URL
    let temporaryCompiled: URL?
    if modelURL.pathExtension == "mlmodelc" {
        compiled = modelURL
        temporaryCompiled = nil
    } else {
        compiled = try await MLModel.compileModel(at: modelURL)
        temporaryCompiled = compiled
    }
    defer {
        if let temporaryCompiled {
            try? FileManager.default.removeItem(at: temporaryCompiled)
        }
    }
    let configuration = MLModelConfiguration()
    configuration.computeUnits = .cpuAndNeuralEngine
    let plan = try await MLComputePlan.load(contentsOf: compiled, configuration: configuration)
    guard case .program(let program) = plan.modelStructure, let main = program.functions["main"] else {
        throw UsageError(errorDescription: "the model is not an ML program")
    }

    func name(_ device: MLComputeDevice) -> String {
        switch device {
        case .cpu: "cpu"
        case .gpu: "gpu"
        case .neuralEngine: "neuralEngine"
        @unknown default: "unknown"
        }
    }

    var operations: [Receipt.Plan.Operation] = []
    var counts = ["cpu": 0, "gpu": 0, "neuralEngine": 0]
    var costs = ["cpu": 0.0, "gpu": 0.0, "neuralEngine": 0.0]
    // Constants run nowhere, so they have no device and are left out.
    for operation in main.block.operations {
        guard let usage = plan.deviceUsage(for: operation) else { continue }
        let device = name(usage.preferred)
        let cost = plan.estimatedCost(of: operation)?.weight
        operations.append(.init(
            name: operation.operatorName,
            device: device,
            supportedDevices: usage.supported.map(name).sorted(),
            costShare: cost
        ))
        counts[device, default: 0] += 1
        costs[device, default: 0] += cost ?? 0
    }
    return .init(
        computeUnits: "cpuAndNeuralEngine",
        operationsPerDevice: counts,
        costSharePerDevice: costs,
        operations: operations
    )
}

@available(macOS 14.4, *)
func measure() async throws {
    let modelURL = try requiredURL("--model")
    let outputURL = try requiredURL("--out")
    let audio = try readAudio(requiredURL("--audio"))
    let framesArgument = try argument("--frames")
    guard let frameCount = Int(framesArgument ?? "1000"), frameCount > 0 else {
        throw UsageError(errorDescription: "--frames must be a positive number")
    }
    let plan = try await computePlan(of: modelURL)
    let clock = ContinuousClock()
    func milliseconds(_ duration: Duration) -> Double { duration / .milliseconds(1) }

    let loadAtStart = loadAverages()
    let loadStart = clock.now
    let session = try await VADStreamSession(modelURL: modelURL)
    let modelLoad = clock.now - loadStart

    // The recording repeats until there are enough frames. Every frame counts,
    // the first one included.
    let length = VADStreamSession.frameLength
    var times: [Double] = []
    times.reserveCapacity(frameCount)
    var events = 0
    var processorTime: UInt64 = 0
    for index in 0..<frameCount {
        let frame = (0..<length).map { audio[(index * length + $0) % audio.count] }
        let cpuStart = clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID)
        let start = clock.now
        let frameEvents = try await session.process(frame)
        let elapsed = clock.now - start
        processorTime += clock_gettime_nsec_np(CLOCK_PROCESS_CPUTIME_ID) - cpuStart
        events += frameEvents.count
        times.append(milliseconds(elapsed))
    }
    if try await session.finish() != nil { events += 1 }
    let loadAtEnd = loadAverages()
    times.sort()

    let process = ProcessInfo.processInfo
    #if DEBUG
    let build = "debug"
    #else
    let build = "release"
    #endif
    let receipt = Receipt(
        date: Date().ISO8601Format(),
        engineBuild: build,
        machine: .init(
            model: systemString("hw.model"),
            chip: systemString("machdep.cpu.brand_string"),
            cores: process.processorCount,
            memoryBytes: process.physicalMemory,
            system: process.operatingSystemVersionString
        ),
        loadAtStart: loadAtStart,
        loadAtEnd: loadAtEnd,
        quietMachine: max(loadAtStart[0], loadAtEnd[0]) < Double(process.processorCount),
        thermalStateAtEnd: process.thermalState.rawValue,
        voiceModel: modelURL.lastPathComponent,
        modelLoadMilliseconds: milliseconds(modelLoad),
        audioSeconds: Double(audio.count) / Double(VADStreamSession.sampleRate),
        frames: frameCount,
        frameMilliseconds: .init(
            p50: percentile(0.5, of: times),
            p99: percentile(0.99, of: times),
            max: times[times.count - 1]
        ),
        processorMillisecondsPerFrame: Double(processorTime) / 1_000_000 / Double(frameCount),
        events: events,
        computePlan: plan
    )
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    try encoder.encode(receipt).write(to: outputURL)
    print("wrote \(outputURL.path)")
}

do {
    guard #available(macOS 14.4, *) else {
        throw UsageError(errorDescription: "the compute plan needs macOS 14.4")
    }
    try await measure()
} catch {
    FileHandle.standardError.write(Data("vad-receipt: \(error.localizedDescription)\n".utf8))
    exit(1)
}
