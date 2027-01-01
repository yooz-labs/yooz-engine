// main.swift
// stream-receipt
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// Measures `ParakeetANEStreamSession` across a fixed speech corpus (public-domain
// recordings + synthesized speech from 2 to 60 s), 20 long unbroken recordings,
// and a 10-minute stability stream, optionally comparing against the existing
// whole-recording MLX path (`--compare-mlx`). Nothing is played and no microphone
// is used.
//
//   stream-receipt --out <file.json> [--compare-mlx] [--model <dir>]
//                  [--vad-model <path>] [--corpus <dir>] [--long-minutes 10]

import AVFoundation
import CoreML
import Darwin
import Foundation
import Metal
import MLX
import ObjectiveC.runtime
import STTModule
import VADModule

// MARK: - Receipt Schema

struct StreamReceipt: Encodable {
    struct Machine: Encodable {
        let model: String
        let chip: String
        let cores: Int
        let memoryBytes: UInt64
        let system: String
    }

    struct LatencyPercentiles: Encodable {
        let p50: Double
        let p95: Double
        let max: Double?
    }

    struct ComputePlan: Encodable {
        let computeUnits: String
        let totalOperations: Int
        let operationsPerDevice: [String: Int]
        let costSharePerDevice: [String: Double]
        let aneOperationShare: Double
        let aneCostShare: Double
    }

    struct ZeroGPUCheck: Encodable {
        let probeSelfTestPassed: Bool
        let metalCommandBuffersCreated: Int
        let mlxActiveMemoryDeltaBytes: Int
        let mlxPeakMemoryDeltaBytes: Int
    }

    struct ANEStreamMetrics: Encodable {
        let encoderHardware: String
        let recordingCount: Int
        let publicDomainCount: Int
        let synthesizedCount: Int
        let totalAudioSeconds: Double
        let modelLoadMilliseconds: Double
        let wer: Double
        let totalReferenceWords: Int
        let totalEditDistance: Int
        let wordEndToFirstDraftMilliseconds: LatencyPercentiles
        let wordEndToFinalMilliseconds: LatencyPercentiles
        let windowEncodeMilliseconds: LatencyPercentiles
        let windowsEncoded: Int
        let wholeSegmentRedecodes: Int
        let skippedWindows: Int
        let overlapDisagreements: Int
        let monotonicFinalPassed: Bool
        let residentMemoryBytes: UInt64
    }

    struct MLXComparisonMetrics: Encodable {
        let recordingCount: Int
        let totalAudioSeconds: Double
        let modelLoadMilliseconds: Double
        let wer: Double
        let totalReferenceWords: Int
        let totalEditDistance: Int
        let werDeltaPercentagePoints: Double
        let recordingLatencyMilliseconds: LatencyPercentiles
        let residentMemoryBytes: UInt64
        let mlxActiveMemoryBytes: Int
        let mlxPeakMemoryBytes: Int
    }

    struct JointCheck: Encodable {
        let longUnbrokenCount: Int
        let totalAudioSeconds: Double
        let windowsEncoded: Int
        let wholeSegmentRedecodes: Int
        let aneWer: Double
        let wholeRecordingWer: Double?
        let doubledWordsAtJoints: Int
        let lostWordsAtJoints: Int
        let monotonicFinalPassed: Bool
    }

    struct StabilityCheck: Encodable {
        let durationSeconds: Double
        let totalWindows: Int
        let windowsEncoded: Int
        let wholeSegmentRedecodes: Int
        let firstTenthMedianMilliseconds: Double
        let lastTenthMedianMilliseconds: Double
        let lastToFirstRatio: Double
        let withinTenPercent: Bool
        let skippedWindows: Int
        let residentMemoryStartBytes: UInt64
        let residentMemoryEndBytes: UInt64
    }

    let date: String
    let engineBuild: String
    let machine: Machine
    let loadAtStart: [Double]
    let loadAtEnd: [Double]
    let quietMachine: Bool
    let thermalStateAtEnd: Int
    let parakeetModel: String
    let vadModel: String?
    let encoderComputePlan: ComputePlan
    let zeroGPUCheck: ZeroGPUCheck
    let aneStream: ANEStreamMetrics
    let mlxWholeRecording: MLXComparisonMetrics?
    let longUnbrokenJointCheck: JointCheck
    let longStreamStability: StabilityCheck
}

// MARK: - In-Process Metal Command Buffer Probe

final class MetalCommandBufferProbe {
    static let shared = MetalCommandBufferProbe()

    private static let lock = NSLock()
    private static var installed = false
    private static var count: Int = 0
    private static var origCommandBuffer: IMP?
    private static var origCommandBufferUnretained: IMP?
    private static var origCommandBufferDescriptor: IMP?

    private typealias CommandBufferFn = @convention(c) (AnyObject, Selector) -> AnyObject?
    private typealias CommandBufferDescFn = @convention(c) (AnyObject, Selector, AnyObject) -> AnyObject?

    func installIfNeeded() -> Bool {
        Self.lock.lock()
        defer { Self.lock.unlock() }
        if Self.installed { return true }
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            return false
        }
        let queueClass: AnyClass = type(of: queue)

        let sel1 = NSSelectorFromString("commandBuffer")
        let sel2 = NSSelectorFromString("commandBufferWithUnretainedReferences")
        let sel3 = NSSelectorFromString("commandBufferWithDescriptor:")
        guard let method1 = class_getInstanceMethod(queueClass, sel1),
              let method2 = class_getInstanceMethod(queueClass, sel2),
              let method3 = class_getInstanceMethod(queueClass, sel3) else {
            return false
        }

        Self.origCommandBuffer = method_getImplementation(method1)
        Self.origCommandBufferUnretained = method_getImplementation(method2)
        Self.origCommandBufferDescriptor = method_getImplementation(method3)

        let block1: @convention(block) (AnyObject) -> AnyObject? = { obj in
            Self.increment()
            guard let imp = Self.origCommandBuffer else { return nil }
            let fn = unsafeBitCast(imp, to: CommandBufferFn.self)
            return fn(obj, sel1)
        }
        let block2: @convention(block) (AnyObject) -> AnyObject? = { obj in
            Self.increment()
            guard let imp = Self.origCommandBufferUnretained else { return nil }
            let fn = unsafeBitCast(imp, to: CommandBufferFn.self)
            return fn(obj, sel2)
        }
        let block3: @convention(block) (AnyObject, AnyObject) -> AnyObject? = { obj, desc in
            Self.increment()
            guard let imp = Self.origCommandBufferDescriptor else { return nil }
            let fn = unsafeBitCast(imp, to: CommandBufferDescFn.self)
            return fn(obj, sel3, desc)
        }

        method_setImplementation(method1, imp_implementationWithBlock(block1))
        method_setImplementation(method2, imp_implementationWithBlock(block2))
        method_setImplementation(method3, imp_implementationWithBlock(block3))

        Self.installed = true
        return true
    }

    func selfTest() -> Bool {
        guard installIfNeeded(),
              let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue() else {
            return false
        }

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

    private static func increment() {
        lock.lock()
        count += 1
        lock.unlock()
    }
}

// MARK: - Helpers

struct UsageError: LocalizedError {
    let errorDescription: String?
}

struct RecordingItem {
    let id: String
    let isPublicDomain: Bool
    let referenceText: String
    let samples: [Float]
    let durationSeconds: Double
}

func argument(_ name: String) throws -> String? {
    guard let index = CommandLine.arguments.firstIndex(of: name) else { return nil }
    guard index + 1 < CommandLine.arguments.count else {
        throw UsageError(errorDescription: "\(name) requires a value")
    }
    return CommandLine.arguments[index + 1]
}

func hasFlag(_ name: String) -> Bool {
    CommandLine.arguments.contains(name)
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

func residentMemoryBytes() -> UInt64 {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size) / 4
    let result = withUnsafeMutablePointer(to: &info) { ptr in
        ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), intPtr, &count)
        }
    }
    guard result == KERN_SUCCESS else { return 0 }
    return info.phys_footprint
}

func percentile(_ share: Double, of sorted: [Double]) -> Double {
    guard !sorted.isEmpty else { return 0 }
    let idx = max(0, min(sorted.count - 1, Int((share * Double(sorted.count)).rounded(.up)) - 1))
    return sorted[idx]
}

func median(of values: [Double]) -> Double {
    guard !values.isEmpty else { return 0 }
    let sorted = values.sorted()
    let mid = sorted.count / 2
    if sorted.count % 2 == 1 {
        return sorted[mid]
    }
    return 0.5 * (sorted[mid - 1] + sorted[mid])
}

func normalizeForWER(_ text: String) -> [String] {
    let lowered = text.lowercased()
    var words: [String] = []
    var current = ""
    for scalar in lowered.unicodeScalars {
        if CharacterSet.alphanumerics.contains(scalar) || scalar == "'" {
            current.unicodeScalars.append(scalar)
        } else if !current.isEmpty {
            words.append(current)
            current = ""
        }
    }
    if !current.isEmpty { words.append(current) }
    return words
}

func wordEditDistance(_ ref: [String], _ hyp: [String]) -> Int {
    if ref.isEmpty { return hyp.count }
    if hyp.isEmpty { return ref.count }
    var prev = Array(0...hyp.count)
    var cur = Array(repeating: 0, count: hyp.count + 1)
    for i in 1...ref.count {
        cur[0] = i
        for j in 1...hyp.count {
            if ref[i - 1] == hyp[j - 1] {
                cur[j] = prev[j - 1]
            } else {
                cur[j] = 1 + min(prev[j - 1], min(prev[j], cur[j - 1]))
            }
        }
        swap(&prev, &cur)
    }
    return prev[hyp.count]
}

func countJointAnomalies(
    reference: [String],
    hypothesis: [String],
    jointIndices: Set<Int>
) -> (doubled: Int, lost: Int) {
    // Count immediately doubled words in hypothesis that are not doubled in reference.
    var refDoubles: Set<String> = []
    if reference.count >= 2 {
        for i in 1..<reference.count where reference[i] == reference[i - 1] {
            refDoubles.insert(reference[i])
        }
    }
    var doubled = 0
    if hypothesis.count >= 2 {
        for i in 1..<hypothesis.count {
            if hypothesis[i] == hypothesis[i - 1], !refDoubles.contains(hypothesis[i]) {
                if jointIndices.isEmpty || jointIndices.contains(i) || jointIndices.contains(i - 1) {
                    doubled += 1
                }
            }
        }
    }

    // Count deletions near window joints via DP backtrace.
    let m = reference.count
    let n = hypothesis.count
    guard m > 0 else { return (doubled, 0) }
    var dp = Array(repeating: Array(repeating: 0, count: n + 1), count: m + 1)
    for i in 0...m { dp[i][0] = i }
    for j in 0...n { dp[0][j] = j }
    if n > 0 {
        for i in 1...m {
            for j in 1...n {
                if reference[i - 1] == hypothesis[j - 1] {
                    dp[i][j] = dp[i - 1][j - 1]
                } else {
                    dp[i][j] = 1 + min(dp[i - 1][j - 1], min(dp[i - 1][j], dp[i][j - 1]))
                }
            }
        }
    }
    var lost = 0
    var i = m
    var j = n
    while i > 0 || j > 0 {
        if i > 0 && j > 0 && reference[i - 1] == hypothesis[j - 1] {
            i -= 1
            j -= 1
        } else if i > 0 && j > 0 && dp[i][j] == dp[i - 1][j - 1] + 1 {
            i -= 1
            j -= 1
        } else if i > 0 && dp[i][j] == dp[i - 1][j] + 1 {
            if jointIndices.contains(j) || jointIndices.contains(max(0, j - 1)) {
                lost += 1
            }
            i -= 1
        } else {
            j -= 1
        }
    }
    return (doubled, lost)
}

func readAudio16k(_ url: URL) throws -> [Float] {
    let file = try AVAudioFile(forReading: url, commonFormat: .pcmFormatFloat32, interleaved: false)
    guard Int(file.fileFormat.sampleRate.rounded()) == 16_000,
          file.fileFormat.channelCount == 1 else {
        throw UsageError(errorDescription: "\(url.lastPathComponent) must be 16 kHz mono")
    }
    guard let buffer = AVAudioPCMBuffer(
        pcmFormat: file.processingFormat,
        frameCapacity: AVAudioFrameCount(file.length)
    ) else {
        throw UsageError(errorDescription: "could not allocate audio buffer for \(url.lastPathComponent)")
    }
    try file.read(into: buffer)
    guard let channel = buffer.floatChannelData?[0] else {
        throw UsageError(errorDescription: "empty audio buffer for \(url.lastPathComponent)")
    }
    return Array(UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
}

func synthesizeSay(text: String, voice: String, tempDir: URL, name: String) throws -> [Float] {
    let outURL = tempDir.appendingPathComponent("\(name).wav")
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: "/usr/bin/say")
    proc.arguments = [
        "-v", voice,
        "--file-format=WAVE",
        "--data-format=LEI16@16000",
        "-o", outURL.path,
        text,
    ]
    let errPipe = Pipe()
    proc.standardError = errPipe
    try proc.run()
    proc.waitUntilExit()
    guard proc.terminationStatus == 0 else {
        let err = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        throw UsageError(errorDescription: "say failed (\(proc.terminationStatus)): \(err)")
    }
    return try readAudio16k(outURL)
}

// MARK: - Model Resolution (No Hardcoded Machine Paths)

func resolveModelDirectory() throws -> URL {
    if let explicit = try argument("--model") {
        return URL(fileURLWithPath: explicit)
    }
    let env = ProcessInfo.processInfo.environment
    if let envPath = env["PARAKEET_MODEL_DIR"], !envPath.isEmpty {
        return URL(fileURLWithPath: envPath)
    }
    let home = NSHomeDirectory()
    let hubRoots = [
        env["HF_HUB_CACHE"],
        "\(home)/.cache/huggingface/hub",
    ].compactMap { $0 }

    let repoFolders = [
        "models--YoozLabs--parakeet-tdt-0.6b-v3",
        "models--mlx-community--parakeet-tdt-0.6b-v3",
    ]
    let fm = FileManager.default
    for root in hubRoots {
        for repo in repoFolders {
            let snapshots = URL(fileURLWithPath: root)
                .appendingPathComponent(repo)
                .appendingPathComponent("snapshots")
            guard let revisions = try? fm.contentsOfDirectory(atPath: snapshots.path) else { continue }
            for rev in revisions.sorted() {
                let dir = snapshots.appendingPathComponent(rev)
                let hasConfig = fm.fileExists(atPath: dir.appendingPathComponent("config.json").path)
                let hasWeights = fm.fileExists(atPath: dir.appendingPathComponent("model.safetensors").path)
                let hasEncoder = fm.fileExists(atPath: dir.appendingPathComponent(CoreMLParakeetEncoder.compiledModelFilename).path)
                    || fm.fileExists(atPath: dir.appendingPathComponent(CoreMLParakeetEncoder.packageModelFilename).path)
                if hasConfig && hasWeights && hasEncoder {
                    return dir
                }
            }
        }
    }
    throw UsageError(errorDescription: "Parakeet model directory not found; pass --model <dir> or set PARAKEET_MODEL_DIR / HF_HUB_CACHE")
}

func resolveVADModelURL() throws -> URL? {
    if let explicit = try argument("--vad-model") {
        return URL(fileURLWithPath: explicit)
    }
    if let envPath = ProcessInfo.processInfo.environment["SILERO_VAD_MODEL"], !envPath.isEmpty {
        return URL(fileURLWithPath: envPath)
    }
    let cwdCandidate = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
        .appendingPathComponent("YoozEngine/Resources/Models/silero-vad-unified-v6.0.0.mlpackage")
    if FileManager.default.fileExists(atPath: cwdCandidate.path) {
        return cwdCandidate
    }
    return nil
}

func makePauseDetector(vadURL: URL?) async throws -> ParakeetSpeechPauseDetector? {
    guard let vadURL else { return nil }
    let vad = try await VADStreamSession(modelURL: vadURL)
    return ParakeetSpeechPauseDetector(
        process: { samples in
            let events = try await vad.process(samples)
            return events.map { event in
                switch event {
                case .speechStarted(let sample): return .speechStarted(sample: sample)
                case .speechEnded(let sample): return .speechEnded(sample: sample)
                }
            }
        },
        finish: {
            guard let event = try await vad.finish() else { return nil }
            switch event {
            case .speechStarted(let sample): return .speechStarted(sample: sample)
            case .speechEnded(let sample): return .speechEnded(sample: sample)
            }
        },
        reset: {
            await vad.reset()
        }
    )
}

@available(macOS 14.4, *)
func encoderComputePlan(of compiledURL: URL) async throws -> StreamReceipt.ComputePlan {
    let config = MLModelConfiguration()
    config.computeUnits = .cpuAndNeuralEngine
    let plan = try await MLComputePlan.load(contentsOf: compiledURL, configuration: config)
    guard case .program(let program) = plan.modelStructure, let main = program.functions["main"] else {
        throw UsageError(errorDescription: "the encoder model is not an ML program")
    }
    func name(_ device: MLComputeDevice) -> String {
        switch device {
        case .cpu: return "cpu"
        case .gpu: return "gpu"
        case .neuralEngine: return "neuralEngine"
        @unknown default: return "unknown"
        }
    }
    var counts = ["cpu": 0, "gpu": 0, "neuralEngine": 0]
    var costs = ["cpu": 0.0, "gpu": 0.0, "neuralEngine": 0.0]
    var totalOps = 0
    var totalCost = 0.0
    for op in main.block.operations {
        guard let usage = plan.deviceUsage(for: op) else { continue }
        let device = name(usage.preferred)
        let cost = plan.estimatedCost(of: op)?.weight ?? 0
        counts[device, default: 0] += 1
        costs[device, default: 0] += cost
        totalOps += 1
        totalCost += cost
    }
    let aneOpShare = totalOps > 0 ? Double(counts["neuralEngine"] ?? 0) / Double(totalOps) : 0
    let aneCostShare = totalCost > 0 ? (costs["neuralEngine"] ?? 0) / totalCost : 0
    return StreamReceipt.ComputePlan(
        computeUnits: "cpuAndNeuralEngine",
        totalOperations: totalOps,
        operationsPerDevice: counts,
        costSharePerDevice: costs,
        aneOperationShare: aneOpShare,
        aneCostShare: aneCostShare
    )
}

// MARK: - Corpus Construction

let synthesizedSentences: [String] = [
    "The morning train arrived on time despite the heavy rain along the coast.",
    "Please send the quarterly budget summary before five o'clock this afternoon.",
    "Scientists measured a steady drop in temperature across the northern valley.",
    "She opened the window and listened to the distant sound of the harbor bells.",
    "Every module in the pipeline runs locally on the laptop without network access.",
    "A gentle breeze moved through the pine trees behind the small wooden cabin.",
    "We checked the flight schedule twice before leaving for the downtown terminal.",
    "The library added three new reading rooms on the second floor this spring.",
    "Careful calibration keeps the sensor readings accurate throughout the experiment.",
    "He folded the map neatly and placed it inside the front pocket of his jacket.",
    "Clear communication helps distributed teams resolve technical issues much faster.",
    "The baker pulled a fresh tray of sourdough loaves from the stone oven.",
    "During the autumn festival, musicians played acoustic guitars in the courtyard.",
    "Automated tests catch subtle regressions long before a release reaches users.",
    "The lighthouse beam swept steadily over the dark water every ten seconds.",
    "They planted lavender and rosemary along the stone pathway by the garden gate.",
    "Modern audio pipelines process short frames continuously with predictable latency.",
    "Her presentation explained how solar storage stabilizes the regional power grid.",
    "The museum exhibit featured hand drawn maps from the eighteenth century.",
    "After the meeting ended, everyone walked down the hall for fresh coffee.",
]

func buildCorpus(
    corpusDir: URL?,
    longMinutes: Int,
    tempDir: URL
) throws -> (mainCorpus: [RecordingItem], longUnbroken: [RecordingItem], tenMinuteSamples: [Float]) {
    var mainCorpus: [RecordingItem] = []

    if let corpusDir {
        let fm = FileManager.default
        let files = (try? fm.contentsOfDirectory(at: corpusDir, includingPropertiesForKeys: nil)) ?? []
        let wavs = files.filter { $0.pathExtension.lowercased() == "wav" }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        for wav in wavs {
            let txt = wav.deletingPathExtension().appendingPathExtension("txt")
            guard fm.fileExists(atPath: txt.path),
                  let ref = try? String(contentsOf: txt, encoding: .utf8)
                      .trimmingCharacters(in: .whitespacesAndNewlines),
                  !ref.isEmpty else {
                continue
            }
            let samples = try readAudio16k(wav)
            let dur = Double(samples.count) / 16_000.0
            if dur >= 1.5 && dur <= 65.0 {
                mainCorpus.append(RecordingItem(
                    id: "public_\(wav.deletingPathExtension().lastPathComponent)",
                    isPublicDomain: true,
                    referenceText: ref,
                    samples: samples,
                    durationSeconds: dur
                ))
            }
        }
    }

    let voices = ["Samantha", "Daniel", "Karen", "Moira", "Tessa"]

    // Build 20 long unbroken recordings (12 s to 45 s, no artificial pauses).
    var longUnbroken: [RecordingItem] = []
    for idx in 0..<20 {
        let sentenceCount = 4 + (idx % 5) // 4 to 8 sentences (~14 s to ~32 s)
        var parts: [String] = []
        for s in 0..<sentenceCount {
            parts.append(synthesizedSentences[(idx * 3 + s) % synthesizedSentences.count])
        }
        let text = parts.joined(separator: " ")
        let voice = voices[idx % voices.count]
        let samples = try synthesizeSay(text: text, voice: voice, tempDir: tempDir, name: "long_\(idx)")
        let item = RecordingItem(
            id: "say_long_\(idx)",
            isPublicDomain: false,
            referenceText: text,
            samples: samples,
            durationSeconds: Double(samples.count) / 16_000.0
        )
        longUnbroken.append(item)
    }

    // Add short (2-6 s), medium (8-20 s, some with pauses), and long (20-60 s) recordings
    // until mainCorpus has >= 60 recordings spanning 2 to 60 s.
    let targetTotal = max(64, mainCorpus.count + 40)
    var synthIdx = 0
    while mainCorpus.count < targetTotal {
        let bucket = synthIdx % 4
        let voice = voices[synthIdx % voices.count]
        let text: String
        let samples: [Float]
        switch bucket {
        case 0:
            // Short (~3-5 s)
            text = synthesizedSentences[synthIdx % synthesizedSentences.count]
            samples = try synthesizeSay(text: text, voice: voice, tempDir: tempDir, name: "short_\(synthIdx)")
        case 1:
            // Medium with a real 0.8 s pause (~8-12 s)
            let s1 = synthesizedSentences[synthIdx % synthesizedSentences.count]
            let s2 = synthesizedSentences[(synthIdx + 7) % synthesizedSentences.count]
            text = s1 + " " + s2
            let a1 = try synthesizeSay(text: s1, voice: voice, tempDir: tempDir, name: "med_a_\(synthIdx)")
            let a2 = try synthesizeSay(text: s2, voice: voice, tempDir: tempDir, name: "med_b_\(synthIdx)")
            let pause = [Float](repeating: 0, count: 12_800)
            samples = a1 + pause + a2
        case 2:
            // Long unbroken (~15-30 s, reuse from longUnbroken)
            let reused = longUnbroken[synthIdx % longUnbroken.count]
            text = reused.referenceText
            samples = reused.samples
        default:
            // Extra-long (~45-58 s)
            let a = longUnbroken[synthIdx % longUnbroken.count]
            let b = longUnbroken[(synthIdx + 5) % longUnbroken.count]
            let pause = [Float](repeating: 0, count: 16_000)
            text = a.referenceText + " " + b.referenceText
            samples = a.samples + pause + b.samples
        }
        mainCorpus.append(RecordingItem(
            id: "say_\(synthIdx)",
            isPublicDomain: false,
            referenceText: text,
            samples: samples,
            durationSeconds: Double(samples.count) / 16_000.0
        ))
        synthIdx += 1
    }

    // Build long unbroken stream (default 10 minutes = 600 s) by tiling longUnbroken recordings.
    let targetSamples = longMinutes * 60 * 16_000
    var tenMin: [Float] = []
    tenMin.reserveCapacity(targetSamples + 16_000)
    var tileIdx = 0
    while tenMin.count < targetSamples {
        tenMin.append(contentsOf: longUnbroken[tileIdx % longUnbroken.count].samples)
        tileIdx += 1
    }
    if tenMin.count > targetSamples {
        tenMin.removeSubrange(targetSamples...)
    }

    return (mainCorpus, longUnbroken, tenMin)
}

// MARK: - Main

@available(macOS 14.4, *)
func run() async throws {
    guard let outPath = try argument("--out") else {
        throw UsageError(errorDescription: "--out <file.json> is required")
    }
    let outURL = URL(fileURLWithPath: outPath)
    let compareMLX = hasFlag("--compare-mlx")
    let modelDir = try resolveModelDirectory()
    let vadURL = try resolveVADModelURL()
    let corpusDir = (try argument("--corpus") ?? ProcessInfo.processInfo.environment["PARAKEET_CORPUS_DIR"])
        .map { URL(fileURLWithPath: $0) }

    let longMinutes: Int
    if let rawMinutes = try argument("--long-minutes") {
        guard let parsed = Int(rawMinutes), parsed > 0 else {
            throw UsageError(errorDescription: "--long-minutes must be a positive integer")
        }
        longMinutes = parsed
    } else {
        longMinutes = 10
    }

    let tempDir = FileManager.default.temporaryDirectory
        .appendingPathComponent("stream-receipt-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: tempDir) }

    let probeSelfTestPassed = MetalCommandBufferProbe.shared.selfTest()
    guard probeSelfTestPassed else {
        throw UsageError(errorDescription: "Metal command-buffer probe self-test failed")
    }
    let (mainCorpus, longUnbroken, tenMinSamples) = try buildCorpus(
        corpusDir: corpusDir,
        longMinutes: longMinutes,
        tempDir: tempDir
    )

    let loadAtStart = loadAverages()
    let clock = ContinuousClock()
    func ms(_ d: Duration) -> Double { d / .milliseconds(1) }

    let aneLoadStart = clock.now
    let pauseDetector = try await makePauseDetector(vadURL: vadURL)
    let session = try await ParakeetANEStreamSession(
        modelDirectory: modelDir,
        configuration: .init(),
        pauseDetector: pauseDetector
    )
    let aneLoadMs = ms(clock.now - aneLoadStart)
    // Dedicated session without pauseDetector so unbroken joint and 10-minute stability
    // checks strictly exercise sliding-window joining with zero whole-segment redecodes.
    let unbrokenSession = try await ParakeetANEStreamSession(
        modelDirectory: modelDir,
        configuration: .init(),
        pauseDetector: nil
    )
    let plan = try await encoderComputePlan(of: session.encoderModelURL)

    // Arm in-process zero-MLX and zero-Metal probes strictly for the live ANE pass.
    MetalCommandBufferProbe.shared.reset()
    MLX.Memory.peakMemory = 0
    let mlxActiveBefore = MLX.Memory.activeMemory
    let mlxPeakBefore = MLX.Memory.peakMemory

    var draftLatenciesMs: [Double] = []
    var finalLatenciesMs: [Double] = []
    var windowEncodeMs: [Double] = []
    var totalRefWords = 0
    var totalEditDist = 0
    var monotonicPassed = true
    var totalWindows = 0
    var totalRedecodes = 0
    var totalSkipped = 0
    var totalDisagreements = 0
    var totalAudioSec = 0.0

    let pieceSize = 8_000 // 0.5 s chunks
    for item in mainCorpus {
        await session.reset()
        var previousFinal = ""
        var offset = 0
        while offset < item.samples.count {
            let end = min(item.samples.count, offset + pieceSize)
            let updates = try await session.process(Array(item.samples[offset..<end]))
            for update in updates {
                if !update.finalText.hasPrefix(previousFinal) {
                    monotonicPassed = false
                }
                previousFinal = update.finalText
                if let dur = update.windowDurationMilliseconds {
                    windowEncodeMs.append(dur)
                }
                let computeMs = update.windowDurationMilliseconds ?? 0
                for word in update.newlyFinalizedWords {
                    if let dAt = word.firstDraftAtAudioTime {
                        draftLatenciesMs.append(max(0, (dAt - word.endTime) * 1000.0) + computeMs)
                    }
                    if let fAt = word.finalizedAtAudioTime {
                        finalLatenciesMs.append(max(0, (fAt - word.endTime) * 1000.0) + computeMs)
                    }
                }
            }
            offset = end
        }
        let finalUpdate = try await session.finish()
        if !finalUpdate.finalText.hasPrefix(previousFinal) {
            monotonicPassed = false
        }
        let computeMs = finalUpdate.windowDurationMilliseconds ?? 0
        for word in finalUpdate.newlyFinalizedWords {
            if let dAt = word.firstDraftAtAudioTime {
                draftLatenciesMs.append(max(0, (dAt - word.endTime) * 1000.0) + computeMs)
            }
            if let fAt = word.finalizedAtAudioTime {
                finalLatenciesMs.append(max(0, (fAt - word.endTime) * 1000.0) + computeMs)
            }
        }

        let m = await session.metrics
        totalWindows += m.windowsEncoded
        totalRedecodes += m.wholeSegmentRedecodes
        totalSkipped += m.skippedWindows
        totalDisagreements += m.overlapDisagreementCount

        let refNorm = normalizeForWER(item.referenceText)
        let hypNorm = normalizeForWER(finalUpdate.finalText)
        totalRefWords += refNorm.count
        totalEditDist += wordEditDistance(refNorm, hypNorm)
        totalAudioSec += item.durationSeconds
    }

    // 20 long unbroken recordings joint check (pauseDetector disabled, still zero-MLX / zero-Metal!).
    var longANEHypotheses: [[String]] = []
    var longJointIndexSets: [Set<Int>] = []
    var longANERefWords = 0
    var longANEEditDist = 0
    var longMonotonic = true
    var longTotalAudioSec = 0.0
    var longTotalWindows = 0
    var longTotalRedecodes = 0

    for item in longUnbroken {
        await unbrokenSession.reset()
        var previousFinal = ""
        var finalizedWords: [ParakeetTimedWord] = []
        var offset = 0
        while offset < item.samples.count {
            let end = min(item.samples.count, offset + pieceSize)
            let updates = try await unbrokenSession.process(Array(item.samples[offset..<end]))
            for update in updates {
                if !update.finalText.hasPrefix(previousFinal) { longMonotonic = false }
                previousFinal = update.finalText
                finalizedWords.append(contentsOf: update.newlyFinalizedWords)
            }
            offset = end
        }
        let terminal = try await unbrokenSession.finish()
        if !terminal.finalText.hasPrefix(previousFinal) { longMonotonic = false }
        finalizedWords.append(contentsOf: terminal.newlyFinalizedWords)

        let lm = await unbrokenSession.metrics
        longTotalWindows += lm.windowsEncoded
        longTotalRedecodes += lm.wholeSegmentRedecodes

        let hypNorm = normalizeForWER(terminal.finalText)
        let refNorm = normalizeForWER(item.referenceText)
        longANERefWords += refNorm.count
        longANEEditDist += wordEditDistance(refNorm, hypNorm)
        longANEHypotheses.append(hypNorm)
        longTotalAudioSec += item.durationSeconds

        // Mark word indices near 5 s sliding-window boundaries (every 0.5 s after 5.0 s).
        var joints: Set<Int> = []
        for (idx, word) in finalizedWords.enumerated() where word.startTime >= 4.0 {
            joints.insert(idx)
        }
        longJointIndexSets.append(joints)
    }

    // 10-minute stability check (pauseDetector disabled, still zero-MLX / zero-Metal!).
    await unbrokenSession.reset()
    let memBeforeTenMin = residentMemoryBytes()
    var tenMinWindowMs: [Double] = []
    var tenOffset = 0
    while tenOffset < tenMinSamples.count {
        let end = min(tenMinSamples.count, tenOffset + pieceSize)
        let updates = try await unbrokenSession.process(Array(tenMinSamples[tenOffset..<end]))
        for update in updates {
            if let dur = update.windowDurationMilliseconds {
                tenMinWindowMs.append(dur)
            }
        }
        tenOffset = end
    }
    _ = try await unbrokenSession.finish()
    let tenMinMetrics = await unbrokenSession.metrics
    let memAfterTenMin = residentMemoryBytes()

    // Snapshot in-process zero-MLX / zero-Metal counters before any MLX comparison.
    let metalCountDuringLive = MetalCommandBufferProbe.shared.currentCount()
    let mlxActiveDelta = MLX.Memory.activeMemory - mlxActiveBefore
    let mlxPeakDelta = MLX.Memory.peakMemory - mlxPeakBefore
    let aneResidentMem = residentMemoryBytes()

    let tenthSize = max(1, tenMinWindowMs.count / 10)
    let firstTenthMedian = median(of: Array(tenMinWindowMs.prefix(tenthSize)))
    let lastTenthMedian = median(of: Array(tenMinWindowMs.suffix(tenthSize)))
    let stabilityRatio = firstTenthMedian > 0 ? lastTenthMedian / firstTenthMedian : 1.0

    draftLatenciesMs.sort()
    finalLatenciesMs.sort()
    windowEncodeMs.sort()

    let aneWER = totalRefWords > 0 ? Double(totalEditDist) / Double(totalRefWords) : 0
    let longANEWER = longANERefWords > 0 ? Double(longANEEditDist) / Double(longANERefWords) : 0

    // Optional whole-recording MLX comparison.
    var mlxComparison: StreamReceipt.MLXComparisonMetrics?
    var longWholeWER: Double?
    var totalDoubledAtJoints = 0
    var totalLostAtJoints = 0

    if compareMLX {
        MLX.Memory.peakMemory = 0
        let mlxLoadStart = clock.now
        let mlxModel = try ParakeetModel.fromDirectory(modelDir, dtype: .bfloat16)
        let mlxLoadMs = ms(clock.now - mlxLoadStart)

        var mlxLatenciesMs: [Double] = []
        var mlxRefWords = 0
        var mlxEditDist = 0
        for item in mainCorpus {
            let t0 = clock.now
            let result = mlxModel.transcribe(item.samples)
            mlxLatenciesMs.append(ms(clock.now - t0))
            let refNorm = normalizeForWER(item.referenceText)
            let hypNorm = normalizeForWER(result.text)
            mlxRefWords += refNorm.count
            mlxEditDist += wordEditDistance(refNorm, hypNorm)
        }
        mlxLatenciesMs.sort()
        let mlxWER = mlxRefWords > 0 ? Double(mlxEditDist) / Double(mlxRefWords) : 0

        var longWholeRefWords = 0
        var longWholeEditDist = 0
        for (idx, item) in longUnbroken.enumerated() {
            let wholeText = mlxModel.transcribe(item.samples).text
            let wholeNorm = normalizeForWER(wholeText)
            let refNorm = normalizeForWER(item.referenceText)
            longWholeRefWords += refNorm.count
            longWholeEditDist += wordEditDistance(refNorm, wholeNorm)
            let anomalies = countJointAnomalies(
                reference: wholeNorm,
                hypothesis: longANEHypotheses[idx],
                jointIndices: longJointIndexSets[idx]
            )
            totalDoubledAtJoints += anomalies.doubled
            totalLostAtJoints += anomalies.lost
        }
        longWholeWER = longWholeRefWords > 0 ? Double(longWholeEditDist) / Double(longWholeRefWords) : 0

        mlxComparison = StreamReceipt.MLXComparisonMetrics(
            recordingCount: mainCorpus.count,
            totalAudioSeconds: totalAudioSec,
            modelLoadMilliseconds: mlxLoadMs,
            wer: mlxWER,
            totalReferenceWords: mlxRefWords,
            totalEditDistance: mlxEditDist,
            werDeltaPercentagePoints: (aneWER - mlxWER) * 100.0,
            recordingLatencyMilliseconds: .init(
                p50: percentile(0.5, of: mlxLatenciesMs),
                p95: percentile(0.95, of: mlxLatenciesMs),
                max: mlxLatenciesMs.last
            ),
            residentMemoryBytes: residentMemoryBytes(),
            mlxActiveMemoryBytes: MLX.Memory.activeMemory,
            mlxPeakMemoryBytes: MLX.Memory.peakMemory
        )
    } else {
        for (idx, item) in longUnbroken.enumerated() {
            let refNorm = normalizeForWER(item.referenceText)
            let anomalies = countJointAnomalies(
                reference: refNorm,
                hypothesis: longANEHypotheses[idx],
                jointIndices: longJointIndexSets[idx]
            )
            totalDoubledAtJoints += anomalies.doubled
            totalLostAtJoints += anomalies.lost
        }
    }

    let loadAtEnd = loadAverages()
    let process = ProcessInfo.processInfo
    #if DEBUG
    let build = "debug"
    #else
    let build = "release"
    #endif

    let receipt = StreamReceipt(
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
        parakeetModel: modelDir.lastPathComponent,
        vadModel: vadURL?.lastPathComponent,
        encoderComputePlan: plan,
        zeroGPUCheck: .init(
            probeSelfTestPassed: probeSelfTestPassed,
            metalCommandBuffersCreated: metalCountDuringLive,
            mlxActiveMemoryDeltaBytes: mlxActiveDelta,
            mlxPeakMemoryDeltaBytes: mlxPeakDelta
        ),
        aneStream: .init(
            encoderHardware: ParakeetEncoderHardware.appleNeuralEngine.rawValue,
            recordingCount: mainCorpus.count,
            publicDomainCount: mainCorpus.filter(\.isPublicDomain).count,
            synthesizedCount: mainCorpus.filter { !$0.isPublicDomain }.count,
            totalAudioSeconds: totalAudioSec,
            modelLoadMilliseconds: aneLoadMs,
            wer: aneWER,
            totalReferenceWords: totalRefWords,
            totalEditDistance: totalEditDist,
            wordEndToFirstDraftMilliseconds: .init(
                p50: percentile(0.5, of: draftLatenciesMs),
                p95: percentile(0.95, of: draftLatenciesMs),
                max: draftLatenciesMs.last
            ),
            wordEndToFinalMilliseconds: .init(
                p50: percentile(0.5, of: finalLatenciesMs),
                p95: percentile(0.95, of: finalLatenciesMs),
                max: finalLatenciesMs.last
            ),
            windowEncodeMilliseconds: .init(
                p50: percentile(0.5, of: windowEncodeMs),
                p95: percentile(0.95, of: windowEncodeMs),
                max: windowEncodeMs.last
            ),
            windowsEncoded: totalWindows,
            wholeSegmentRedecodes: totalRedecodes,
            skippedWindows: totalSkipped,
            overlapDisagreements: totalDisagreements,
            monotonicFinalPassed: monotonicPassed,
            residentMemoryBytes: aneResidentMem
        ),
        mlxWholeRecording: mlxComparison,
        longUnbrokenJointCheck: .init(
            longUnbrokenCount: longUnbroken.count,
            totalAudioSeconds: longTotalAudioSec,
            windowsEncoded: longTotalWindows,
            wholeSegmentRedecodes: longTotalRedecodes,
            aneWer: longANEWER,
            wholeRecordingWer: longWholeWER,
            doubledWordsAtJoints: totalDoubledAtJoints,
            lostWordsAtJoints: totalLostAtJoints,
            monotonicFinalPassed: longMonotonic
        ),
        longStreamStability: .init(
            durationSeconds: Double(tenMinSamples.count) / 16_000.0,
            totalWindows: tenMinWindowMs.count,
            windowsEncoded: tenMinMetrics.windowsEncoded,
            wholeSegmentRedecodes: tenMinMetrics.wholeSegmentRedecodes,
            firstTenthMedianMilliseconds: firstTenthMedian,
            lastTenthMedianMilliseconds: lastTenthMedian,
            lastToFirstRatio: stabilityRatio,
            withinTenPercent: abs(stabilityRatio - 1.0) <= 0.10,
            skippedWindows: tenMinMetrics.skippedWindows,
            residentMemoryStartBytes: memBeforeTenMin,
            residentMemoryEndBytes: memAfterTenMin
        )
    )

    try FileManager.default.createDirectory(
        at: outURL.deletingLastPathComponent(),
        withIntermediateDirectories: true
    )
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    try encoder.encode(receipt).write(to: outURL)
    print("wrote \(outURL.path)")
}

do {
    guard #available(macOS 14.4, *) else {
        throw UsageError(errorDescription: "the compute plan needs macOS 14.4")
    }
    try await run()
} catch {
    FileHandle.standardError.write(Data("stream-receipt: \(error.localizedDescription)\n".utf8))
    exit(1)
}
