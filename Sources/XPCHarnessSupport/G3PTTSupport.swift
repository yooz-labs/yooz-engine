// G3PTTSupport.swift
// XPCHarnessSupport
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Parsed CLI options for `YoozEngineXPCHarness --g3-ptt`.
public struct G3PTTArguments: Sendable, Equatable {
    public let manifestPath: String
    public let warmRuns: Int
    public let outPath: String
    public let evaluatorRepoPath: String?
    public let workDirPath: String?

    public init(
        manifestPath: String,
        warmRuns: Int,
        outPath: String,
        evaluatorRepoPath: String? = nil,
        workDirPath: String? = nil
    ) {
        self.manifestPath = manifestPath
        self.warmRuns = warmRuns
        self.outPath = outPath
        self.evaluatorRepoPath = evaluatorRepoPath
        self.workDirPath = workDirPath
    }

    public static func parse(_ arguments: [String]) -> Result<G3PTTArguments, G3PTTArgumentError> {
        guard let manifestPath = stringArgument(arguments, flag: "--manifest"), !manifestPath.isEmpty else {
            return .failure(.missingRequiredFlag("--manifest"))
        }
        guard let outPath = stringArgument(arguments, flag: "--out"), !outPath.isEmpty else {
            return .failure(.missingRequiredFlag("--out"))
        }
        let warmRuns: Int
        if arguments.contains("--warm-runs") {
            guard let parsed = HarnessArguments.intArgument(arguments, flag: "--warm-runs"), parsed >= 1 else {
                return .failure(.invalidValue(flag: "--warm-runs", detail: "must be an integer >= 1"))
            }
            warmRuns = parsed
        } else {
            warmRuns = 30
        }
        let evaluatorRepo = stringArgument(arguments, flag: "--evaluator-repo")
        let workDir = stringArgument(arguments, flag: "--work-dir")
        return .success(
            G3PTTArguments(
                manifestPath: manifestPath,
                warmRuns: warmRuns,
                outPath: outPath,
                evaluatorRepoPath: evaluatorRepo,
                workDirPath: workDir
            )
        )
    }

    public static func stringArgument(_ arguments: [String], flag: String) -> String? {
        guard let idx = arguments.firstIndex(of: flag), idx + 1 < arguments.count else {
            return nil
        }
        let value = arguments[idx + 1]
        guard !value.hasPrefix("--") else { return nil }
        return value
    }
}

/// Parsed CLI options for the internal fresh-service probe child mode
/// (`YoozEngineXPCHarness --g3-ptt-probe`).
public struct G3PTTProbeArguments: Sendable, Equatable {
    public enum Variant: String, Codable, Sendable, Equatable {
        case unbiased
        case c22 = "c2_2"
    }

    public let wavPath: String
    public let clipSeconds: Int
    public let variant: Variant
    public let warmRuns: Int
    public let hotwordsJSONPath: String?
    public let outPath: String

    public init(
        wavPath: String,
        clipSeconds: Int,
        variant: Variant,
        warmRuns: Int,
        hotwordsJSONPath: String? = nil,
        outPath: String
    ) {
        self.wavPath = wavPath
        self.clipSeconds = clipSeconds
        self.variant = variant
        self.warmRuns = warmRuns
        self.hotwordsJSONPath = hotwordsJSONPath
        self.outPath = outPath
    }

    public static func parse(_ arguments: [String]) -> Result<G3PTTProbeArguments, G3PTTArgumentError> {
        guard let wavPath = G3PTTArguments.stringArgument(arguments, flag: "--wav"), !wavPath.isEmpty else {
            return .failure(.missingRequiredFlag("--wav"))
        }
        guard let clipSeconds = HarnessArguments.intArgument(arguments, flag: "--clip-sec"), clipSeconds >= 1 else {
            return .failure(.invalidValue(flag: "--clip-sec", detail: "must be an integer >= 1"))
        }
        guard let rawVariant = G3PTTArguments.stringArgument(arguments, flag: "--variant"),
              let variant = Variant(rawValue: rawVariant)
        else {
            return .failure(.invalidValue(flag: "--variant", detail: "must be 'unbiased' or 'c2_2'"))
        }
        guard let warmRuns = HarnessArguments.intArgument(arguments, flag: "--warm-runs"), warmRuns >= 1 else {
            return .failure(.invalidValue(flag: "--warm-runs", detail: "must be an integer >= 1"))
        }
        guard let outPath = G3PTTArguments.stringArgument(arguments, flag: "--out"), !outPath.isEmpty else {
            return .failure(.missingRequiredFlag("--out"))
        }
        let hotwordsJSONPath = G3PTTArguments.stringArgument(arguments, flag: "--hotwords-json")
        return .success(
            G3PTTProbeArguments(
                wavPath: wavPath,
                clipSeconds: clipSeconds,
                variant: variant,
                warmRuns: warmRuns,
                hotwordsJSONPath: hotwordsJSONPath,
                outPath: outPath
            )
        )
    }
}

public enum G3PTTArgumentError: Error, Equatable, CustomStringConvertible {
    case missingRequiredFlag(String)
    case invalidValue(flag: String, detail: String)

    public var description: String {
        switch self {
        case .missingRequiredFlag(let flag):
            return "Missing required flag \(flag)"
        case .invalidValue(let flag, let detail):
            return "Invalid value for \(flag): \(detail)"
        }
    }
}

// MARK: - Quantitative Statistics & Gate G3 Threshold Evaluation

/// Pure statistical and Gate G3 threshold helpers shared by `YoozEngineXPCHarness`
/// and `XPCHarnessSupportTests`.
public enum G3PTTStatistics {
    /// Linear-interpolated percentile in `[0, 1]` matching NumPy / `NativeSTTBaselineBenchTests`.
    public static func percentile(_ values: [Double], quantile: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        if sorted.count == 1 { return sorted[0] }
        let clamped = min(1.0, max(0.0, quantile))
        let idx = clamped * Double(sorted.count - 1)
        let lo = Int(floor(idx))
        let hi = Int(ceil(idx))
        if lo == hi { return sorted[lo] }
        let frac = idx - Double(lo)
        return sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }

    public static func round2(_ value: Double) -> Double {
        (value * 100.0).rounded() / 100.0
    }

    /// Slice or loop 16 kHz mono float samples to exact `targetSeconds`.
    public static func sliceOrLoopPCM(
        _ samples: [Float],
        targetSeconds: Int,
        sampleRate: Int = 16_000
    ) -> (samples: [Float], loopedToTarget: Bool) {
        let targetCount = max(0, targetSeconds * sampleRate)
        guard !samples.isEmpty, targetCount > 0 else {
            return ([], false)
        }
        if targetCount <= samples.count {
            return (Array(samples[..<targetCount]), false)
        }
        var out = samples
        out.reserveCapacity(targetCount)
        while out.count < targetCount {
            let remaining = targetCount - out.count
            if remaining >= samples.count {
                out.append(contentsOf: samples)
            } else {
                out.append(contentsOf: samples[..<remaining])
            }
        }
        return (out, true)
    }

    /// Classify whether a macOS `hw.model` identifier corresponds to a physical MacBook Air.
    public static func isPhysicalMacBookAir(hwModel: String) -> Bool {
        let trimmed = hwModel.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.hasPrefix("MacBookAir") {
            return true
        }
        // Apple Silicon MacBook Air model identifiers (M2/M3/M4 13" & 15"):
        // Mac14,2 (M2 13"), Mac14,15 (M2 15"), Mac15,12 (M3 13"), Mac15,13 (M3 15"),
        // Mac16,12 (M4 13"), Mac16,13 (M4 15").
        let airIdentifiers: Set<String> = [
            "Mac14,2", "Mac14,15",
            "Mac15,12", "Mac15,13",
            "Mac16,12", "Mac16,13",
        ]
        return airIdentifiers.contains(trimmed)
    }

    /// Human-readable label for `kern.memorystatus_vm_pressure_level`.
    public static func memoryPressureLabel(level: Int) -> String {
        switch level {
        case 1: return "normal"
        case 2: return "warning"
        case 4: return "critical"
        default: return "unknown(\(level))"
        }
    }
}

/// Aggregates successful service RSS readings. A missing sample is distinct
/// from a measured byte count, so an unavailable probe cannot pass the gate.
public struct G3PTTRSSSamples {
    public struct Snapshot {
        public let peakRSSMB: Double
        public let endResidentMB: Double
        public let peakPhysFootprintMB: Double
        public let endPhysFootprintMB: Double
        public let sampleCount: Int
    }

    private var peakRSSBytes: UInt64 = 0
    private var lastRSSBytes: UInt64 = 0
    private var peakPhysFootprintBytes: UInt64 = 0
    private var lastPhysFootprintBytes: UInt64 = 0
    private var sampleCount = 0

    public init() {}

    public mutating func record(residentBytes: UInt64, footprintBytes: UInt64, lifetimePeakFootprintBytes: UInt64) {
        sampleCount += 1
        lastRSSBytes = residentBytes
        peakRSSBytes = max(peakRSSBytes, residentBytes)
        lastPhysFootprintBytes = footprintBytes
        peakPhysFootprintBytes = max(peakPhysFootprintBytes, footprintBytes, lifetimePeakFootprintBytes)
    }

    public var snapshot: Snapshot? {
        guard sampleCount > 0 else { return nil }
        let toMB: (UInt64) -> Double = { G3PTTStatistics.round2(Double($0) / 1_048_576.0) }
        return Snapshot(
            peakRSSMB: toMB(peakRSSBytes),
            endResidentMB: toMB(lastRSSBytes),
            peakPhysFootprintMB: toMB(peakPhysFootprintBytes),
            endPhysFootprintMB: toMB(lastPhysFootprintBytes),
            sampleCount: sampleCount
        )
    }
}

/// Measured Gate G3 quantitative inputs for EN PTT C2.2 verification.
public struct G3PTTMeasuredMetrics: Codable, Sendable, Equatable {
    public let relativeBWERReduction: Double?
    public let relativeBWERReductionCILow: Double?
    public let uWERDeltaPP: Double?
    public let realisticDistractorInsertionsPer100W: Double?
    public let adversarialDistractorInsertionsPer100W: Double?
    public let totalEmptyAudioPromptEchoes: Int
    public let p95Delta5sMs: Double
    public let p95Delta5sPct: Double
    public let p95Delta15sMs: Double
    public let p95Delta15sPct: Double
    public let incrementalPeakRSS5sMB: Double
    public let incrementalPeakRSS15sMB: Double

    public init(
        relativeBWERReduction: Double?,
        relativeBWERReductionCILow: Double?,
        uWERDeltaPP: Double?,
        realisticDistractorInsertionsPer100W: Double?,
        adversarialDistractorInsertionsPer100W: Double?,
        totalEmptyAudioPromptEchoes: Int,
        p95Delta5sMs: Double,
        p95Delta5sPct: Double,
        p95Delta15sMs: Double,
        p95Delta15sPct: Double,
        incrementalPeakRSS5sMB: Double,
        incrementalPeakRSS15sMB: Double
    ) {
        self.relativeBWERReduction = relativeBWERReduction
        self.relativeBWERReductionCILow = relativeBWERReductionCILow
        self.uWERDeltaPP = uWERDeltaPP
        self.realisticDistractorInsertionsPer100W = realisticDistractorInsertionsPer100W
        self.adversarialDistractorInsertionsPer100W = adversarialDistractorInsertionsPer100W
        self.totalEmptyAudioPromptEchoes = totalEmptyAudioPromptEchoes
        self.p95Delta5sMs = p95Delta5sMs
        self.p95Delta5sPct = p95Delta5sPct
        self.p95Delta15sMs = p95Delta15sMs
        self.p95Delta15sPct = p95Delta15sPct
        self.incrementalPeakRSS5sMB = incrementalPeakRSS5sMB
        self.incrementalPeakRSS15sMB = incrementalPeakRSS15sMB
    }
}

/// Result of evaluating all DEC-301 / ENG-305 Gate G3 thresholds.
public struct G3PTTThresholdEvaluation: Codable, Sendable, Equatable {
    public let relativeBWERReductionGE25Pct: Bool
    public let relativeBWERReductionCILowGT10Pct: Bool
    public let uWERDeltaLEPlus03PP: Bool
    public let realisticDistractorInsLE05Per100W: Bool
    public let adversarialDistractorInsLE05Per100W: Bool
    public let emptyAudioEchoesEQ0: Bool
    public let ptt5sP95DeltaLE20PctOr120Ms: Bool
    public let ptt15sP95DeltaLE20Pct: Bool
    public let incrementalPeakRSS5sLE350MB: Bool
    public let incrementalPeakRSS15sLE350MB: Bool
    public let allPassed: Bool
    public let failedChecks: [String]

    /// Gate failures for a physical Air run, including binary provenance.
    public func physicalAirFailedChecks(
        buildConfig: String,
        harnessSignatureVerified: Bool,
        xpcSignatureVerified: Bool
    ) -> [String] {
        var failures = failedChecks
        if buildConfig != "release" { failures.append("release_build") }
        if !harnessSignatureVerified { failures.append("codesign_harness_verified") }
        if !xpcSignatureVerified { failures.append("codesign_xpc_verified") }
        return failures
    }

    enum CodingKeys: String, CodingKey {
        case relativeBWERReductionGE25Pct = "rel_b_wer_reduction_ge_25pct"
        case relativeBWERReductionCILowGT10Pct = "rel_b_wer_ci_low_gt_10pct"
        case uWERDeltaLEPlus03PP = "u_wer_delta_le_plus_0_3pp"
        case realisticDistractorInsLE05Per100W = "realistic_distractor_ins_le_0_5_per_100w"
        case adversarialDistractorInsLE05Per100W = "adversarial_distractor_ins_le_0_5_per_100w"
        case emptyAudioEchoesEQ0 = "empty_audio_echoes_eq_0"
        case ptt5sP95DeltaLE20PctOr120Ms = "ptt_5s_p95_delta_le_20pct_or_120ms"
        case ptt15sP95DeltaLE20Pct = "ptt_15s_p95_delta_le_20pct"
        case incrementalPeakRSS5sLE350MB = "incremental_peak_rss_5s_le_350mb"
        case incrementalPeakRSS15sLE350MB = "incremental_peak_rss_15s_le_350mb"
        case allPassed = "all_passed"
        case failedChecks = "failed_checks"
    }
}

/// Evaluates DEC-301 / ENG-305 Gate G3 thresholds verbatim:
/// - relative B-WER reduction >= 25% (`0.25`)
/// - paired 95% CI lower bound > 10% (`0.10`, strict inequality)
/// - U-WER delta <= +0.3 pp
/// - each distractor insertion rate <= 0.5 / 100w (realistic & adversarial)
/// - zero empty-audio echoes
/// - 5 s PTT warm P95 delta <= +20% OR <= +120 ms
/// - 15 s PTT warm P95 delta <= +20% (percentage limit for the longer path)
/// - incremental peak RSS <= +350 MB over remeasured baseline (both 5 s and 15 s)
public enum G3PTTThresholdEvaluator {
    public static func evaluate(_ metrics: G3PTTMeasuredMetrics) -> G3PTTThresholdEvaluation {
        let relBWERPass = (metrics.relativeBWERReduction ?? -.infinity) >= 0.25
        let relBWERCILowPass = (metrics.relativeBWERReductionCILow ?? -.infinity) > 0.10
        let uWERPass = (metrics.uWERDeltaPP ?? .infinity) <= 0.3
        let realisticDistPass = (metrics.realisticDistractorInsertionsPer100W ?? .infinity) <= 0.5
        let adversarialDistPass = (metrics.adversarialDistractorInsertionsPer100W ?? .infinity) <= 0.5
        let emptyEchoPass = metrics.totalEmptyAudioPromptEchoes == 0
        let ptt5sPass = (metrics.p95Delta5sPct <= 20.0) || (metrics.p95Delta5sMs <= 120.0)
        let ptt15sPass = metrics.p95Delta15sPct <= 20.0
        let rss5sPass = metrics.incrementalPeakRSS5sMB <= 350.0
        let rss15sPass = metrics.incrementalPeakRSS15sMB <= 350.0

        var failed: [String] = []
        if !relBWERPass { failed.append("rel_b_wer_reduction_ge_25pct") }
        if !relBWERCILowPass { failed.append("rel_b_wer_ci_low_gt_10pct") }
        if !uWERPass { failed.append("u_wer_delta_le_plus_0_3pp") }
        if !realisticDistPass { failed.append("realistic_distractor_ins_le_0_5_per_100w") }
        if !adversarialDistPass { failed.append("adversarial_distractor_ins_le_0_5_per_100w") }
        if !emptyEchoPass { failed.append("empty_audio_echoes_eq_0") }
        if !ptt5sPass { failed.append("ptt_5s_p95_delta_le_20pct_or_120ms") }
        if !ptt15sPass { failed.append("ptt_15s_p95_delta_le_20pct") }
        if !rss5sPass { failed.append("incremental_peak_rss_5s_le_350mb") }
        if !rss15sPass { failed.append("incremental_peak_rss_15s_le_350mb") }

        return G3PTTThresholdEvaluation(
            relativeBWERReductionGE25Pct: relBWERPass,
            relativeBWERReductionCILowGT10Pct: relBWERCILowPass,
            uWERDeltaLEPlus03PP: uWERPass,
            realisticDistractorInsLE05Per100W: realisticDistPass,
            adversarialDistractorInsLE05Per100W: adversarialDistPass,
            emptyAudioEchoesEQ0: emptyEchoPass,
            ptt5sP95DeltaLE20PctOr120Ms: ptt5sPass,
            ptt15sP95DeltaLE20Pct: ptt15sPass,
            incrementalPeakRSS5sLE350MB: rss5sPass,
            incrementalPeakRSS15sLE350MB: rss15sPass,
            allPassed: failed.isEmpty,
            failedChecks: failed
        )
    }
}
