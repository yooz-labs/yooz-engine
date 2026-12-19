// ParakeetANEBenchSupport.swift
// XPCHarnessSupport
//
// Copyright 2026 Yooz Labs. All rights reserved.

import Foundation

/// Parsed arguments for `YoozEngineXPCHarness --bench-parakeet-ane` (ENG-601b / Gate GB-1b).
public struct ParakeetANEBenchArguments: Equatable, Sendable {
    public let manifestPath: String
    public let outPath: String
    public let warmRuns: Int
    public let workDirPath: String?
    public let evaluatorRepoPath: String?
    public let coreMLPath: String?

    public init(
        manifestPath: String,
        outPath: String,
        warmRuns: Int = 5,
        workDirPath: String? = nil,
        evaluatorRepoPath: String? = nil,
        coreMLPath: String? = nil
    ) {
        self.manifestPath = manifestPath
        self.outPath = outPath
        self.warmRuns = warmRuns
        self.workDirPath = workDirPath
        self.evaluatorRepoPath = evaluatorRepoPath
        self.coreMLPath = coreMLPath
    }

    public static func parse(_ arguments: [String]) -> Result<ParakeetANEBenchArguments, ParakeetANEBenchArgumentError> {
        guard let manifest = stringValue(arguments, flag: "--manifest"), !manifest.isEmpty else {
            return .failure(.missingRequiredFlag("--manifest"))
        }
        guard let out = stringValue(arguments, flag: "--out"), !out.isEmpty else {
            return .failure(.missingRequiredFlag("--out"))
        }
        let warmRuns: Int
        if arguments.contains("--warm-runs") {
            guard let parsed = HarnessArguments.intArgument(arguments, flag: "--warm-runs"), parsed >= 1 else {
                return .failure(.invalidPositiveInt("--warm-runs"))
            }
            warmRuns = parsed
        } else {
            warmRuns = 5
        }
        return .success(
            ParakeetANEBenchArguments(
                manifestPath: manifest,
                outPath: out,
                warmRuns: warmRuns,
                workDirPath: stringValue(arguments, flag: "--work-dir"),
                evaluatorRepoPath: stringValue(arguments, flag: "--evaluator-repo"),
                coreMLPath: stringValue(arguments, flag: "--coreml-path")
            )
        )
    }

    private static func stringValue(_ arguments: [String], flag: String) -> String? {
        guard let idx = arguments.firstIndex(of: flag), idx + 1 < arguments.count else { return nil }
        let value = arguments[idx + 1]
        return value.hasPrefix("--") ? nil : value
    }
}

public enum ParakeetANEBenchArgumentError: Error, Equatable, CustomStringConvertible {
    case missingRequiredFlag(String)
    case invalidPositiveInt(String)

    public var description: String {
        switch self {
        case .missingRequiredFlag(let flag):
            return "Missing required flag \(flag)"
        case .invalidPositiveInt(let flag):
            return "Flag \(flag) must be an integer >= 1"
        }
    }
}

/// Measured Gate GB-1b inputs evaluated against the ENG-601b paired-bootstrap thresholds.
public struct GB1BMeasuredMetrics: Codable, Equatable, Sendable {
    public let unbiasedWERDeltaEstimatePP: Double?
    public let unbiasedWERDeltaCIHighPP: Double?
    public let c22BWERDeltaEstimatePP: Double?
    public let c22BWERDeltaCIHighPP: Double?
    public let emptyAudioPromptEchoes: Int
    public let warmRTFx: Double
    public let mlxGPUActiveMemoryDeltaBytes: Int
    public let mlxGPUPeakMemoryDeltaBytes: Int

    public init(
        unbiasedWERDeltaEstimatePP: Double?,
        unbiasedWERDeltaCIHighPP: Double?,
        c22BWERDeltaEstimatePP: Double?,
        c22BWERDeltaCIHighPP: Double?,
        emptyAudioPromptEchoes: Int,
        warmRTFx: Double,
        mlxGPUActiveMemoryDeltaBytes: Int,
        mlxGPUPeakMemoryDeltaBytes: Int
    ) {
        self.unbiasedWERDeltaEstimatePP = unbiasedWERDeltaEstimatePP
        self.unbiasedWERDeltaCIHighPP = unbiasedWERDeltaCIHighPP
        self.c22BWERDeltaEstimatePP = c22BWERDeltaEstimatePP
        self.c22BWERDeltaCIHighPP = c22BWERDeltaCIHighPP
        self.emptyAudioPromptEchoes = emptyAudioPromptEchoes
        self.warmRTFx = warmRTFx
        self.mlxGPUActiveMemoryDeltaBytes = mlxGPUActiveMemoryDeltaBytes
        self.mlxGPUPeakMemoryDeltaBytes = mlxGPUPeakMemoryDeltaBytes
    }
}

/// Gate GB-1b pass/fail breakdown for `gb1b-ane-parakeet.json`.
public struct GB1BThresholdEvaluation: Codable, Equatable, Sendable {
    public let unbiasedWERCIHighPass: Bool
    public let c22BWERCIHighPass: Bool
    public let emptyAudioEchoPass: Bool
    public let warmRTFxPass: Bool
    public let zeroMetalActiveMemoryDeltaPass: Bool
    public let zeroMetalPeakMemoryDeltaPass: Bool
    public let allPassed: Bool
    public let failedChecks: [String]
}

/// Pure Gate GB-1b threshold evaluator (ENG-601b).
public enum GB1BThresholdEvaluator {
    public static let maxUnbiasedWERDeltaCIHighPP: Double = 0.30
    public static let maxC22BWERDeltaCIHighPP: Double = 0.50
    public static let minWarmRTFx: Double = 100.0

    public static func evaluate(_ metrics: GB1BMeasuredMetrics) -> GB1BThresholdEvaluation {
        let unbiasedPass = (metrics.unbiasedWERDeltaCIHighPP ?? .infinity) <= maxUnbiasedWERDeltaCIHighPP
        let c22Pass = (metrics.c22BWERDeltaCIHighPP ?? .infinity) <= maxC22BWERDeltaCIHighPP
        let emptyPass = metrics.emptyAudioPromptEchoes == 0
        let rtfxPass = metrics.warmRTFx >= minWarmRTFx
        let activeZeroPass = metrics.mlxGPUActiveMemoryDeltaBytes == 0
        let peakZeroPass = metrics.mlxGPUPeakMemoryDeltaBytes == 0

        var failed: [String] = []
        if !unbiasedPass { failed.append("unbiased_wer_ci_high_pp<=0.30") }
        if !c22Pass { failed.append("c22_b_wer_ci_high_pp<=0.50") }
        if !emptyPass { failed.append("empty_audio_prompt_echoes==0") }
        if !rtfxPass { failed.append("warm_rtfx>=100.0") }
        if !activeZeroPass { failed.append("mlx_gpu_active_memory_delta==0") }
        if !peakZeroPass { failed.append("mlx_gpu_peak_memory_delta==0") }

        return GB1BThresholdEvaluation(
            unbiasedWERCIHighPass: unbiasedPass,
            c22BWERCIHighPass: c22Pass,
            emptyAudioEchoPass: emptyPass,
            warmRTFxPass: rtfxPass,
            zeroMetalActiveMemoryDeltaPass: activeZeroPass,
            zeroMetalPeakMemoryDeltaPass: peakZeroPass,
            allPassed: failed.isEmpty,
            failedChecks: failed
        )
    }

    /// Compute aggregate Real-Time Factor inverse (`totalAudioSeconds / totalComputeSeconds`).
    public static func computeRTFx(totalAudioSeconds: Double, totalComputeMs: Double) -> Double {
        guard totalAudioSeconds > 0, totalComputeMs > 0 else { return 0 }
        return totalAudioSeconds / (totalComputeMs / 1_000.0)
    }
}
