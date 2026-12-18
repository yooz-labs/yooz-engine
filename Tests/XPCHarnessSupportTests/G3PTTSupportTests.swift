// G3PTTSupportTests.swift
// XPCHarnessSupportTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import XCTest

@testable import XPCHarnessSupport

final class G3PTTSupportTests: XCTestCase {

    // MARK: - CLI parsing

    func testG3PTTArgumentsParsesRequiredAndOptionalFlags() {
        let args = [
            "YoozEngineXPCHarness",
            "--g3-ptt",
            "--manifest", "/tmp/manifest.jsonl",
            "--warm-runs", "30",
            "--out", "/tmp/out.json",
            "--evaluator-repo", "/tmp/yooz-benchmark",
            "--work-dir", "/tmp/work",
        ]
        let parsed = G3PTTArguments.parse(args)
        XCTAssertEqual(
            parsed,
            .success(
                G3PTTArguments(
                    manifestPath: "/tmp/manifest.jsonl",
                    warmRuns: 30,
                    outPath: "/tmp/out.json",
                    evaluatorRepoPath: "/tmp/yooz-benchmark",
                    workDirPath: "/tmp/work"
                )
            )
        )
    }

    func testG3PTTArgumentsDefaultsWarmRunsAndRejectsMissingOrInvalidFlags() {
        let defaulted = G3PTTArguments.parse([
            "--g3-ptt", "--manifest", "/tmp/m.jsonl", "--out", "/tmp/r.json",
        ])
        XCTAssertEqual(
            defaulted,
            .success(G3PTTArguments(manifestPath: "/tmp/m.jsonl", warmRuns: 30, outPath: "/tmp/r.json"))
        )

        XCTAssertEqual(
            G3PTTArguments.parse(["--g3-ptt", "--out", "/tmp/r.json"]),
            .failure(.missingRequiredFlag("--manifest"))
        )
        XCTAssertEqual(
            G3PTTArguments.parse(["--g3-ptt", "--manifest", "/tmp/m.jsonl"]),
            .failure(.missingRequiredFlag("--out"))
        )
        XCTAssertEqual(
            G3PTTArguments.parse([
                "--g3-ptt", "--manifest", "/tmp/m.jsonl", "--warm-runs", "0", "--out", "/tmp/r.json",
            ]),
            .failure(.invalidValue(flag: "--warm-runs", detail: "must be an integer >= 1"))
        )
    }

    func testG3PTTProbeArgumentsParsesValidAndRejectsBadVariant() {
        let parsed = G3PTTProbeArguments.parse([
            "--g3-ptt-probe",
            "--wav", "/tmp/a.wav",
            "--clip-sec", "5",
            "--variant", "c2_2",
            "--warm-runs", "10",
            "--hotwords-json", "/tmp/hw.json",
            "--out", "/tmp/probe.json",
        ])
        XCTAssertEqual(
            parsed,
            .success(
                G3PTTProbeArguments(
                    wavPath: "/tmp/a.wav",
                    clipSeconds: 5,
                    variant: .c22,
                    warmRuns: 10,
                    hotwordsJSONPath: "/tmp/hw.json",
                    outPath: "/tmp/probe.json"
                )
            )
        )

        let badVariant = G3PTTProbeArguments.parse([
            "--g3-ptt-probe",
            "--wav", "/tmp/a.wav",
            "--clip-sec", "5",
            "--variant", "c2_1",
            "--warm-runs", "10",
            "--out", "/tmp/probe.json",
        ])
        XCTAssertEqual(
            badVariant,
            .failure(.invalidValue(flag: "--variant", detail: "must be 'unbiased' or 'c2_2'"))
        )
    }

    // MARK: - Statistics & Host Classification

    func testSliceOrLoopPCM() {
        let twoSec = [Float](repeating: 0.25, count: 32_000)
        let sliced = G3PTTStatistics.sliceOrLoopPCM(twoSec, targetSeconds: 1)
        XCTAssertEqual(sliced.samples.count, 16_000)
        XCTAssertFalse(sliced.loopedToTarget)

        let looped = G3PTTStatistics.sliceOrLoopPCM(twoSec, targetSeconds: 5)
        XCTAssertEqual(looped.samples.count, 80_000)
        XCTAssertTrue(looped.loopedToTarget)
    }

    func testPhysicalAirClassificationAndMemoryPressureLabels() {
        XCTAssertFalse(G3PTTStatistics.isPhysicalMacBookAir(hwModel: "Mac16,11"))
        XCTAssertFalse(G3PTTStatistics.isPhysicalMacBookAir(hwModel: "Mac16,7"))
        XCTAssertTrue(G3PTTStatistics.isPhysicalMacBookAir(hwModel: "Mac15,12"))
        XCTAssertTrue(G3PTTStatistics.isPhysicalMacBookAir(hwModel: "Mac16,12"))
        XCTAssertTrue(G3PTTStatistics.isPhysicalMacBookAir(hwModel: "MacBookAir10,1"))

        XCTAssertEqual(G3PTTStatistics.memoryPressureLabel(level: 1), "normal")
        XCTAssertEqual(G3PTTStatistics.memoryPressureLabel(level: 2), "warning")
        XCTAssertEqual(G3PTTStatistics.memoryPressureLabel(level: 4), "critical")
    }

    func testRSSSnapshotRequiresSuccessfulSamples() throws {
        var samples = G3PTTRSSSamples()
        XCTAssertNil(samples.snapshot)

        let mib: UInt64 = 1_048_576
        samples.record(residentBytes: 128 * mib, footprintBytes: 150 * mib, lifetimePeakFootprintBytes: 200 * mib)
        samples.record(residentBytes: 96 * mib, footprintBytes: 110 * mib, lifetimePeakFootprintBytes: 200 * mib)
        let snapshot = try XCTUnwrap(samples.snapshot)
        XCTAssertEqual(snapshot.sampleCount, 2)
        XCTAssertEqual(snapshot.peakRSSMB, 128)
        XCTAssertEqual(snapshot.endResidentMB, 96)
        XCTAssertEqual(snapshot.peakPhysFootprintMB, 200)
        XCTAssertEqual(snapshot.endPhysFootprintMB, 110)
    }

    // MARK: - Gate G3 Threshold Evaluation

    func testThresholdEvaluatorPassesWhenAllGateG3BarsMet() {
        let metrics = G3PTTMeasuredMetrics(
            relativeBWERReduction: 0.79,
            relativeBWERReductionCILow: 0.62,
            uWERDeltaPP: -0.24,
            realisticDistractorInsertionsPer100W: 0.07,
            adversarialDistractorInsertionsPer100W: 0.07,
            totalEmptyAudioPromptEchoes: 0,
            p95Delta5sMs: 110.0,
            p95Delta5sPct: 35.0, // passes 5s OR rule via <= 120 ms
            p95Delta15sMs: 95.0,
            p95Delta15sPct: 18.5, // passes 15s percentage limit
            incrementalPeakRSS5sMB: 45.0,
            incrementalPeakRSS15sMB: 62.0
        )
        let eval = G3PTTThresholdEvaluator.evaluate(metrics)
        XCTAssertTrue(eval.allPassed)
        XCTAssertTrue(eval.failedChecks.isEmpty)
        XCTAssertTrue(eval.ptt5sP95DeltaLE20PctOr120Ms)
        XCTAssertTrue(eval.ptt15sP95DeltaLE20Pct)
        XCTAssertEqual(eval.physicalAirFailedChecks(
            buildConfig: "release", harnessSignatureVerified: true, xpcSignatureVerified: true
        ), [])
        XCTAssertEqual(eval.physicalAirFailedChecks(
            buildConfig: "debug", harnessSignatureVerified: true, xpcSignatureVerified: true
        ), ["release_build"])
        XCTAssertEqual(eval.physicalAirFailedChecks(
            buildConfig: "unknown", harnessSignatureVerified: true, xpcSignatureVerified: true
        ), ["release_build"])
        XCTAssertEqual(eval.physicalAirFailedChecks(
            buildConfig: "release", harnessSignatureVerified: false, xpcSignatureVerified: true
        ), ["codesign_harness_verified"])
        XCTAssertEqual(eval.physicalAirFailedChecks(
            buildConfig: "release", harnessSignatureVerified: true, xpcSignatureVerified: false
        ), ["codesign_xpc_verified"])
    }

    func testThresholdEvaluatorEnforcesStrictBoundariesAnd15sPercentageLimit() {
        // Strict CI lower bound > 10% (0.10 exactly must fail),
        // 15s path must enforce percentage limit (<= 20%), not the 120 ms 5s exception,
        // empty-audio echo > 0 must fail, incremental RSS > 350 MB must fail.
        let failing = G3PTTMeasuredMetrics(
            relativeBWERReduction: 0.25,
            relativeBWERReductionCILow: 0.10, // strict > 0.10 fails
            uWERDeltaPP: 0.31, // > 0.3 fails
            realisticDistractorInsertionsPer100W: 0.51, // > 0.5 fails
            adversarialDistractorInsertionsPer100W: 0.50, // exact 0.5 passes
            totalEmptyAudioPromptEchoes: 1, // != 0 fails
            p95Delta5sMs: 121.0, // > 120 ms AND > 20% fails
            p95Delta5sPct: 21.0,
            p95Delta15sMs: 80.0, // < 120 ms does NOT excuse > 20% on 15s!
            p95Delta15sPct: 20.5,
            incrementalPeakRSS5sMB: 350.1, // > 350 MB fails
            incrementalPeakRSS15sMB: 350.0 // exact 350 MB passes
        )
        let eval = G3PTTThresholdEvaluator.evaluate(failing)
        XCTAssertFalse(eval.allPassed)
        XCTAssertTrue(eval.relativeBWERReductionGE25Pct)
        XCTAssertFalse(eval.relativeBWERReductionCILowGT10Pct)
        XCTAssertFalse(eval.uWERDeltaLEPlus03PP)
        XCTAssertFalse(eval.realisticDistractorInsLE05Per100W)
        XCTAssertTrue(eval.adversarialDistractorInsLE05Per100W)
        XCTAssertFalse(eval.emptyAudioEchoesEQ0)
        XCTAssertFalse(eval.ptt5sP95DeltaLE20PctOr120Ms)
        XCTAssertFalse(eval.ptt15sP95DeltaLE20Pct)
        XCTAssertFalse(eval.incrementalPeakRSS5sLE350MB)
        XCTAssertTrue(eval.incrementalPeakRSS15sLE350MB)
        XCTAssertEqual(eval.failedChecks.count, 7)
        XCTAssertEqual(eval.physicalAirFailedChecks(
            buildConfig: "release", harnessSignatureVerified: true, xpcSignatureVerified: true
        ), eval.failedChecks)
    }
}
