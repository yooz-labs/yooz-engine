// ParakeetANEBenchSupportTests.swift
// XPCHarnessSupportTests
//
// Copyright 2026 Yooz Labs. All rights reserved.

import XCTest
@testable import XPCHarnessSupport

final class ParakeetANEBenchSupportTests: XCTestCase {
    func testParseValidBenchArguments() {
        let args = [
            "YoozEngineXPCHarness",
            "--bench-parakeet-ane",
            "--manifest", "/tmp/manifest.jsonl",
            "--out", "/tmp/gb1b.json",
            "--warm-runs", "7",
        ]
        let parsed = ParakeetANEBenchArguments.parse(args)
        XCTAssertEqual(
            parsed,
            .success(
                ParakeetANEBenchArguments(
                    manifestPath: "/tmp/manifest.jsonl",
                    outPath: "/tmp/gb1b.json",
                    warmRuns: 7
                )
            )
        )
    }

    func testParseMissingFlagsAndInvalidWarmRuns() {
        XCTAssertEqual(
            ParakeetANEBenchArguments.parse(["--bench-parakeet-ane", "--out", "/tmp/out.json"]),
            .failure(.missingRequiredFlag("--manifest"))
        )
        XCTAssertEqual(
            ParakeetANEBenchArguments.parse(["--bench-parakeet-ane", "--manifest", "/tmp/m.jsonl"]),
            .failure(.missingRequiredFlag("--out"))
        )
        XCTAssertEqual(
            ParakeetANEBenchArguments.parse([
                "--bench-parakeet-ane",
                "--manifest", "/tmp/m.jsonl",
                "--out", "/tmp/out.json",
                "--warm-runs", "0",
            ]),
            .failure(.invalidPositiveInt("--warm-runs"))
        )
    }

    func testGB1BThresholdEvaluatorPassesAllBounds() {
        let passing = GB1BMeasuredMetrics(
            unbiasedWERDeltaEstimatePP: 0.02,
            unbiasedWERDeltaCIHighPP: 0.25,
            c22BWERDeltaEstimatePP: 0.05,
            c22BWERDeltaCIHighPP: 0.45,
            emptyAudioPromptEchoes: 0,
            warmRTFx: 185.0,
            mlxGPUActiveMemoryDeltaBytes: 0,
            mlxGPUPeakMemoryDeltaBytes: 0
        )
        let eval = GB1BThresholdEvaluator.evaluate(passing)
        XCTAssertTrue(eval.allPassed)
        XCTAssertTrue(eval.failedChecks.isEmpty)
    }

    func testGB1BThresholdEvaluatorFlagsEveryFailure() {
        let failing = GB1BMeasuredMetrics(
            unbiasedWERDeltaEstimatePP: 0.20,
            unbiasedWERDeltaCIHighPP: 0.31,
            c22BWERDeltaEstimatePP: 0.30,
            c22BWERDeltaCIHighPP: 0.51,
            emptyAudioPromptEchoes: 1,
            warmRTFx: 99.9,
            mlxGPUActiveMemoryDeltaBytes: 1024,
            mlxGPUPeakMemoryDeltaBytes: 4096
        )
        let eval = GB1BThresholdEvaluator.evaluate(failing)
        XCTAssertFalse(eval.allPassed)
        XCTAssertEqual(eval.failedChecks.count, 6)
    }

    func testComputeRTFx() {
        XCTAssertEqual(GB1BThresholdEvaluator.computeRTFx(totalAudioSeconds: 10.0, totalComputeMs: 50.0), 200.0, accuracy: 1e-6)
        XCTAssertEqual(GB1BThresholdEvaluator.computeRTFx(totalAudioSeconds: 0, totalComputeMs: 50.0), 0)
        XCTAssertEqual(GB1BThresholdEvaluator.computeRTFx(totalAudioSeconds: 10.0, totalComputeMs: 0), 0)
    }
}
