// EngineConfigTouchUpContextTests.swift
// EngineCoreTests
//
// Copyright 2026 Yooz Labs. All rights reserved.
//
// Pin the per-cell TouchUp context matrix and `YOOZ_TOUCHUP_CONTEXT_*` env-var
// overrides for `EngineConfig.isTouchUpContextEnabled(backend:mode:)`
// (engine#280 Phase 4 / whisper#317). Mirrors `EngineConfigGPUAdmissionAgingTests`.

import XCTest
@testable import EngineCore

final class EngineConfigTouchUpContextTests: XCTestCase {

    private static var allTouchUpContextEnvVars: [String] {
        var names = ["YOOZ_TOUCHUP_CONTEXT_ENABLED"]
        for backend in EngineConfig.TouchUpContextBackend.allCases {
            for mode in EngineConfig.TouchUpContextMode.allCases {
                names.append(EngineConfig.touchUpContextEnvVar(backend: backend, mode: mode))
            }
        }
        return names
    }

    private func withEnvVars(
        _ overrides: [String: String?],
        _ body: () throws -> Void
    ) rethrows {
        let priors = overrides.keys.reduce(into: [String: String?]()) { acc, key in
            acc[key] = ProcessInfo.processInfo.environment[key]
        }
        defer {
            for (key, prior) in priors {
                if let prior {
                    setenv(key, prior, 1)
                } else {
                    unsetenv(key)
                }
            }
        }
        for (key, value) in overrides {
            if let value {
                setenv(key, value, 1)
            } else {
                unsetenv(key)
            }
        }
        try body()
    }

    /// `setenv`/`unsetenv` mutate process-global state. Snapshot + restore
    /// so test ordering can't pollute later runs.
    private func withEnvVar(
        _ name: String,
        value: String?,
        _ body: () throws -> Void
    ) rethrows {
        try withEnvVars([name: value], body)
    }

    func testPerCellMatrixHasAllSixCells() {
        for backend in EngineConfig.TouchUpContextBackend.allCases {
            for mode in EngineConfig.TouchUpContextMode.allCases {
                XCTAssertNotNil(
                    EngineConfig.defaultTouchUpContextMatrix[backend]?[mode],
                    "defaultTouchUpContextMatrix must explicitly specify \(backend.rawValue)/\(mode.rawValue)"
                )
            }
        }
    }

    func testPerCellEnvVarOverridesGlobalEnvVar() {
        withEnvVar("YOOZ_TOUCHUP_CONTEXT_ENABLED", value: "0") {
            withEnvVar("YOOZ_TOUCHUP_CONTEXT_QUALITY_STANDARD", value: "1") {
                XCTAssertTrue(EngineConfig.isTouchUpContextEnabled(backend: .quality, mode: .standard))
                XCTAssertFalse(EngineConfig.isTouchUpContextEnabled(backend: .quality, mode: .full))
            }
        }
        withEnvVar("YOOZ_TOUCHUP_CONTEXT_ENABLED", value: "1") {
            withEnvVar("YOOZ_TOUCHUP_CONTEXT_APPLE_FULL", value: "0") {
                XCTAssertFalse(EngineConfig.isTouchUpContextEnabled(backend: .apple, mode: .full))
                XCTAssertTrue(EngineConfig.isTouchUpContextEnabled(backend: .apple, mode: .standard))
            }
        }
    }

    func testPerCellMatrixMatchesENG401AblationVerdicts() {
        let cleared = Dictionary(
            uniqueKeysWithValues: Self.allTouchUpContextEnvVars.map { ($0, String?.none) }
        )
        withEnvVars(cleared) {
            XCTAssertTrue(EngineConfig.isTouchUpContextEnabled(backend: .light, mode: .standard))
            XCTAssertFalse(EngineConfig.isTouchUpContextEnabled(backend: .light, mode: .full))
            XCTAssertTrue(EngineConfig.isTouchUpContextEnabled(backend: .quality, mode: .standard))
            XCTAssertFalse(EngineConfig.isTouchUpContextEnabled(backend: .quality, mode: .full))
            XCTAssertFalse(EngineConfig.isTouchUpContextEnabled(backend: .apple, mode: .standard))
            XCTAssertFalse(EngineConfig.isTouchUpContextEnabled(backend: .apple, mode: .full))
        }
    }

    func testUnrecognizedPerCellEnvVarFallsThroughToGlobalSetting() {
        var env = Dictionary(
            uniqueKeysWithValues: Self.allTouchUpContextEnvVars.map { ($0, String?.none) }
        )
        env["YOOZ_TOUCHUP_CONTEXT_ENABLED"] = "1"
        env["YOOZ_TOUCHUP_CONTEXT_APPLE_FULL"] = "maybe"
        withEnvVars(env) {
            XCTAssertTrue(
                EngineConfig.isTouchUpContextEnabled(backend: .apple, mode: .full),
                "unrecognized per-cell value must fall through to global YOOZ_TOUCHUP_CONTEXT_ENABLED=1"
            )
        }

        env["YOOZ_TOUCHUP_CONTEXT_ENABLED"] = "0"
        env["YOOZ_TOUCHUP_CONTEXT_LIGHT_STANDARD"] = "yes"
        withEnvVars(env) {
            XCTAssertFalse(
                EngineConfig.isTouchUpContextEnabled(backend: .light, mode: .standard),
                "unrecognized per-cell value must fall through to global YOOZ_TOUCHUP_CONTEXT_ENABLED=0"
            )
        }

        env["YOOZ_TOUCHUP_CONTEXT_ENABLED"] = nil
        env["YOOZ_TOUCHUP_CONTEXT_LIGHT_STANDARD"] = "maybe"
        env["YOOZ_TOUCHUP_CONTEXT_APPLE_STANDARD"] = ""
        withEnvVars(env) {
            XCTAssertTrue(EngineConfig.isTouchUpContextEnabled(backend: .light, mode: .standard))
            XCTAssertFalse(EngineConfig.isTouchUpContextEnabled(backend: .apple, mode: .standard))
        }
    }

    func testOffTouchUpModeAlwaysDisablesContextInjection() {
        withEnvVar("YOOZ_TOUCHUP_CONTEXT_ENABLED", value: "1") {
            for backend in EngineConfig.TouchUpContextBackend.allCases {
                XCTAssertFalse(EngineConfig.isTouchUpContextEnabled(backend: backend, touchUpMode: .off))
            }
        }
    }
}
